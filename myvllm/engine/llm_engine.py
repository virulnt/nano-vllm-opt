import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch
import torch.multiprocessing as mp

from myvllm.config import Config
from myvllm.sampling_params import SamplingParams
from myvllm.engine.eviction import PagedEvictionRunner
from myvllm.engine.sequence import Sequence
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.model_runner import ModelRunner


def _finish_reason(seq: Sequence, eos: int) -> str:
    # eos 命中优先于 max_tokens（与 scheduler 的判停顺序一致）
    if not seq.ignore_eos and seq.last_token == eos:
        return "stop"
    return "length"


class LLMEngine:
    """串联调度器、rank-0 runner 与 tensor-parallel workers 的同步引擎。

    引擎拥有请求状态与 worker 生命周期；每次 ``step`` 先调度一个批次，再提交
    模型结果和可选驱逐决策。多进程 worker 只执行 rank-local 模型计算，不修改
    scheduler 的主机侧状态。
    """

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.eos = config.eos
        self.scheduler = Scheduler(config)
        # 块级 PagedEviction：决策在引擎侧（调度进程 = rank0 runner 同进程），
        # 分数张量由 allocate_kv_cache 构造，经闭包晚绑定。
        self.eviction = (
            PagedEvictionRunner(
                self.scheduler.block_manager,
                config.kvcache_block_size,
                config.kv_eviction_budget_tokens,
                config.kv_eviction_recent_window,
                config.kv_eviction_protect_sink,
                lambda: self.model_runner.kv_score_sum,
                strategy=config.kv_eviction_strategy,
            )
            if config.kv_eviction_budget_tokens is not None
            else None
        )
        atexit.register(self.exit)

    def exit(self):
        # 用户可显式关闭，引擎也会注册 atexit；清理必须允许重复调用。
        model_runner = getattr(self, "model_runner", None)
        if model_runner is None:
            return
        model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()
        self.ps.clear()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def forward_logits(self, token_ids: list[int]) -> torch.Tensor:
        """teacher-forced 全位置 logits (len, vocab)，供 eval harness 计算 PPL。
        强制 fresh 分配（绕开 prefix cache），保证每个位置都参与前向。仅 tp=1 直接可用。"""
        bm = self.scheduler.block_manager
        seq = Sequence(list(token_ids))
        seq.num_scheduled_tokens = seq.num_tokens
        if len(bm.free_block_ids) < seq.num_blocks:
            raise RuntimeError(
                f"KV block 不足：需 {seq.num_blocks}，剩 {len(bm.free_block_ids)}"
            )
        bm.allocate(seq, 0)
        try:
            return self.model_runner.call("_prefill_logits", seq)
        finally:
            bm.deallocate(seq)

    def forward_logits_chunked(
        self, token_ids: list[int], chunk_size: int
    ) -> torch.Tensor:
        """cache-aware 分块版 forward_logits：后块经 block table 读取前块写入的
        （量化）KV，使 INT8 KV 真正参与前向。整段 fresh 分配 block，逐块推进
        num_cached_tokens。仅 tp=1 直接可用。"""
        bm = self.scheduler.block_manager
        seq = Sequence(list(token_ids))
        if len(bm.free_block_ids) < seq.num_blocks:
            raise RuntimeError(
                f"KV block 不足：需 {seq.num_blocks}，剩 {len(bm.free_block_ids)}"
            )
        bm.allocate(seq, 0)
        try:
            return self.model_runner.call("_prefill_logits_chunked", seq, chunk_size)
        finally:
            bm.deallocate(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        # 增量基线：schedule 已把 draft 暂存进 token_ids（stage_drafts），须扣回
        befores = [seq.num_completion_tokens - len(seq.draft_tokens) for seq in seqs]
        # num_scheduled_tokens 在 postprocess 中会清零，须在此之前统计
        decode_tokens = sum(1 for seq in seqs if not seq.is_prefill)
        # prefill_tokens 扣除 draft 数，只计真实 prefill token
        prefill_tokens = (
            sum(seq.num_scheduled_tokens for seq in seqs)
            - sum(len(seq.draft_tokens) for seq in seqs)
            - decode_tokens
        )
        # 无论是否投机都要排空：finish/abort/preempt 在 Scheduler 里无条件登记
        # dead_seq_ids（eagle3 的 draft 状态回收要用），不排空会让该表无限增长。
        dead_seq_ids = self.scheduler.drain_dead_seq_ids()
        if self.scheduler.speculative:
            accepted = self.model_runner.call("run_speculative", seqs, dead_seq_ids)
            self.scheduler.postprocess_speculative(seqs, accepted)
        else:
            token_ids = self.model_runner.call("run", seqs, is_prefill)
            self.scheduler.postprocess(seqs, token_ids, is_prefill)
        if self.eviction is not None:
            self.eviction.step(seqs)
        outputs = []
        for seq, before in zip(seqs, befores):
            delta = seq.completion_token_ids[before:]
            finish = _finish_reason(seq, self.eos) if seq.is_finished else None
            if delta or finish:
                outputs.append((seq.seq_id, delta, finish))
        return outputs, prefill_tokens, decode_tokens

    def abort_request(self, seq_id: int) -> bool:
        return self.scheduler.abort(seq_id)

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(
            total=len(prompts),
            desc="Generating",
            dynamic_ncols=True,
            disable=not use_tqdm,
        )
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.0
        while not self.is_finished():
            t = perf_counter()
            output, prefill_tokens, decode_tokens = self.step()
            elapsed = perf_counter() - t
            if prefill_tokens:
                prefill_throughput = prefill_tokens / elapsed
            if decode_tokens:
                decode_throughput = decode_tokens / elapsed
            pbar.set_postfix(
                {
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                }
            )
            for seq_id, delta, finish in output:
                outputs.setdefault(seq_id, []).extend(delta)
                if finish is not None:
                    pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [
            {"text": self.tokenizer.decode(token_ids), "token_ids": token_ids}
            for token_ids in outputs
        ]
        return outputs
