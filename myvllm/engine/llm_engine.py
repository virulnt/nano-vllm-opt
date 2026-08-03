import atexit
from dataclasses import fields
from time import perf_counter

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from myvllm.config import Config
from myvllm.engine.kv.eviction import PagedEvictionRunner
from myvllm.engine.runtime_client import RuntimeClient
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.engine.worker import GPUWorker
from myvllm.sampling_params import SamplingParams


def _finish_reason(seq: Sequence, eos: int) -> str:
    # eos 命中优先于 max_tokens（与 scheduler 的判停顺序一致）
    if not seq.ignore_eos and seq.last_token == eos:
        return "stop"
    return "length"


class LLMEngine:
    """串联调度器与单卡 ``GPUWorker`` 的同步引擎。

    引擎拥有请求状态与 worker 生命周期；每次 ``step`` 先调度一个批次，再提交
    模型结果。KV active reclaim 发生在 scheduler 分配失败路径；worker 只执行
    模型计算与 GPU 侧传输，不修改 scheduler 的主机侧状态。
    """

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config) if field.init}
        unknown = sorted(kwargs.keys() - config_fields)
        if unknown:
            raise TypeError(f"未知的 Config 字段：{unknown}")
        config = Config(model, **kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size
        self.worker = GPUWorker(config)
        # 本地测试仍读取这一属性；执行体归 worker 所有。
        self.model_runner = self.worker.runner
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.eos = config.eos
        self.scheduler = Scheduler(config)
        self.runtime = RuntimeClient(self.worker, self.scheduler.stats)
        if config.preemption_recovery == "hybrid_swap":
            self.scheduler.set_hybrid_swap_hooks(self.runtime)
        if self.scheduler.hybrid_host_index is not None:
            if self.worker.prefix_transfer is None:
                raise RuntimeError("scheduler 开启了 GDN 检查点 CPU 层，但 worker 没有分配 host 池")
            self.scheduler.set_hybrid_prefix_hooks(self.worker.prefix_transfer)
        # Scheduler 持有 CRITICAL 状态和触发决策；engine 只把 worker 的 score tensor
        # 与同一个 BlockManager 绑定成 reclaim 执行器。
        self.eviction = (
            PagedEvictionRunner(
                self.scheduler.block_manager,
                config.kvcache_block_size,
                config.kv_eviction_min_retained_tokens,
                config.kv_eviction_recent_window,
                lambda: self.worker.resources.kv_score_sum,
                stats=self.scheduler.stats,
            )
            if config.kv_eviction_min_retained_tokens is not None
            else None
        )
        if self.eviction is not None:
            self.scheduler.set_eviction_runner(self.eviction)
        atexit.register(self.exit)

    def exit(self):
        """停止 worker 并释放引擎持有的资源；可显式调用且允许重复调用。

        副作用是销毁 worker 持有的 GPU 资源。
        """
        model_runner = getattr(self, "model_runner", None)
        if model_runner is None:
            return
        self.worker.exit()
        # Scheduler 持有 RuntimeClient hooks；先断开这条反向引用，否则 atexit 注册
        # 的 engine 会经 scheduler → client → worker 保留整套 GPU model。
        self.scheduler._hybrid_swap_hooks = None
        self.scheduler._hybrid_prefix_hooks = None
        del self.runtime
        del self.model_runner
        del self.worker

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """将一个文本或 token prompt 加入 scheduler。

        Args:
            prompt: 原始文本或已编码 token id。
            sampling_params: 该请求的生成参数。
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def forward_logits(self, token_ids: list[int]) -> torch.Tensor:
        """为评测计算 teacher-forced 全位置 logits。

        Args:
            token_ids: 完整输入 token 序列。

        Returns:
            ``(len(token_ids), vocab)`` logits。

        Raises:
            RuntimeError: 可用 KV block 不足时。

        强制 fresh 分配以绕过 prefix cache；仅 tp=1 可直接调用。
        """
        bm = self.scheduler.block_manager
        seq = Sequence(list(token_ids))
        seq.num_scheduled_tokens = seq.num_tokens
        if len(bm.free_block_ids) < seq.num_blocks:
            raise RuntimeError(f"KV block 不足：需 {seq.num_blocks}，剩 {len(bm.free_block_ids)}")
        bm.allocate(seq, 0)
        try:
            return self.worker.prefill_logits(seq)
        finally:
            bm.deallocate(seq)
            self.worker.release_sequence_states([seq.seq_id])

    def forward_logits_chunked(self, token_ids: list[int], chunk_size: int) -> torch.Tensor:
        """以分块 KV 回读计算 cache-aware teacher-forced logits。

        Args:
            token_ids: 完整输入 token 序列。
            chunk_size: 每次前向写入 cache 的 token 数。

        Returns:
            ``(len(token_ids), vocab)`` logits。

        Raises:
            RuntimeError: 可用 KV block 不足时。

        后块通过 block table 读取前块的（量化）KV；仅 tp=1 可直接调用。
        """
        bm = self.scheduler.block_manager
        seq = Sequence(list(token_ids))
        if len(bm.free_block_ids) < seq.num_blocks:
            raise RuntimeError(f"KV block 不足：需 {seq.num_blocks}，剩 {len(bm.free_block_ids)}")
        bm.allocate(seq, 0)
        try:
            return self.worker.prefill_logits_chunked(seq, chunk_size)
        finally:
            bm.deallocate(seq)
            self.worker.release_sequence_states([seq.seq_id])

    def step(self):
        """调度并执行一个批次，然后提交模型结果。"""
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            return [], 0, 0
        befores = [seq.num_completion_tokens - len(seq.draft_tokens) for seq in seqs]
        decode_tokens = sum(1 for seq in seqs if not seq.is_prefill)
        prefill_tokens = (
            sum(seq.num_scheduled_tokens for seq in seqs) - sum(len(seq.draft_tokens) for seq in seqs) - decode_tokens
        )
        dead_seq_ids = self.scheduler.drain_dead_seq_ids()
        if dead_seq_ids:
            # preempted 请求可能在同一 schedule 末尾重新入场；必须在 prepare_* 为它
            # 重新分配 state slot 之前释放旧状态。
            self.worker.release_sequence_states(dead_seq_ids)
        if self.scheduler.speculative:
            accepted, drafts = self.worker.execute_speculative(seqs)
            accepted, prepared = self.scheduler.prepare_speculative_postprocess(seqs, accepted)
            try:
                self.worker.save_speculative_checkpoints(seqs)
            except Exception:
                self.scheduler.abort_speculative_checkpoint_transaction(seqs)
                raise
            self.scheduler.postprocess_speculative(seqs, accepted, drafts, prepared)
        else:
            token_ids = self.worker.execute(seqs, is_prefill)
            self.scheduler.postprocess(seqs, token_ids, is_prefill)
        finished_seq_ids = self.scheduler.drain_dead_seq_ids()
        if finished_seq_ids:
            self.worker.release_sequence_states(finished_seq_ids)
        outputs = []
        for seq, before in zip(seqs, befores):
            delta = seq.completion_token_ids[before:]
            finish = _finish_reason(seq, self.eos) if seq.is_finished else None
            if delta or finish:
                outputs.append((seq.seq_id, delta, finish))
        return outputs, prefill_tokens, decode_tokens

    def abort_request(self, seq_id: int) -> bool:
        """中止指定请求并回收其 block 与 GDN state。"""
        aborted = self.scheduler.abort(seq_id)
        if aborted:
            dead_seq_ids = self.scheduler.drain_dead_seq_ids()
            self.worker.release_sequence_states(dead_seq_ids)
        return aborted

    def is_finished(self):
        """返回 scheduler 是否已没有等待或运行中的请求。"""
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """同步生成一批 completion。

        Args:
            prompts: 文本或 token id prompt 列表。
            sampling_params: 单个共享参数或与 prompt 一一对应的参数列表。
            use_tqdm: 是否显示进度条。

        Returns:
            与 ``prompts`` 顺序一致的解码文本列表。
        """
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
            # 只在 tqdm 自身因 completion 更新时刷新终端；逐 decode step 重绘既会
            # 生成巨量日志，也会在短 CUDA Graph step 上引入可观的 host I/O 开销。
            pbar.set_postfix(
                {
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                },
                refresh=False,
            )
            for seq_id, delta, finish in output:
                outputs.setdefault(seq_id, []).extend(delta)
                if finish is not None:
                    pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
