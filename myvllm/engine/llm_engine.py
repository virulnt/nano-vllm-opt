import atexit
from dataclasses import fields
from time import perf_counter

import torch
import torch.multiprocessing as mp
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from myvllm.config import Config
from myvllm.engine.eviction import PagedEvictionRunner
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams


def _finish_reason(seq: Sequence, eos: int) -> str:
    # eos 命中优先于 max_tokens（与 scheduler 的判停顺序一致）
    if not seq.ignore_eos and seq.last_token == eos:
        return "stop"
    return "length"


class LLMEngine:
    """串联调度器、rank-0 runner 与 tensor-parallel workers 的同步引擎。

    引擎拥有请求状态与 worker 生命周期；每次 ``step`` 先调度一个批次，再提交
    模型结果。KV active reclaim 发生在 scheduler 分配失败路径；多进程 worker
    只执行 rank-local 模型计算，不修改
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
        if config.preemption_recovery == "hybrid_swap":
            self.scheduler.set_hybrid_swap_hooks(self)
        if self.scheduler.hybrid_host_index is not None:
            self.scheduler.set_hybrid_prefix_hooks(self)
        # Scheduler 持有 CRITICAL 状态和触发决策；engine 只把 rank0 score tensor
        # 与同一个 BlockManager 绑定成 reclaim 执行器。
        self.eviction = (
            PagedEvictionRunner(
                self.scheduler.block_manager,
                config.kvcache_block_size,
                config.kv_eviction_min_retained_tokens,
                config.kv_eviction_recent_window,
                lambda: self.model_runner.kv_score_sum,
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

        副作用是销毁 ``model_runner``、等待 worker 退出并清空进程表。
        """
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
        """将一个文本或 token prompt 加入 scheduler。

        Args:
            prompt: 原始文本或已编码 token id。
            sampling_params: 该请求的生成参数。

        Raises:
            ValueError: 采样参数与投机解码不兼容。
        """
        if self.config.speculative and (
            sampling_params.uses_distribution_filters or sampling_params.presence_penalty != 0
        ):
            raise ValueError("speculative decoding 暂不支持 top-p/top-k/min-p/presence penalty")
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
            return self.model_runner.call("_prefill_logits", seq)
        finally:
            bm.deallocate(seq)
            self.model_runner.call("release_sequence_states", [seq.seq_id])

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
            return self.model_runner.call("_prefill_logits_chunked", seq, chunk_size)
        finally:
            bm.deallocate(seq)
            self.model_runner.call("release_sequence_states", [seq.seq_id])

    def prefix_capture_available(self) -> bool:
        return self.model_runner.call("prefix_capture_available")

    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool:
        """转发 GDN 检查点 capture；pinned 存储只在 rank 0，不做跨 rank 广播。"""
        return self.model_runner.call("start_prefix_capture", seq_id, host_slot)

    def poll_prefix_capture(self, host_slot: int) -> bool:
        return self.model_runner.call("poll_prefix_capture", host_slot)

    def poll_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        return self.model_runner.call("poll_prefix_restore", seq_id, host_slot)

    def prefix_restore_available(self) -> bool:
        return self.model_runner.call("prefix_restore_available")

    def start_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        return self.model_runner.call("start_prefix_restore", seq_id, host_slot)

    def order_prefix_restore_before_compute(self, seq_id: int, host_slot: int) -> None:
        self.model_runner.call("order_prefix_restore_before_compute", seq_id, host_slot)

    def release_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        self.model_runner.call("release_prefix_restore", seq_id, host_slot)

    def cancel_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        self.model_runner.call("cancel_prefix_restore", seq_id, host_slot)

    def release_prefix_capture(self, host_slot: int) -> None:
        self.model_runner.call("release_prefix_capture", host_slot)

    def step(self):
        """调度并执行一个批次，然后提交模型结果。

        Returns:
            ``(outputs, prefill_tokens, decode_tokens)``；每个 output 为
            ``(seq_id, token_ids, finish_reason)``，仅包含本步可见增量。
        """
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            # CUDA D2H/H2D 正在飞行时没有 sequence 可安全执行；下一轮 schedule
            # 会先 poll event。这里不能调用 ModelRunner.run([])。
            return [], 0, 0
        # 增量基线：schedule 已把 draft 暂存进 token_ids（stage_drafts），须扣回
        befores = [seq.num_completion_tokens - len(seq.draft_tokens) for seq in seqs]
        # num_scheduled_tokens 在 postprocess 中会清零，须在此之前统计
        decode_tokens = sum(1 for seq in seqs if not seq.is_prefill)
        # prefill_tokens 扣除 draft 数，只计真实 prefill token
        prefill_tokens = (
            sum(seq.num_scheduled_tokens for seq in seqs) - sum(len(seq.draft_tokens) for seq in seqs) - decode_tokens
        )
        # 无论是否投机都要排空：finish/abort/preempt 在 Scheduler 里无条件登记
        # dead_seq_ids（eagle3 的 draft 状态回收要用），不排空会让该表无限增长。
        dead_seq_ids = self.scheduler.drain_dead_seq_ids()
        if dead_seq_ids:
            # preempted 请求可能在同一 schedule 末尾重新入场；必须在 prepare_* 为它
            # 重新分配 state slot 之前释放旧状态。
            self.model_runner.call("release_sequence_states", dead_seq_ids)
        if self.scheduler.speculative:
            accepted = self.model_runner.call("run_speculative", seqs, None)
            self.scheduler.postprocess_speculative(seqs, accepted)
        else:
            token_ids = self.model_runner.call("run", seqs, is_prefill)
            self.scheduler.postprocess(seqs, token_ids, is_prefill)
        finished_seq_ids = self.scheduler.drain_dead_seq_ids()
        if finished_seq_ids:
            self.model_runner.call("release_sequence_states", finished_seq_ids)
        outputs = []
        for seq, before in zip(seqs, befores):
            delta = seq.completion_token_ids[before:]
            finish = _finish_reason(seq, self.eos) if seq.is_finished else None
            if delta or finish:
                outputs.append((seq.seq_id, delta, finish))
        return outputs, prefill_tokens, decode_tokens

    def start_hybrid_swap_out(self, seq: Sequence) -> None:
        bytes_by_part = self.model_runner.call(
            "start_hybrid_swap_out", seq.seq_id, seq.swap_generation, list(seq.block_table)
        )
        self.scheduler.stats.swap_out_bytes += bytes_by_part["total"]

    def poll_hybrid_swap_out(self, seq: Sequence) -> bool:
        return self.model_runner.call("poll_hybrid_swap_out", seq.seq_id, seq.swap_generation)

    def release_hybrid_swap_source(self, seq: Sequence) -> None:
        self.model_runner.call("release_hybrid_swap_source", seq.seq_id, seq.swap_generation)

    def start_hybrid_restore(self, seq: Sequence, h2d_blocks: list[bool]) -> None:
        h2d_bytes = self.model_runner.call(
            "start_hybrid_restore", seq.seq_id, seq.swap_generation, list(seq.block_table), list(h2d_blocks)
        )
        self.scheduler.stats.swap_in_bytes += h2d_bytes

    def poll_hybrid_restore(self, seq: Sequence) -> bool:
        return self.model_runner.call("poll_hybrid_restore", seq.seq_id, seq.swap_generation)

    def finish_hybrid_restore(self, seq: Sequence) -> None:
        self.model_runner.call("finish_hybrid_restore", seq.seq_id, seq.swap_generation)

    def discard_hybrid_checkpoint(self, seq: Sequence) -> None:
        self.model_runner.call("discard_hybrid_checkpoint", seq.seq_id, seq.swap_generation)

    def discard_failed_hybrid_checkpoint(self, seq: Sequence) -> None:
        self.model_runner.call("discard_failed_hybrid_checkpoint", seq.seq_id, seq.swap_generation)

    def abort_request(self, seq_id: int) -> bool:
        """中止指定请求并回收其 block、draft 与 GDN state。"""
        aborted = self.scheduler.abort(seq_id)
        if aborted:
            dead_seq_ids = self.scheduler.drain_dead_seq_ids()
            self.model_runner.call("release_sequence_states", dead_seq_ids)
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
