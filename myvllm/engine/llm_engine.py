import atexit
from dataclasses import fields
from time import perf_counter

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from myvllm.config import Config, SamplingParams
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.engine.worker import GPUWorker


def _finish_reason(seq: Sequence, eos: int) -> str:
    # eos 命中优先于 max_tokens（与 scheduler 的判停顺序一致）
    if not seq.ignore_eos and seq.last_token == eos:
        return "stop"
    return "length"


class LLM:
    """同步串联调度、GPU 执行与结果提交，并管理 worker 生命周期。

    scheduler 管请求与 KV 回收；worker 只执行计算与传输，不修改调度状态。
    """

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config) if field.init}
        unknown = sorted(kwargs.keys() - config_fields)
        if unknown:
            raise TypeError(f"未知的 Config 字段：{unknown}")
        config = Config(model, **kwargs)
        self.config = config
        self.worker = GPUWorker(config)
        self.model_runner = self.worker.runner
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.eos = config.eos
        self.scheduler = Scheduler(config)
        if config.preemption_recovery == "hybrid_swap":
            swap = self.worker.resources.hybrid_swap_manager
            if swap is None:
                raise RuntimeError("hybrid swap manager 未初始化")
            self.scheduler.set_hybrid_swap_manager(swap)
        if self.scheduler.hybrid_host_index is not None:
            if self.worker.prefix_transfer is None:
                raise RuntimeError("scheduler 开启了 GDN 检查点 CPU 层，但 worker 没有分配 host 池")
            self.scheduler.set_hybrid_prefix_hooks(self.worker.prefix_transfer)
        atexit.register(self.exit)

    def exit(self):
        """停止 worker 并释放引擎持有的资源；可显式调用且允许重复调用。

        副作用是销毁 worker 持有的 GPU 资源。
        """
        model_runner = getattr(self, "model_runner", None)
        if model_runner is None:
            return
        self.worker.exit()
        # 解除 scheduler 对两类传输资源的引用，避免 atexit 保留 GPU 池。
        self.scheduler._hybrid_swap_manager = None
        self.scheduler._hybrid_prefix_hooks = None
        del self.model_runner
        del self.worker

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """将一个文本或 token prompt 加入 scheduler。

        Args:
            prompt: 原始文本或已编码 token id。
            sampling_params: 该请求的生成参数。MTP 只支持无 presence penalty 的贪心生成。
                前向达到模型长度或物理 KV 容量时，在最后一次采样后以 length 结束。

        Raises:
            ValueError: prompt 为空或超过有效上下文容量，或采样参数与 MTP 不兼容。
        """
        self.scheduler.add(self._make_request(prompt, sampling_params))

    def _make_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> Sequence:
        if self.config.speculative_method == "mtp" and (
            sampling_params.temperature != 0 or sampling_params.presence_penalty != 0
        ):
            raise ValueError("MTP BF16 CuTe Target Verify 要求 temperature=0 且 presence_penalty=0")
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        if not prompt:
            raise ValueError("prompt 必须至少包含一个 token")
        return Sequence(prompt, sampling_params)

    def forward_logits(self, token_ids: list[int]) -> torch.Tensor:
        """为评测计算 teacher-forced 全位置 logits。

        Args:
            token_ids: 完整输入 token 序列。

        Returns:
            ``(len(token_ids), vocab)`` logits。

        Raises:
            ValueError: prompt 超出模型上下文上限。
            RuntimeError: 可用 KV block 不足时。

        强制 fresh 分配以绕过 prefix cache；仅 tp=1 可直接调用。
        """
        bm = self.scheduler.block_manager
        seq = Sequence(list(token_ids))
        seq.num_scheduled_tokens = seq.num_tokens
        if len(bm.free_blocks) < seq.num_blocks:
            raise RuntimeError(f"KV block 不足：需 {seq.num_blocks}，剩 {len(bm.free_blocks)}")
        self.scheduler.validate_prompt_length(seq.num_tokens)
        bm.allocate(seq, 0)
        try:
            return self.model_runner.prefill_logits(seq)
        finally:
            bm.deallocate(seq)
            self.model_runner.release_sequence_states([seq.seq_id])

    def forward_logits_chunked(self, token_ids: list[int], chunk_size: int) -> torch.Tensor:
        """以分块 KV 回读计算 cache-aware teacher-forced logits。

        Args:
            token_ids: 完整输入 token 序列。
            chunk_size: 每次前向写入 cache 的 token 数。

        Returns:
            ``(len(token_ids), vocab)`` logits。

        Raises:
            ValueError: prompt 超出模型上下文上限。
            RuntimeError: 可用 KV block 不足时。

        后块通过 block table 读取前块的（量化）KV；仅 tp=1 可直接调用。
        """
        bm = self.scheduler.block_manager
        seq = Sequence(list(token_ids))
        if len(bm.free_blocks) < seq.num_blocks:
            raise RuntimeError(f"KV block 不足：需 {seq.num_blocks}，剩 {len(bm.free_blocks)}")
        self.scheduler.validate_prompt_length(seq.num_tokens)
        bm.allocate(seq, 0)
        try:
            return self.model_runner.prefill_logits_chunked(seq, chunk_size)
        finally:
            bm.deallocate(seq)
            self.model_runner.release_sequence_states([seq.seq_id])

    def step(self):
        """调度并执行一个批次，然后提交模型结果；前向或结算抛错时先中止整批再重新抛出。"""
        seqs, is_prefill = self.scheduler.schedule()
        dead_seq_ids = self.scheduler.drain_dead_seq_ids()
        if dead_seq_ids:
            # 抢占者的旧 slot 必须早于 prepare_* 回收；空批次也不能跳过，
            # 否则下一步 host 恢复仍被 dead IDs 阻挡，无法重新准入。
            self.model_runner.release_sequence_states(dead_seq_ids)
        if not seqs:
            return [], 0, 0
        # 暂存的 draft 尚未交付；结算后从已提交边界切片，避免每步复制整段生成历史。
        committed_lengths = [seq.num_tokens - len(seq.draft_tokens) for seq in seqs]
        decode_tokens = sum(1 for seq in seqs if not seq.is_prefill)
        prefill_tokens = (
            sum(seq.num_scheduled_tokens for seq in seqs) - sum(len(seq.draft_tokens) for seq in seqs) - decode_tokens
        )
        try:
            if self.scheduler.speculative:
                accepted, drafts = self.model_runner.run_speculative(seqs)
                accepted, prepared = self.scheduler.prepare_speculative_postprocess(seqs, accepted)
                self.model_runner.save_speculative_checkpoints(seqs)
                self.scheduler.postprocess_speculative(seqs, accepted, drafts, prepared)
            else:
                token_ids = self.model_runner.run(seqs, is_prefill)
                self.scheduler.postprocess(seqs, token_ids, is_prefill)
        except BaseException:
            # GDN 前向原地推进活动槽，而 num_cached_tokens 尚未提交，重试会把同一批 token
            # 再叠加一次；结算到一半时也须释放已结束行的槽。
            self.scheduler.abort_batch(seqs)
            self.model_runner.release_sequence_states(self.scheduler.drain_dead_seq_ids())
            raise
        finished_seq_ids = self.scheduler.drain_dead_seq_ids()
        if finished_seq_ids:
            self.model_runner.release_sequence_states(finished_seq_ids)
        outputs = []
        for seq, committed in zip(seqs, committed_lengths):
            delta = seq.token_ids[committed:]
            finish = _finish_reason(seq, self.eos) if seq.is_finished else None
            if delta or finish:
                outputs.append((seq.seq_id, delta, finish))
        return outputs, prefill_tokens, decode_tokens

    def abort_request(self, seq_id: int) -> bool:
        """中止指定请求并回收其 block 与 GDN state。"""
        aborted = self.scheduler.abort(seq_id)
        if aborted:
            dead_seq_ids = self.scheduler.drain_dead_seq_ids()
            self.model_runner.release_sequence_states(dead_seq_ids)
        return aborted

    def is_finished(self):
        """返回 scheduler 是否已没有等待或运行中的请求。"""
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        """在空闲引擎上同步生成一批 completion。

        Args:
            prompts: 文本或 token id prompt 列表。
            sampling_params: 单个共享参数或与 prompt 一一对应的参数列表。
            use_tqdm: 是否显示进度条。

        Returns:
            与 ``prompts`` 顺序一致的结果，每条包含 text 和 token_ids。

        Raises:
            ValueError: 参数列表长度不匹配，或批内某条请求不满足准入条件。
            RuntimeError: 引擎尚有工作，请先通过 step 消费已有请求的输出。

        生成途中任何异常（含 KeyboardInterrupt）都会先取消本批剩余请求，引擎恢复空闲后再抛出。
        """
        if isinstance(sampling_params, list):
            if len(sampling_params) != len(prompts):
                raise ValueError("sampling_params 列表长度必须与 prompts 一致")
        else:
            sampling_params = [sampling_params] * len(prompts)
        if not prompts:
            return []
        if not self.is_finished():
            raise RuntimeError("generate 需要空闲引擎，请先通过 step 完成已有请求")

        seqs = [self._make_request(prompt, sp) for prompt, sp in zip(prompts, sampling_params, strict=True)]
        self.scheduler.add_batch(seqs)
        outputs = {seq.seq_id: [] for seq in seqs}
        del seqs
        try:
            self._run_generate_loop(outputs, len(prompts), use_tqdm)
        except BaseException:
            # 调用方拿不到 seq_id，引擎又要求空闲才能再 generate；中断或失败时由这里取消本批
            # 剩余请求，已结束的 id 在 abort 中返回 False。
            for seq_id in outputs:
                self.abort_request(seq_id)
            raise
        return [{"text": self.tokenizer.decode(tokens), "token_ids": tokens} for tokens in outputs.values()]

    def _run_generate_loop(self, outputs: dict[int, list[int]], total: int, use_tqdm: bool) -> None:
        """驱动 step 直到引擎空闲，把增量 token 累积到 ``outputs``。"""
        with tqdm(
            total=total,
            desc="Generating",
            dynamic_ncols=True,
            disable=not use_tqdm,
        ) as pbar:
            prefill_throughput = decode_throughput = 0.0
            while not self.is_finished():
                t = perf_counter()
                output, prefill_tokens, decode_tokens = self.step()
                elapsed = perf_counter() - t
                if prefill_tokens:
                    prefill_throughput = prefill_tokens / elapsed
                if decode_tokens:
                    decode_throughput = decode_tokens / elapsed
                # 随请求完成刷新，避免每个 decode 步重绘终端。
                pbar.set_postfix(
                    {
                        "Prefill": f"{int(prefill_throughput)}tok/s",
                        "Decode": f"{int(decode_throughput)}tok/s",
                    },
                    refresh=False,
                )
                for seq_id, delta, finish in output:
                    outputs[seq_id].extend(delta)
                    if finish is not None:
                        pbar.update(1)
