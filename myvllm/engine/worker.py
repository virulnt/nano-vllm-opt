"""单卡 GPU runtime 的所有权边界。"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from myvllm.engine import runtime_memory
from myvllm.engine.hybrid.transfer import HybridPrefixTransferManager
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.runtime_backends import bind_model_backends, build_and_load_model, install_process_backends
from myvllm.engine.sequence import Sequence
from myvllm.quant.artifact import ARTIFACT_MANIFEST_FILENAME, load_artifact_manifest


class GPUWorker:
    """拥有本进程的设备、模型与 runtime resource 生命周期。

    公开方法是 engine 侧（``LLMEngine`` 与 ``RuntimeClient``）直接调用的 typed 接口。
    只支持 tensor_parallel_size=1（``preflight`` 已拒绝其余值）：没有跨进程 RPC 或
    distributed runtime；``rank``/``world_size`` 仅保留给资源规划与既有接口的几何签名。
    Scheduler 的 host-side 状态不进入 worker。
    """

    def __init__(self, config) -> None:
        self.config = config
        self.rank = 0
        self.world_size = config.tensor_parallel_size
        # 必须早于 warmup：warmup 创建的 Sequence 也依赖此全局几何。
        Sequence.block_size = config.kvcache_block_size
        # runtime resource 显式分配在 cuda:0；先重置当前设备，避免进程残留的非零
        # current device 让模型权重与 KV/GDN state 落到不同 GPU。
        torch.cuda.set_device(self.rank)
        default_dtype = torch.get_default_dtype()
        try:
            install_process_backends(config, self.rank)

            torch.set_default_dtype(config.hf_config.dtype)
            torch.set_default_device("cuda")
            self.model, self.load_report = build_and_load_model(config)
            self.runner = ModelRunner(config, self.rank, self.model)
            self.gdn_decode_frontend_layers = bind_model_backends(self.model, config, self.rank, config.enforce_eager)
            self.runner.warmup_model()
            self.resources = self._allocate_runtime_resources()
            self.runner.bind_state_resources(self.resources.hybrid_state_pool, self.resources.hybrid_state_checkpoints)
            self.prefix_transfer = (
                HybridPrefixTransferManager(self.resources.hybrid_prefix_offload, self.resources.hybrid_state_pool)
                if self.resources.hybrid_prefix_offload is not None
                else None
            )
            if not config.enforce_eager:
                self._assert_cudagraph_capture_ready()
                self.runner.cudagraphs.capture(self.resources.hybrid_state_pool)
            if config.quantization in ("w8a8_int8", "w8a8_fp8"):
                self._log_w8a8_runtime()
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)

    def _assert_cudagraph_capture_ready(self) -> None:
        """确认 transfer resource 全部空闲，整个 runtime 才适合 capture。

        当前唯一的 capture 时机是 init（scheduler 尚不存在），这些检查恒真；它为未来
        recapture 预留。``active_count`` 把已完成的 SWAPPED checkpoint 也算在内，口径比
        「in-flight DMA」严格：recapture 前必须先 drain/discard，而不是带着驻留 checkpoint 放行。
        GDN active slot 的空闲检查由 ``CUDAGraphManager.capture`` 自己负责，这里只补它
        不知道的 transfer resource。
        """
        offload = self.resources.hybrid_prefix_offload
        if offload is not None and offload.in_flight() != 0:
            raise RuntimeError(f"GDN 检查点仍有 {offload.in_flight()} 趟 in-flight 传输，不能 capture CUDA graph")
        swap = self.resources.hybrid_swap_manager
        if swap is not None and swap.active_count != 0:
            raise RuntimeError(f"hybrid swap 仍有 {swap.active_count} 份 checkpoint 记录，不能 capture CUDA graph")

    def _allocate_runtime_resources(self):
        """按历史的两次 CUDA 采样顺序分配 GDN、KV 与 swap 资源。"""
        before_gdn = runtime_memory.sample_memory_profile()
        # 从模块解析 planner，使 benchmark probe 能拦截两次预算计算。
        gdn_plan = runtime_memory.plan_runtime_memory(self.config, before_gdn, self.world_size)
        state_resources = runtime_memory.allocate_hybrid_state_resources(
            gdn_plan,
            self.config,
            self.model,
            torch.device("cuda", self.rank),
            self.world_size,
        )
        after_gdn = runtime_memory.sample_memory_profile()
        plan = runtime_memory.plan_runtime_memory(self.config, before_gdn, self.world_size, after_gdn)
        return runtime_memory.allocate_runtime_resources(
            plan,
            self.config,
            self.model,
            torch.device("cuda", self.rank),
            self.world_size,
            self.rank,
            state_resources,
        )

    def _log_w8a8_runtime(self) -> None:
        """记录已加载 artifact 与实际接线的 producer fusion 能力。"""
        metadata = self.config.quant_artifact_metadata
        manifest_path = Path(self.config.model) / ARTIFACT_MANIFEST_FILENAME
        artifact_triple = (
            list(load_artifact_manifest(manifest_path).version_triple) if manifest_path.is_file() else None
        )
        print(
            "W8A8_RUNTIME "
            + json.dumps(
                {
                    "artifact_path": metadata.path if metadata else self.config.model,
                    "artifact_triple": artifact_triple,
                    "producer_fusion_enabled": self.config.w8a8_producer_fusion,
                    # 由模型报告实际接线的融合路径。开关为真不等于每条 producer 都
                    # 融合（Qwen3.5 只融合 GDN 一段），把开关当能力会让 benchmark
                    # 日志与报告引用到并不存在的融合。模型没实现该接口时报 null。
                    "producer_fusion_capability": (
                        capability()
                        if (capability := getattr(self.model, "producer_fusion_capability", None))
                        else None
                    ),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            flush=True,
        )

    def execute(self, seqs, is_prefill):
        return self.runner.run(seqs, is_prefill)

    def execute_speculative(self, seqs, dead_seq_ids):
        return self.runner.run_speculative(seqs, dead_seq_ids)

    def release_sequence_states(self, seq_ids) -> None:
        self.runner.release_sequence_states(seq_ids)

    def prefill_logits(self, seq):
        return self.runner.prefill_logits(seq)

    def prefill_logits_chunked(self, seq, chunk_size: int):
        return self.runner.prefill_logits_chunked(seq, chunk_size)

    def _require_prefix_transfer(self) -> HybridPrefixTransferManager:
        if self.prefix_transfer is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        return self.prefix_transfer

    def prefix_capture_available(self) -> bool:
        return self.prefix_transfer.capture_available() if self.prefix_transfer is not None else False

    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool:
        return self._require_prefix_transfer().start_capture(seq_id, host_slot)

    def poll_prefix_capture(self, host_slot: int) -> bool:
        return self._require_prefix_transfer().poll_capture(host_slot)

    def release_prefix_capture(self, host_slot: int) -> None:
        self._require_prefix_transfer().release_capture(host_slot)

    def prefix_staging_free(self) -> int:
        return self.prefix_transfer.staging_free() if self.prefix_transfer is not None else 0

    def start_prefix_demotion(self, checkpoint_slot: int, host_slot: int) -> bool:
        return self._require_prefix_transfer().start_demotion(checkpoint_slot, host_slot)

    def prefix_restore_available(self) -> bool:
        return self.prefix_transfer.restore_available() if self.prefix_transfer is not None else False

    def start_prefix_restore(self, seq_id: int, host_slot: int, backfill_slot: int = -1) -> bool:
        return self._require_prefix_transfer().start_restore(seq_id, host_slot, backfill_slot)

    def poll_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        return self._require_prefix_transfer().poll_restore(seq_id, host_slot)

    def order_prefix_restore_before_compute(self, seq_id: int, host_slot: int) -> None:
        self._require_prefix_transfer().order_restore_before_compute(seq_id, host_slot)

    def release_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        self._require_prefix_transfer().release_restore(seq_id, host_slot)

    def cancel_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        self._require_prefix_transfer().cancel_restore(seq_id, host_slot)

    def _require_swap_manager(self):
        manager = self.resources.hybrid_swap_manager
        if manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        return manager

    def start_hybrid_swap_out(self, seq_id: int, generation: int, block_ids: list[int]) -> dict[str, int]:
        manager = self._require_swap_manager()
        manager.start_swap_out(seq_id, generation, block_ids)
        return manager.checkpoint_bytes(seq_id, generation)

    def poll_hybrid_swap_out(self, seq_id: int, generation: int) -> bool:
        return self._require_swap_manager().poll_swap_out(seq_id, generation)

    def release_hybrid_swap_source(self, seq_id: int, generation: int) -> None:
        self._require_swap_manager().release_source(seq_id, generation)

    def start_hybrid_restore(self, seq_id: int, generation: int, block_ids: list[int], h2d_blocks: list[bool]) -> int:
        record = self._require_swap_manager().start_restore(seq_id, generation, block_ids, h2d_blocks)
        return record.restore_h2d_bytes

    def poll_hybrid_restore(self, seq_id: int, generation: int) -> bool:
        return self._require_swap_manager().poll_restore(seq_id, generation)

    def finish_hybrid_restore(self, seq_id: int, generation: int) -> None:
        manager = self._require_swap_manager()
        manager.wait_for_restore(seq_id, generation)
        manager.complete_restore(seq_id, generation)

    def discard_hybrid_checkpoint(self, seq_id: int, generation: int) -> None:
        self._require_swap_manager().discard_after_completion(seq_id, generation)

    def discard_failed_hybrid_checkpoint(self, seq_id: int, generation: int) -> None:
        self._require_swap_manager().discard_failed_after_completion(seq_id, generation)

    def exit(self) -> None:
        """结束 DMA 并释放 CUDA graph 持有的 stable inputs。"""
        if self.resources.hybrid_prefix_offload is not None:
            # 先结束 in-flight 的 GDN 传输再拆环境：pinned host 与 staging 都会随进程销毁，
            # 而一趟还没停的 DMA 写进已释放的显存是未定义行为。drain 内部允许同步。
            self.resources.hybrid_prefix_offload.drain()
        if not self.config.enforce_eager:
            self.runner.cudagraphs.destroy()
        # graph 销毁之后才能放掉它引用的 persistent metadata 缓冲。
        self.runner.close()
        torch.cuda.synchronize()
