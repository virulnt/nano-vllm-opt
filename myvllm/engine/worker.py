"""单卡 GPU 运行时的资源所有权与生命周期。"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from myvllm.engine import runtime_memory
from myvllm.engine.hybrid.transfer import HybridPrefixTransferManager
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.runtime_backends import (
    bind_model_backends,
    bind_qwen35_cute_producers,
    build_and_load_model,
    build_and_load_mtp,
    install_process_backends,
)
from myvllm.engine.sequence import Sequence
from myvllm.quant.artifact import ARTIFACT_MANIFEST_FILENAME, load_artifact_manifest


class GPUWorker:
    """拥有单卡设备、模型与运行时资源；不管理 scheduler 的主机状态。

    引擎直接调用公开方法，无跨进程 RPC；前缀传输 hook 由 ``prefix_transfer`` 实现。
    """

    def __init__(self, config) -> None:
        self.config = config
        self.device = torch.device("cuda", 0)
        # 必须早于 warmup：warmup 创建的 Sequence 也依赖此全局几何。
        Sequence.block_size = config.kvcache_block_size
        # runtime resource 显式分配在 cuda:0；先重置当前设备，避免进程残留的非零
        # current device 让模型权重与 KV/GDN state 落到不同 GPU。
        torch.cuda.set_device(self.device)
        default_dtype = torch.get_default_dtype()
        try:
            install_process_backends(config)

            torch.set_default_dtype(config.hf_config.dtype)
            torch.set_default_device("cuda")
            self.model, _ = build_and_load_model(config)
            # MTP 共用目标 embedding；独立的 draft 输出头由 runner 准备。MTP 的一层 KV 随主模型一起绑定。
            self.mtp = build_and_load_mtp(config)
            self.runner = ModelRunner(config, self.model, self.mtp)
            self.gdn_decode_frontend_layers = bind_model_backends(self.model, config, config.enforce_eager)
            bind_qwen35_cute_producers(self.model, self.mtp, config)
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
                if self.mtp is not None:
                    # Draft Graph 不包含首遍 KV 写入或 Target 校验，单独捕获和开关。
                    from myvllm.engine.spec_graph import MTPDraftGraphs, SpecVerifyGraphs

                    self.runner.spec_graphs = SpecVerifyGraphs(
                        config, self.model, config.kvcache_block_size, self.device, self.runner.attention_runtime
                    )
                    self.runner.spec_graphs.capture(self.resources.hybrid_state_pool)
                    if config.mtp_draft_cuda_graph:
                        self.runner.mtp_draft_graphs = MTPDraftGraphs(
                            config, self.device, self.runner.attention_runtime, self.runner.spec_graphs.bucket_sizes(),
                        )
                        self.runner.mtp_draft_graphs.capture(self.runner._mtp_draft_step)
                else:
                    self.runner.cudagraphs.capture(self.resources.hybrid_state_pool)
            if config.quantization == "w8a8_fp8":
                self._log_w8a8_runtime()
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)

    def _assert_cudagraph_capture_ready(self) -> None:
        """捕获前检查传输资源已清空，含已完成但未释放的 swap 快照。

        重新捕获前须 drain/discard；GDN 活动槽的空闲检查由 graph manager 负责。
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
        gdn_plan = runtime_memory.plan_runtime_memory(self.config, before_gdn)
        state_resources = runtime_memory.allocate_hybrid_state_resources(gdn_plan, self.config, self.model, self.device)
        after_gdn = runtime_memory.sample_memory_profile()
        plan = runtime_memory.plan_runtime_memory(self.config, before_gdn, after_gdn)
        return runtime_memory.allocate_runtime_resources(
            plan, self.config, self.model, self.device, state_resources, extra_kv_modules=(self.mtp,) if self.mtp else ()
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
                    # 开关不代表所有路径均已融合；由模型报告实际能力，无接口则记 null。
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

    def execute_speculative(self, seqs):
        return self.runner.run_speculative(seqs)

    def save_speculative_checkpoints(self, seqs) -> None:
        """在 CUDA graph replay 之外保存本步接受区间内预留的 GDN checkpoint。"""
        self.runner.save_speculative_checkpoints(seqs)
    def release_sequence_states(self, seq_ids) -> None:
        self.runner.release_sequence_states(seq_ids)

    def prefill_logits(self, seq):
        return self.runner.prefill_logits(seq)

    def prefill_logits_chunked(self, seq, chunk_size: int):
        return self.runner.prefill_logits_chunked(seq, chunk_size)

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
            # 先结束 DMA，防止继续写入已释放的 host / staging；drain 允许同步。
            self.resources.hybrid_prefix_offload.drain()
        if not self.config.enforce_eager:
            self.runner.cudagraphs.destroy()
            if self.runner.spec_graphs is not None:
                self.runner.spec_graphs.destroy()
            if self.runner.mtp_draft_graphs is not None:
                self.runner.mtp_draft_graphs.destroy()
        # graph 销毁之后才能放掉它引用的 persistent metadata 缓冲。
        self.runner.close()
        torch.cuda.synchronize()
