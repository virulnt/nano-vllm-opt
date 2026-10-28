"""单卡 GPU 运行时的资源所有权与生命周期。"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from myvllm.engine.hybrid.prefix_offload import HybridPrefixTransferManager
from myvllm.engine.kv.backend import KVAttention
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.runtime_backends import (
    bind_model_backends,
    bind_qwen35_cute_producers,
    build_and_load_model,
    build_and_load_mtp,
    install_quantization,
)
from myvllm.engine.runtime_memory import allocate_runtime_resources
from myvllm.engine.sequence import Sequence
from myvllm.layers.attention import Attention
from myvllm.quant.artifact import ARTIFACT_MANIFEST_FILENAME, load_artifact_manifest


class GPUWorker:
    """拥有单卡设备、模型与运行时资源；不管理 scheduler 的主机状态。

    引擎直接调用 runner，无跨进程 RPC；前缀传输由 ``HybridPrefixTransferManager`` 管理。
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
            install_quantization(config)

            torch.set_default_dtype(config.hf_config.dtype)
            torch.set_default_device("cuda")
            self.model = build_and_load_model(config)
            # MTP 共用目标 embedding；独立的 draft 输出头由 runner 准备。MTP 的一层 KV 随主模型一起绑定。
            self.mtp = build_and_load_mtp(config)
            kv_attention = KVAttention(config.kvcache_dtype)
            for model in (self.model, self.mtp):
                if model is not None:
                    for module in model.modules():
                        if isinstance(module, Attention):
                            module.kv_attention = kv_attention
            self.runner = ModelRunner(config, self.model, self.mtp)
            self.gdn_decode_frontend_layers = bind_model_backends(self.model, config, config.enforce_eager)
            bind_qwen35_cute_producers(self.model, self.mtp, config)
            self.runner.warmup_model()
            self.resources = allocate_runtime_resources(
                config, self.model, self.device, extra_kv_modules=(self.mtp,) if self.mtp else ()
            )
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
                    from myvllm.engine.cudagraph import MTPDraftGraphs, SpecVerifyGraphs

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
