import json
import os
import pickle
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Event
from pathlib import Path

import torch
import torch.distributed as dist

from myvllm.config import Config
from myvllm.engine.hybrid_prefix import is_hybrid_model
from myvllm.engine.hybrid_prefix_offload import (
    HybridPrefixOffloadPool,
    HybridPrefixStagingBusy,
    HybridPrefixTransfer,
)
from myvllm.engine.hybrid_state import (
    HybridStateCheckpointPool,
    HybridStatePool,
    bind_hybrid_state_to_modules,
    host_checkpoint_capacity,
    hybrid_state_bytes,
)
from myvllm.engine.hybrid_swap import HybridSwapManager, chunk_blocks_for_budget
from myvllm.engine.kv_backend import (
    build_kv_backend,
    set_kv_backend,
)
from myvllm.engine.kv_layout import (
    bind_kv_cache_to_modules,
    build_kv_cache,
    kv_block_bytes,
)
from myvllm.engine.sequence import Sequence
from myvllm.engine.speculative import Eagle3Proposer, rejection_verify
from myvllm.layers.linear import (
    set_quant_mode,
    set_w8a8_fp8_gemm_backend,
    set_w8a8_fp8_producer_backend,
    set_w8a8_int8_gemm_backend,
    set_w8a8_int8_producer_backend,
    set_w8a8_producer_fusion,
)
from myvllm.layers.quant import set_fp8_quant_backend, set_int8_quant_backend
from myvllm.layers.sampler import Sampler
from myvllm.models.eagle3 import load_eagle3_checkpoint
from myvllm.models.llama import LlamaForCausalLM
from myvllm.models.qwen3 import Qwen3ForCausalLM, set_decode_qkv_preprocess_backend
from myvllm.models.qwen3_5 import Qwen3_5ForCausalLM
from myvllm.quant.artifact import ARTIFACT_MANIFEST_FILENAME, load_artifact_manifest
from myvllm.utils.context import PrefillGroup, get_context, reset_context, set_context
from myvllm.utils.loader import load_model

# 按 hf_config.architectures 选择模型实现。新增模型只需在此注册。
MODEL_REGISTRY = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    "Qwen3_5ForCausalLM": Qwen3_5ForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
}


def get_model_class(hf_config):
    """按 checkpoint 声明的 architecture 选择本项目已注册的模型实现。"""
    for arch in getattr(hf_config, "architectures", None) or []:
        if arch in MODEL_REGISTRY:
            return MODEL_REGISTRY[arch]
    raise ValueError(f"暂不支持的模型架构 {getattr(hf_config, 'architectures', None)}，已支持：{list(MODEL_REGISTRY)}")


def _preload_native_gemm_extension(quantization: str | None, int8_backend: str, fp8_backend: str) -> None:
    """按执行方案预构建被显式选中的 native GEMM extension。

    只构建本次真正会走到的那一个：INT8 与 FP8 是互斥的执行方案，`Config` 已保证
    非默认后端只能与对应的 `quantization` 组合，这里不重复校验，也不预防性地把
    两条都编译一遍。
    """
    if quantization == "w8a8_int8":
        if int8_backend == "cuda":
            from operators.gemm.cuda import load_extension
        elif int8_backend == "cutlass":
            from operators.gemm.cutlass import load_extension
        else:
            return
        load_extension()
    elif quantization == "w8a8_fp8":
        if fp8_backend == "cuda":
            from operators.quant_fp8.cuda import load_extension
        elif fp8_backend == "cutlass":
            from operators.quant_fp8.cutlass import load_extension
        else:
            return
        load_extension()


class ModelRunner:
    """一个 tensor-parallel rank 的模型、KV cache 与 CUDA graph 执行器。

    rank 0 既可被 ``LLMEngine`` 直接调用，也负责通过共享内存向其余 ranks 广播
    同一方法调用。prepare 阶段把 ``Sequence`` 的主机状态转换为 device metadata；
    layer 侧只通过全局 ``Context`` 读取本轮不可变视图。
    """

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        Sequence.block_size = self.block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self._init_distributed()
        set_decode_qkv_preprocess_backend(config.decode_qkv_preprocess_backend)
        if config.decode_qkv_preprocess_backend == "cuda":
            capability = torch.cuda.get_device_capability(rank)
            if capability != (8, 9):
                raise RuntimeError(f"CUDA decode QK preprocess v1 只支持 sm_89，当前 sm_{capability[0]}{capability[1]}")
            # 显式模式在模型 warmup 与 graph capture 前完成 extension 构建；import 本身不编译。
            from operators.kv_cache.cuda import load_extension as load_kv_extension

            load_kv_extension()
        set_kv_backend(build_kv_backend(config.kvcache_dtype, config.attention_backend))
        set_quant_mode(config.quantization)
        set_w8a8_int8_producer_backend(config.w8a8_int8_producer_backend)
        # 未融合路径的激活量化与 producer 融合核共用同一个后端选择：两者是同一段
        # per-token 量化数学，分开配置只会让"这次跑的到底是哪套 kernel"更难说清。
        set_int8_quant_backend(config.w8a8_int8_producer_backend)
        set_w8a8_fp8_producer_backend(config.w8a8_fp8_producer_backend)
        set_fp8_quant_backend(config.w8a8_fp8_producer_backend)
        set_w8a8_int8_gemm_backend(config.w8a8_int8_gemm_backend)
        set_w8a8_fp8_gemm_backend(config.w8a8_fp8_gemm_backend)
        # 与 decode QK 前处理同理：显式选中的 native backend 在模型构造与 graph capture
        # 前完成 extension 构建，避免首次 forward 把编译（CUTLASS 模板展开尤其慢）
        # 计入请求延迟。构建失败在这里直接抛出，不留到首次 forward 才失败。
        _preload_native_gemm_extension(config.quantization, config.w8a8_int8_gemm_backend, config.w8a8_fp8_gemm_backend)
        self.w8a8_producer_fusion = config.w8a8_producer_fusion
        set_w8a8_producer_fusion(self.w8a8_producer_fusion)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = get_model_class(hf_config)(hf_config)
        self.load_report = load_model(self.model, config.model, metadata=config.quant_artifact_metadata)
        self.eagle3_proposer = None
        if config.speculative and config.speculative_method == "eagle3":
            # 与目标模型同一 torch.set_default_dtype/device 上下文内构造，权重加载
            # 后即已在 cuda + hf_config.dtype 上，无需额外 .to()；embed_tokens 是
            # 对目标模型词嵌入的引用，不是独立权重，见 load_eagle3_checkpoint 的
            # docstring。tp>1 已在 Config.__post_init__ 显式拒绝（EAGLE-3 不支持 TP）。
            eagle3_model = load_eagle3_checkpoint(config.eagle3_model, hf_config, self.model.model.embed_tokens).eval()
            self.eagle3_proposer = Eagle3Proposer(
                eagle3_model, config.num_speculative_tokens, config.eagle3_draft_kv_max_tokens
            )
        self.sampler = Sampler()
        self._bind_gdn_decode_frontend()
        # decode 实际走的是 eager 还是 graph；能力日志与 benchmark 记录它，而不是只记
        # enforce_eager——hybrid 批次没有精确 bucket 时即便 enforce_eager=False 也是 eager。
        # 一次运行里两种路径会混合出现（序列陆续结束会让 batch 落到非 bucket 值），
        # 所以计数而不是只留最后一步。
        self.last_decode_execution: str | None = None
        self.decode_execution_counts: dict[str, int] = {"eager": 0, "graph": 0}
        # KV/GDN state 在 allocate_kv_cache 才存在；warmup 不持久化 cache。
        self.kv_score_sum = None
        self.hybrid_state_pool = None
        self.hybrid_state_checkpoints = None
        self.hybrid_swap_manager = None
        self.hybrid_prefix_offload = None
        # 在飞传输；scheduler 只认槽位号，event 与 staging 归 runner。capture 按
        # host_slot 索引（同一身份同时只会有一趟），restore 必须按 (seq_id, host_slot)
        # 索引——一份 host 检查点可以被多个请求同时读，只按槽位号会互相覆盖。
        self._prefix_captures: dict[int, HybridPrefixTransfer] = {}
        self._prefix_restores: dict[tuple[int, int], HybridPrefixTransfer] = {}
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        if config.quantization in ("w8a8_int8", "w8a8_fp8") and rank == 0:
            self._log_w8a8_runtime()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="myvllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="myvllm")
                self.loop()

    def _init_distributed(self):
        # Benchmark worker 用独立 rendezvous，避免与另一个活跃的单卡 engine 争用默认
        # 2333；未设置环境变量的生产/测试路径保持既有固定地址。
        self.dist_url = getattr(self, "dist_url", os.environ.get("NANO_VLLM_DIST_URL", "tcp://localhost:2333"))
        dist.init_process_group("nccl", self.dist_url, world_size=self.world_size, rank=self.rank)
        torch.cuda.set_device(self.rank)

    def exit(self):
        if self.hybrid_prefix_offload is not None:
            # 先结束在飞的 GDN 传输再拆环境：pinned host 与 staging 都会随进程销毁，
            # 而一趟还没停的 DMA 写进已释放的显存是未定义行为。drain 内部允许同步。
            self.hybrid_prefix_offload.drain()
            self._prefix_captures.clear()
            self._prefix_restores.clear()
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            self.destroy_cudagraph()
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def _log_w8a8_runtime(self) -> None:
        metadata = self.config.quant_artifact_metadata
        manifest_path = Path(self.config.model) / ARTIFACT_MANIFEST_FILENAME
        artifact_triple = None
        if manifest_path.is_file():
            artifact_triple = list(load_artifact_manifest(manifest_path).version_triple)
        print(
            "W8A8_RUNTIME "
            + json.dumps(
                {
                    "artifact_path": metadata.path if metadata else self.config.model,
                    "artifact_triple": artifact_triple,
                    "producer_fusion_enabled": self.w8a8_producer_fusion,
                    # 由模型报告实际接线的融合路径。开关为真不等于每条 producer 都
                    # 融合（Qwen3.5 只融合 GDN 一段），把开关当能力会让 benchmark
                    # 日志与报告引用到并不存在的融合。模型没实现该接口时报 null。
                    "producer_fusion_capability": (
                        capability() if (capability := getattr(self.model, "producer_fusion_capability", None)) else None
                    ),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            flush=True,
        )

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4 : n + 4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4 : n + 4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = (
            self.config.max_num_batched_tokens,
            self.config.max_model_len,
        )
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        if self.config.quantization in ("w8a8_int8", "w8a8_fp8"):
            self._startup_health_check(seqs)
        else:
            self.run(seqs, True)
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def _startup_health_check(self, seqs: list[Sequence]) -> None:
        """正式量化 worker ready 前执行一次固定 token 的 eager logits 检查。"""
        try:
            input_ids, positions = self.prepare_prefill(seqs)
            logits = self.run_model(input_ids, positions, True)
            expected = (len(seqs), self.config.hf_config.vocab_size)
            if tuple(logits.shape) != expected:
                raise RuntimeError(f"W8A8 启动检查 logits 形状应为 {expected}，实际 {tuple(logits.shape)}")
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("W8A8 启动检查发现非有限 logits")
            sampling = self.prepare_sample(seqs) if self.rank == 0 else None
            if self.rank == 0:
                temperatures, _ = sampling
                self.sampler(logits, temperatures)
        finally:
            reset_context()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        if is_hybrid_model(hf_config):
            # 检查点池与 active pool 同 geometry，一起从 cache budget 里扣：两者都是
            # 前向必须常驻的显存，KV block 数只能用剩下的部分去除。
            checkpoint_slots = config.hybrid_state_cache_slots if config.enable_prefix_cache else 0
            # CPU 检查点层的 staging 同样是前向期间常驻的显存，必须在推导 KV block 数
            # **之前**扣掉；等 KV 池吃满显存再补分配只会在第一次 capture 时 OOM。
            host_capacity = host_checkpoint_capacity(hf_config, config.hybrid_state_host_bytes, self.world_size)
            staging_slots = config.hybrid_state_host_staging_slots if host_capacity else 0
            required = hybrid_state_bytes(
                hf_config, config.max_num_seqs + checkpoint_slots + staging_slots, self.world_size
            )
            free, total = torch.cuda.mem_get_info()
            peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
            current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
            available = int(total * config.gpu_memory_utilization) - (total - free) - max(0, peak - current)
            if required >= available:
                raise MemoryError(
                    f"GDN state pool 需要 {required / 2**20:.1f} MiB（active {config.max_num_seqs} + "
                    f"checkpoint {checkpoint_slots} 槽位），但当前 cache budget 仅剩 "
                    f"{max(0, available) / 2**20:.1f} MiB；请降低 max_num_seqs={config.max_num_seqs}、"
                    f"hybrid_state_cache_slots={config.hybrid_state_cache_slots} "
                    f"或 hybrid_state_host_staging_slots={staging_slots}"
                )
            self.hybrid_state_pool = HybridStatePool(
                hf_config,
                config.max_num_seqs,
                torch.device("cuda", self.rank),
                self.world_size,
            )
            bind_hybrid_state_to_modules(self.model, self.hybrid_state_pool)
            if checkpoint_slots:
                self.hybrid_state_checkpoints = HybridStateCheckpointPool(
                    hf_config,
                    checkpoint_slots,
                    torch.device("cuda", self.rank),
                    self.world_size,
                )
            if host_capacity:
                self.hybrid_prefix_offload = HybridPrefixOffloadPool(
                    self.hybrid_state_pool,
                    hf_config,
                    host_capacity,
                    staging_slots,
                    self.world_size,
                )
                print(
                    "HYBRID_PREFIX_HOST_POOL "
                    + json.dumps(
                        {
                            "checkpoints": host_capacity,
                            "host_bytes": self.hybrid_prefix_offload.host_bytes,
                            "staging_slots": staging_slots,
                            "staging_bytes": self.hybrid_prefix_offload.staging_bytes,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # 只有 active KV eviction 消费旁挂 score；关闭时不分配，写入核随之走
        # HAS_SCORE=False。预算除法与真实分配必须使用同一个开关。
        enable_eviction_score = config.kv_eviction_min_retained_tokens is not None
        block_bytes = kv_block_bytes(
            hf_config,
            self.block_size,
            config.kvcache_dtype,
            self.world_size,
            enable_eviction_score,
        )
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        payload, scale_cache, score_sum = build_kv_cache(
            hf_config,
            config.num_kvcache_blocks,
            self.block_size,
            config.kvcache_dtype,
            torch.device("cuda", self.rank),
            self.world_size,
            enable_eviction_score,
        )
        self.kv_cache = payload
        self.kv_scale_cache = scale_cache
        self.kv_score_sum = score_sum
        bound_layers = bind_kv_cache_to_modules(self.model, payload, scale_cache, score_sum)
        if bound_layers != payload.shape[1]:
            raise RuntimeError(f"KV cache 绑定层数应为 {payload.shape[1]}，实际 {bound_layers}")
        if config.preemption_recovery == "hybrid_swap":
            if self.hybrid_state_pool is None:
                raise RuntimeError("hybrid_swap 需要 Qwen3.5 GDN state pool")
            max_blocks_per_checkpoint = (config.max_model_len + self.block_size - 1) // self.block_size
            chunk_blocks = chunk_blocks_for_budget(
                payload, scale_cache, config.hybrid_swap_chunk_bytes, max_blocks_per_checkpoint
            )
            if config.hybrid_swap_host_bytes is None:
                raise RuntimeError("hybrid_swap host 预算未通过 Config 校验")
            self.hybrid_swap_manager = HybridSwapManager(
                payload,
                scale_cache,
                self.hybrid_state_pool,
                config.hybrid_swap_max_checkpoints,
                max_blocks_per_checkpoint,
                chunk_blocks,
                config.hybrid_swap_host_bytes,
            )
            print(
                "HYBRID_SWAP_HOST_POOL "
                + json.dumps(self.hybrid_swap_manager.host_pool_stats(), sort_keys=True),
                flush=True,
            )
            self.hybrid_swap_chunk_blocks = chunk_blocks

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def _bind_gdn_decode_frontend(self) -> None:
        """把 Config 选定的 GDN decode frontend 绑定到模型，并在此处完成 GPU 与 extension 检查。

        Config 只裁决静态可判定的模型、几何与 dtype；GPU 架构和 extension 构建必须在真实
        worker 上判定。extension 在 warmup 与 graph capture 之前构建，首次 forward 不承担
        编译开销；构建失败在这里抛出，不改走 unfused。
        """
        backend = getattr(self.config, "gdn_decode_frontend_backend", "unfused")
        binder = getattr(self.model, "set_gdn_decode_frontend_backend", None)
        if binder is None:
            if backend != "unfused":
                raise RuntimeError(f"当前模型不支持 gdn_decode_frontend_backend={backend!r}")
            return
        if backend == "cuda":
            capability = torch.cuda.get_device_capability(self.rank)
            if capability != (8, 9):
                raise RuntimeError(
                    f"CUDA GDN decode frontend v1 只支持 sm_89，当前 sm_{capability[0]}{capability[1]}"
                )
            from operators.gdn.cuda import load_extension as load_gdn_extension

            load_gdn_extension()
            self._warmup_gdn_decode_frontend()
        self.gdn_decode_frontend_layers = binder(backend)
        if self.rank == 0:
            print(
                "GDN_DECODE_FRONTEND "
                + json.dumps(
                    {
                        "backend": backend,
                        "layers": self.gdn_decode_frontend_layers,
                        "enforce_eager": self.enforce_eager,
                        # hybrid decode 只回放精确 bucket；没有精确 bucket 的 batch 即便
                        # enforce_eager=False 也走 eager，所以配置意图不等于执行模式。
                        "graph_policy": "hybrid-exact-bucket-v1",
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    def _warmup_gdn_decode_frontend(self) -> None:
        """用一份**独立 scratch state** 触发 native 入口的首次开销。

        kernel 首次调用要做一次性的 launch 配置检查并让 runtime 解析 function handle。
        不做这一步，它就会落在 `capture_cudagraph` 的 warmup forward（那时用的是真实
        pool 的 slot 0..bs-1）或第一个真实 decode 请求上。scratch 张量在这里分配、用完
        即弃，不碰任何请求持有的 state。
        """
        from operators.gdn.cuda import causal_conv_update_qkv

        hf_config = self.config.hf_config
        key_heads = hf_config.linear_num_key_heads
        head_dim = hf_config.linear_key_head_dim
        conv_dim = 2 * key_heads * head_dim + hf_config.linear_num_value_heads * hf_config.linear_value_head_dim
        width = hf_config.linear_conv_kernel_dim
        device = torch.device("cuda", self.rank)
        causal_conv_update_qkv(
            torch.zeros(1, conv_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(1, conv_dim, width, dtype=torch.bfloat16, device=device),
            torch.zeros(conv_dim, width, dtype=torch.bfloat16, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            num_key_heads=key_heads,
            head_dim=head_dim,
        )
        torch.cuda.synchronize()

    def _hybrid_state_slots(self, seqs: list[Sequence]) -> "torch.Tensor | None":
        """绑定本批的 GDN active slot，并把命中的前缀检查点载入新建的 slot。

        载入必须发生在本次前向之前，且只对本次新建（``slots_for_with_new`` 已清零）
        的 slot 生效：已在跑的请求 slot 里是它自己一路算过来的历史，覆盖它等于把
        序列的状态回拨到别的前缀。
        """
        pool = getattr(self, "hybrid_state_pool", None)
        if pool is None:
            return None
        sequence_ids = [seq.seq_id for seq in seqs]
        # slot 互异是 GDN 原地写回的前提：同一 slot 出现两次时 `index_copy_` 的写入顺序
        # 未定义，两条请求会互相吃掉对方的 state。唯一性在这里按 host 侧请求身份判定，
        # 每层再用 GPU 检测就要付出 `.item()` 同步。
        if len(set(sequence_ids)) != len(sequence_ids):
            raise RuntimeError(f"同一批次出现重复请求 id：{sequence_ids}")
        slots, newly_allocated = pool.slots_for_with_new(sequence_ids)
        for seq, is_new in zip(seqs, newly_allocated, strict=True):
            checkpoint_slot = seq.gdn.load_slot
            if checkpoint_slot == -1:
                continue
            if self.hybrid_state_checkpoints is None:
                raise RuntimeError(f"seq {seq.seq_id} 命中 GDN 检查点，但本 worker 没有检查点池")
            if not is_new:
                raise RuntimeError(f"seq {seq.seq_id} 已持有 GDN state slot，不能再载入前缀检查点")
            self.hybrid_state_checkpoints.load_into(pool, seq.seq_id, checkpoint_slot)
        return slots

    def _save_hybrid_checkpoints(self, seqs: list[Sequence]) -> None:
        """把本步末尾正好落在检查点边界的请求状态写回预留槽位。

        只做设备侧拷贝；这份内容要等 Scheduler 在 postprocess 里发布哈希后才可被
        别的请求命中，中途失败的槽位由 ``HybridStateIndex.abort`` 回收。
        """
        if self.hybrid_state_checkpoints is None:
            return
        for seq in seqs:
            checkpoint_slot = seq.gdn.save_slot
            if checkpoint_slot != -1:
                self.hybrid_state_checkpoints.save_from(self.hybrid_state_pool, seq.seq_id, checkpoint_slot)

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        query_lengths = []
        key_lengths = []
        fresh_flags = []
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            # token 内容与 RoPE 位置按真实序号；KV 可见长度与物理寻址按保留
            # 口径——混合批里被驱逐的 decode 序列块表已紧凑化，真实下标会越界。
            # prefill 序列驱逐恒为 0，两条口径自然重合。
            seqlen_k = end - seq.num_evicted_tokens
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            query_lengths.append(seqlen_q)
            key_lengths.append(seqlen_k)
            fresh_flags.append(seq.num_cached_tokens == 0)
            if not seq.block_table:  # warmup
                continue
            write_start = start - seq.num_evicted_tokens
            write_end = end - seq.num_evicted_tokens
            start_block = write_start // self.block_size
            end_block = (write_end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += write_start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + write_end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if any(not fresh for fresh in fresh_flags):
            block_tables = self.prepare_block_tables(seqs)
        cu_seqlens_q_host = cu_seqlens_q
        cu_seqlens_k_host = cu_seqlens_k
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # 分组键决定 attention 的读取语义：fresh 读原精度 K/V，cache-backed 读分页 cache，
        # 而 cache-backed 且本步只有 1 个 query token 的行就是混批里的 decode 序列——它们
        # 的形状满足 decode kernel 的入参约定，单独成组后可以避开 tiled paged prefill
        # 「一个 CTA 串完整条 KV」的固定开销。投机解码下 decode 行的 q_len 是 1+draft>1，
        # 不落进这一支，仍走 prefill kernel。
        group_keys = [
            (fresh, not fresh and length == 1) for fresh, length in zip(fresh_flags, query_lengths, strict=True)
        ]

        prefill_groups = None
        if block_tables is not None and len(set(group_keys)) > 1:
            # mixed batch 仍保持一次 model forward；这里只把 attention metadata 按
            # 分组键的连续 run 切开。量化 backend 会先全批写 cache，再让 fresh run 读
            # 原精度 K/V、其余 run 读分页 payload/scale。
            groups = []
            run_start = 0
            while run_start < len(seqs):
                run_fresh, run_decode = group_keys[run_start]
                run_end = run_start + 1
                while run_end < len(seqs) and group_keys[run_end] == group_keys[run_start]:
                    run_end += 1
                q_start = cu_seqlens_q_host[run_start]
                q_end = cu_seqlens_q_host[run_end]
                local_cu_q = [
                    value - cu_seqlens_q_host[run_start] for value in cu_seqlens_q_host[run_start : run_end + 1]
                ]
                local_cu_k = [
                    value - cu_seqlens_k_host[run_start] for value in cu_seqlens_k_host[run_start : run_end + 1]
                ]
                groups.append(
                    PrefillGroup(
                        query_start=q_start,
                        query_end=q_end,
                        cu_seqlens_q=torch.tensor(local_cu_q, dtype=torch.int32, pin_memory=True).cuda(
                            non_blocking=True
                        ),
                        cu_seqlens_k=torch.tensor(local_cu_k, dtype=torch.int32, pin_memory=True).cuda(
                            non_blocking=True
                        ),
                        max_seqlen_q=max(query_lengths[run_start:run_end]),
                        max_seqlen_k=max(key_lengths[run_start:run_end]),
                        block_tables=(None if run_fresh else block_tables[run_start:run_end].contiguous()),
                        context_lens=(
                            torch.tensor(
                                key_lengths[run_start:run_end], dtype=torch.int32, pin_memory=True
                            ).cuda(non_blocking=True)
                            if run_decode
                            else None
                        ),
                    )
                )
                run_start = run_end
            prefill_groups = tuple(groups)

        state_slots = self._hybrid_state_slots(seqs)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            prefill_groups=prefill_groups,
            query_lengths=tuple(query_lengths),
            state_slots=state_slots,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            # RoPE 位置按真实 token 序号增长；物理寻址（槽位、上下文长度）
            # 一律由保留长度驱动——绝对位置与保留长度分离（stage4 设计 3.6）。
            positions.append(len(seq) - 1)
            context_lens.append(seq.retained_tokens)
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 主机侧列表求最大值，再转张量——`max()` 作用于 CUDA 张量会逐元素
        # 触发设备到主机同步（每个 decode step 同步 batch 次）。与 prepare_prefill
        # 的 max_seqlen_k 算法一致。
        max_seqlen_k = max(context_lens) if context_lens else 0
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        cu_seqlens_q = torch.arange(len(seqs) + 1, dtype=torch.int32, device=input_ids.device)
        state_slots = self._hybrid_state_slots(seqs)
        set_context(
            False,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            query_lengths=(1,) * len(seqs),
            state_slots=state_slots,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = torch.tensor(
            [seq.temperature for seq in seqs], dtype=torch.float32, pin_memory=True
        ).cuda(non_blocking=True)
        if not any(seq.top_p < 1 or seq.top_k > 0 or seq.min_p > 0 for seq in seqs):
            return temperatures, None
        filters = (
            torch.tensor([seq.top_p for seq in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True),
            torch.tensor([seq.top_k for seq in seqs], dtype=torch.int64, pin_memory=True).cuda(non_blocking=True),
            torch.tensor([seq.min_p for seq in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True),
        )
        return temperatures, filters

    @staticmethod
    def apply_presence_penalty(logits: torch.Tensor, seqs: list[Sequence]) -> torch.Tensor:
        """对每条序列历史中出现过的 token 各减一次 presence penalty。"""
        if not any(seq.presence_penalty != 0 for seq in seqs):
            return logits
        adjusted = logits.float().clone()
        for row, seq in enumerate(seqs):
            if seq.presence_penalty == 0:
                continue
            token_ids = torch.tensor(list(set(seq.token_ids)), dtype=torch.int64, device=logits.device)
            adjusted[row, token_ids] -= seq.presence_penalty
        return adjusted

    def _record_decode_execution(self, mode: str) -> None:
        self.last_decode_execution = mode
        self.decode_execution_counts[mode] += 1

    def _hybrid_decode_needs_eager(self, batch_size: int) -> bool:
        """hybrid decode 没有**精确** bucket 时必须 eager，不能回放较大的图。

        GDN 层按 `Context.state_slots` 原地写 conv/recurrent state。用邻近 bucket 回放时
        `[batch_size, bucket)` 这些 padding 行携带的是上一轮（或 capture 时）留下的 slot，
        图会照常为它们算一遍并 `index_copy_` 写回，把那条请求的 state 覆盖成用陈旧
        token 算出的结果——复现见 `tests/quantization/test_gdn_frontend_cudagraph.py`。
        padding 行也无法用哨兵中和：FLA 之前的 `index_select` 不接受负下标。

        这是 hybrid 模型的图调度语义，不是 kernel 失败后的 backend fallback；非 hybrid
        模型的既有 padded graph 行为不变。
        """
        if getattr(self, "hybrid_state_pool", None) is None:
            return False
        return batch_size not in getattr(self, "graphs", {})

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        return_eagle_features: bool = False,
    ):
        if (
            is_prefill
            or self.enforce_eager
            or input_ids.size(0) > 512
            or self._hybrid_decode_needs_eager(input_ids.size(0))
        ):
            if not is_prefill:
                self._record_decode_execution("eager")
            if return_eagle_features:
                hidden_states, fused = self.model(input_ids, positions, True)
                return self.model.compute_logits(hidden_states), fused
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            assert not return_eagle_features, (
                "EAGLE-3 特征暴露只支持 eager/prefill 路径；CUDA graph 与 W8A8 融合"
                "路径下取到的中间态不是训练时的浮点特征分布（见 Qwen3Model.forward）"
            )
            bs = input_ids.size(0)
            context = get_context()
            # hybrid 批次到这里必然精确命中（`_hybrid_decode_needs_eager` 已把其余情况
            # 送去 eager）；非 hybrid 仍取最近的不小于 bs 的 bucket。
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, : context.block_tables.size(1)] = context.block_tables
            if "state_slots" in graph_vars:
                if context.state_slots is None or context.state_slots.numel() != bs:
                    raise RuntimeError("CUDA graph GDN decode 需要与 batch 一一对应的 state_slots")
                graph_vars["state_slots"][:bs] = context.state_slots
            graph.replay()
            self._record_decode_execution("graph")
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        sampling = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        self._save_hybrid_checkpoints(seqs)
        if self.rank == 0:
            temperatures, filters = sampling
            logits = self.apply_presence_penalty(logits, seqs)
            token_ids = (
                self.sampler(logits, temperatures).tolist()
                if filters is None
                else self.sampler(logits, temperatures, *filters).tolist()
            )
        else:
            token_ids = None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def _prefill_logits(self, seq: Sequence) -> torch.Tensor:
        """对单个已分配 block 的序列做一次 prefill，返回全位置 logits (len, vocab)。
        供 eval harness 的 PPL 用；复用 run_speculative 的 logits_indices 模式。

        注意：整段一次性 prefill 是 fresh 路径（block_tables=None），attention 读
        raw FP16 K/V，**不经过 INT8 KV cache 读取**。要度量 KV 量化质量须用
        _prefill_logits_chunked。"""
        input_ids, positions = self.prepare_prefill([seq])
        get_context().logits_indices = torch.arange(len(seq), device=input_ids.device)
        logits = self.run_model(input_ids, positions, True)
        reset_context()
        return logits

    def _prefill_logits_chunked(self, seq: Sequence, chunk_size: int) -> torch.Tensor:
        """cache-aware 分块 teacher forcing：逐块 prefill，返回全位置 logits (len, vocab)。

        第 N 块（N>0）的 num_cached_tokens>0 触发 prepare_prefill 走 prefix 分支，
        经 block table 读取前 N-1 块已量化写入的 KV，从而让 INT8 KV 真正参与
        attention——这是与整段 fresh prefill 的关键区别，也是 KV 量化质量评测的前提。
        第 0 块为 fresh（raw FP16）并写入 cache，两配置共用同一基线，KL/PPL delta 中
        自然抵消。chunk_size=1 最接近逐 token decode，128/256/512 测 chunked prefill。"""
        assert chunk_size >= 1, "chunk_size 必须 >= 1"
        total = len(seq)
        rows = []
        start = 0
        while start < total:
            end = min(start + chunk_size, total)
            seq.num_cached_tokens = start
            seq.num_scheduled_tokens = end - start
            input_ids, positions = self.prepare_prefill([seq])
            get_context().logits_indices = torch.arange(end - start, device=input_ids.device)
            rows.append(self.run_model(input_ids, positions, True))
            reset_context()
            start = end
        return torch.cat(rows, dim=0)

    def verify_seq(self, seq: Sequence, seq_logits: torch.Tensor) -> list[int]:
        # 部分 prefill 未完成：本序列不产出 token
        if seq.is_prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_prompt_tokens:
            return []
        d = len(seq.draft_tokens)
        rows = seq_logits if d > 0 else seq_logits[-1:]
        if seq.temperature == 0:
            # 贪心验证只比较 argmax；避免把零温度送入 softmax 的除法路径。
            return rejection_verify(seq.draft_tokens, rows, self.sampler, temperature=0)
        temps = torch.full((rows.size(0),), seq.temperature, dtype=torch.float32, device=rows.device)
        probs = self.sampler.probs(rows, temps)
        return rejection_verify(seq.draft_tokens, probs, self.sampler, temperature=seq.temperature)

    @torch.inference_mode()
    def run_speculative(self, seqs: list[Sequence], dead_seq_ids: list[int] | None = None) -> list[list[int]] | None:
        """执行一步投机验证；静态驱逐分数由每层 KV store 直接幂等写入。"""
        try:
            is_eagle3 = self.eagle3_proposer is not None
            if is_eagle3:
                if dead_seq_ids:
                    self.eagle3_proposer.release(dead_seq_ids)
                for seq in seqs:
                    # k=0 的 closure step 没有占位，也不会调用 proposer。
                    if not seq.is_prefill and seq.draft_tokens:
                        assert self.eagle3_proposer.has_state(seq.seq_id), (
                            f"seq {seq.seq_id} 预留了 draft 槽位但没有 draft 状态，说明其 prefill 阶段漏了 advance()"
                        )
                        seq.fill_draft_slots(self.eagle3_proposer.propose(seq))

            input_ids, positions = self.prepare_prefill(seqs)
            logits_indices: list[int] = []
            kept: list[int] = []
            spans: list[tuple[int, int]] = []
            offset = 0
            for seq in seqs:
                q = seq.num_scheduled_tokens
                spans.append((offset, q))
                if seq.is_prefill:
                    logits_indices.append(offset + q - 1)
                    kept.append(1)
                else:
                    logits_indices.extend(range(offset, offset + q))
                    kept.append(q)
                offset += q

            context = get_context()
            context.logits_indices = torch.tensor(logits_indices, dtype=torch.int64, device=input_ids.device)
            if is_eagle3:
                logits, fused = self.run_model(input_ids, positions, True, return_eagle_features=True)
            else:
                logits = self.run_model(input_ids, positions, True)
            self._save_hybrid_checkpoints(seqs)
            accepted_lists = None
            if self.rank == 0:
                chunks = torch.split(logits, kept, dim=0)
                accepted_lists = [self.verify_seq(seq, chunk) for seq, chunk in zip(seqs, chunks)]
                if is_eagle3:
                    for seq, accepted, span in zip(seqs, accepted_lists, spans):
                        if seq.speculation_disabled:
                            continue
                        span_offset, query_rows = span
                        seq_fused = fused[span_offset : span_offset + query_rows]
                        if seq.is_prefill:
                            # prefill query 都是真实 token，与 verify 是否产出 next 无关。
                            start = seq.num_cached_tokens
                            tokens = seq.token_ids[start : start + query_rows]
                            self.eagle3_proposer.advance(seq.seq_id, seq_fused, start, tokens)
                        else:
                            # EAGLE 状态只接收 rejection_verify 接受前缀；最终 stop
                            # 截断仍由 scheduler 处理，不影响物理尾槽的幂等静态分数。
                            n = len(accepted)
                            tokens = [seq.last_committed_token()] + accepted[: n - 1]
                            self.eagle3_proposer.advance(
                                seq.seq_id,
                                seq_fused[:n],
                                seq.num_cached_tokens,
                                tokens,
                            )
            return accepted_lists
        finally:
            reset_context()

    def prefix_capture_available(self) -> bool:
        """还有没有空闲 staging 可以再排一趟 D2H。

        调用方据此在**动目录之前**决定放弃：`reserve_capture` 在池满时会淘汰一份
        READY checkpoint，而那次写入根本不会发生。
        """
        if self.hybrid_prefix_offload is None:
            return False
        return self.hybrid_prefix_offload.free_staging() > 0

    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool:
        """由 scheduler 在 postprocess 发起 GDN 快照 + D2H；没有 staging 时返回 False。

        返回 False 是「本次缓存写入跳过」这一条正常策略分支，不是错误：设备错误由
        ``HybridPrefixOffloadPool`` 显式抛出，不会被折叠成容量语义。
        """
        if self.hybrid_prefix_offload is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        try:
            transfer = self.hybrid_prefix_offload.start_capture(host_slot, seq_id)
        except HybridPrefixStagingBusy:
            return False
        self._prefix_captures[host_slot] = transfer
        return True

    def prefix_restore_available(self) -> bool:
        """还有没有资源再接一趟 H2D：一份 staging 加一个空闲 active slot。"""
        if self.hybrid_prefix_offload is None:
            return False
        return self.hybrid_prefix_offload.free_staging() > 0 and self.hybrid_state_pool.free_slots > 0

    def start_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        """为请求预留 active slot 并排一趟 H2D；资源不足时完整回滚后返回 False。"""
        if self.hybrid_prefix_offload is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        if not self.prefix_restore_available():
            return False
        destination_slot = self.hybrid_state_pool.reserve_slot(seq_id)
        try:
            transfer = self.hybrid_prefix_offload.start_restore(host_slot, seq_id)
        except HybridPrefixStagingBusy:
            self.hybrid_state_pool.release_slot(seq_id, destination_slot)
            return False
        self._prefix_restores[seq_id, host_slot] = transfer
        return True

    def finish_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        """让 compute stream 排在 H2D 之后，并交还 staging；active slot 归请求所有。"""
        if self.hybrid_prefix_offload is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        transfer = self._prefix_restores.pop((seq_id, host_slot))
        self.hybrid_prefix_offload.wait_on_compute(transfer)
        self.hybrid_prefix_offload.release(transfer)

    def cancel_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        """放弃一趟在飞的 H2D：先确认拷贝停了，再回收 staging 与 active slot。

        顺序不能反——目标 slot 还在被 DMA 写的时候把它还给别的请求，会让那个请求的
        state 在前向中途被改写。
        """
        if self.hybrid_prefix_offload is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        transfer = self._prefix_restores.pop((seq_id, host_slot), None)
        if transfer is not None:
            self.hybrid_prefix_offload.drain_transfer(transfer)
        self.hybrid_state_pool.release_slot_if_owned(seq_id, transfer.state_slot if transfer else -1)

    def poll_prefix_capture(self, host_slot: int) -> bool:
        if self.hybrid_prefix_offload is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        return self.hybrid_prefix_offload.poll(self._prefix_captures[host_slot])

    def release_prefix_capture(self, host_slot: int) -> None:
        if self.hybrid_prefix_offload is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        self.hybrid_prefix_offload.release(self._prefix_captures.pop(host_slot))

    def poll_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        if self.hybrid_prefix_offload is None:
            raise RuntimeError("hybrid prefix offload pool 未初始化")
        return self.hybrid_prefix_offload.poll(self._prefix_restores[seq_id, host_slot])

    def start_hybrid_swap_out(self, seq_id: int, generation: int, block_ids: list[int]) -> dict[str, int]:
        """由 scheduler 安全点发起 D2H；source KV/GDN 仍保持被请求拥有。"""
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        self.hybrid_swap_manager.start_swap_out(seq_id, generation, block_ids)
        return self.hybrid_swap_manager.checkpoint_bytes(seq_id, generation)

    def poll_hybrid_swap_out(self, seq_id: int, generation: int) -> bool:
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        return self.hybrid_swap_manager.poll_swap_out(seq_id, generation)

    def release_hybrid_swap_source(self, seq_id: int, generation: int) -> None:
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        self.hybrid_swap_manager.release_source(seq_id, generation)

    def start_hybrid_restore(self, seq_id: int, generation: int, block_ids: list[int]) -> None:
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        self.hybrid_swap_manager.start_restore(seq_id, generation, block_ids)

    def poll_hybrid_restore(self, seq_id: int, generation: int) -> bool:
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        return self.hybrid_swap_manager.poll_restore(seq_id, generation)

    def finish_hybrid_restore(self, seq_id: int, generation: int) -> None:
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        self.hybrid_swap_manager.wait_for_restore(seq_id, generation)
        self.hybrid_swap_manager.complete_restore(seq_id, generation)

    def discard_hybrid_checkpoint(self, seq_id: int, generation: int) -> None:
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        self.hybrid_swap_manager.discard_after_completion(seq_id, generation)

    def discard_failed_hybrid_checkpoint(self, seq_id: int, generation: int) -> None:
        if self.hybrid_swap_manager is None:
            raise RuntimeError("hybrid swap manager 未初始化")
        self.hybrid_swap_manager.discard_failed_after_completion(seq_id, generation)

    def release_sequence_states(self, seq_ids: list[int]) -> None:
        """释放 finish/abort/preempt 序列拥有的 draft 与 GDN persistent state。"""
        if self.eagle3_proposer is not None:
            self.eagle3_proposer.release(seq_ids)
        if self.hybrid_state_pool is not None:
            self.hybrid_state_pool.release(seq_ids)

    def release_speculative_states(self, seq_ids: list[int]) -> None:
        """兼容旧调用名；新路径统一释放请求拥有的全部模型侧 state。"""
        self.release_sequence_states(seq_ids)

    @torch.inference_mode()
    def capture_cudagraph(self):
        if hasattr(self, "graphs"):
            self.destroy_cudagraph()
        pool = getattr(self, "hybrid_state_pool", None)
        if pool is not None and pool.free_slots != pool.capacity:
            # warmup 与 capture 都会以 slot 0..bs-1 真跑一遍模型并写回 state。初始化阶段
            # 无人持有 slot，这些写入随后会被 `slots_for_with_new` 的清零覆盖；一旦有活跃
            # 请求就等于用假 token 改写它的历史，只能拒绝而不是先清空请求状态。
            raise RuntimeError(
                f"GDN state pool 仍有 {pool.capacity - pool.free_slots} 个 slot 被请求持有，"
                "不能在此时捕获 CUDA graph"
            )
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # Hybrid 模型的 GDN state 按 sequence slot 读写。图内必须持有稳定地址的 slot
        # 张量，replay 前再把本轮真实 slot 拷入；直接捕获 prepare_decode 产生的临时
        # state_slots 会把首次请求的槽位永久固化到图中。
        state_slots = torch.arange(max_bs, dtype=torch.int64, device=input_ids.device) if self.hybrid_state_pool else None
        self.graph_bs = sorted({bs for bs in [1, 2, 4, 8] if bs <= max_bs} | set(range(16, max_bs + 1, 16)) | {max_bs})
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32, device=input_ids.device),
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
                query_lengths=(1,) * bs,
                state_slots=state_slots[:bs] if state_slots is not None else None,
            )
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
            **({"state_slots": state_slots} if state_slots is not None else {}),
        )
        self.cudagraph_signature = self._current_cudagraph_signature()

    def _current_cudagraph_signature(self) -> tuple[str, ...]:
        """graph 绑定 artifact、KV/preprocess/GEMM/量化 backend 与 kernel 版本。

        全部 backend 选择都必须入签名：它们在图里捕获的是不同 kernel，切后端后复用
        旧图会静默执行上一个后端的 kernel——正是不变式禁止的那类静默路径切换。
        """
        return (
            str(Path(self.config.model).resolve()),
            getattr(self.config, "kvcache_dtype", "fp16"),
            getattr(self.config, "decode_qkv_preprocess_backend", "unfused"),
            getattr(self.config, "w8a8_int8_gemm_backend", "triton"),
            getattr(self.config, "w8a8_int8_producer_backend", "triton"),
            getattr(self.config, "w8a8_fp8_producer_backend", "triton"),
            getattr(self.config, "w8a8_fp8_gemm_backend", "auto_probe"),
            "qwen3-decode-qkv-preprocess-v1",
            "hybrid-exact-bucket-v1",
            getattr(self.config, "gdn_decode_frontend_backend", "unfused"),
            "gdn-decode-frontend-v1",
        )

    def destroy_cudagraph(self) -> None:
        """切换 artifact 或 backend 前清除 runner 持有的全部旧 graph 引用。"""
        graphs = getattr(self, "graphs", None)
        if graphs is not None:
            graphs.clear()
        for name in ("graphs", "graph_pool", "graph_vars", "graph_bs"):
            if hasattr(self, name):
                delattr(self, name)
        self.cudagraph_signature = None
