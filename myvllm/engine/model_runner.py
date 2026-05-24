import json
import pickle
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Event
from pathlib import Path

import torch
import torch.distributed as dist

from myvllm.config import Config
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
    set_w8a8_int8_producer_backend,
    set_w8a8_path_metrics,
    set_w8a8_producer_fusion,
)
from myvllm.layers.sampler import Sampler
from myvllm.models.eagle3 import load_eagle3_checkpoint
from myvllm.models.llama import LlamaForCausalLM
from myvllm.models.qwen3 import Qwen3ForCausalLM
from myvllm.quant.artifact import ARTIFACT_MANIFEST_FILENAME, load_artifact_manifest
from myvllm.quant.dispatch import (
    bind_runtime,
    current_runtime_signature,
    new_w8a8_path_metrics,
    read_w8a8_path_metrics,
)
from myvllm.utils.context import get_context, reset_context, set_context
from myvllm.utils.loader import load_model

# 按 hf_config.architectures 选择模型实现。新增模型只需在此注册。
MODEL_REGISTRY = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
}


@dataclass(frozen=True, slots=True)
class EvictionScoreSpan:
    """一条序列在 speculative flattened query 中的行区间。"""

    seq_id: int
    offset: int
    query_rows: int
    is_prefill: bool


@dataclass(slots=True)
class PendingEvictionScore:
    """只允许存活到当前 engine step postprocess 的 query score transaction。"""

    delta: torch.Tensor
    slot_mapping: torch.Tensor
    spans: tuple[EvictionScoreSpan, ...]


def first_write_blocks(
    block_table: list[int], start: int, end: int, block_size: int
) -> list[int]:
    """写入区间 [start, end) 内从块内偏移 0 开始写的块号。

    「块首写入」与「_allocate_block 后的首次使用」等价：前缀命中块的槽位
    不在写入区间，chunked prefill 续写块从中途偏移开始，都不会被误选。
    驱逐分数的清零据此在 worker 侧推导，避免跨进程传分配事件。
    """
    start_block = start // block_size
    end_block = (end + block_size - 1) // block_size
    return [
        block_table[i] for i in range(start_block, end_block) if i * block_size >= start
    ]


def get_model_class(hf_config):
    """按 checkpoint 声明的 architecture 选择本项目已注册的模型实现。"""
    for arch in getattr(hf_config, "architectures", None) or []:
        if arch in MODEL_REGISTRY:
            return MODEL_REGISTRY[arch]
    raise ValueError(
        f"暂不支持的模型架构 {getattr(hf_config, 'architectures', None)}，"
        f"已支持：{list(MODEL_REGISTRY)}"
    )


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
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self._init_distributed()
        set_kv_backend(build_kv_backend(config.kvcache_dtype, config.attention_backend))
        set_quant_mode(config.quantization)
        set_w8a8_int8_producer_backend(config.w8a8_int8_producer_backend)
        set_w8a8_fp8_gemm_backend(config.w8a8_fp8_gemm_backend)
        self.w8a8_path_metrics = (
            new_w8a8_path_metrics(torch.device("cuda", rank))
            if config.quantization in ("w8a8_int8", "w8a8_fp8")
            else None
        )
        set_w8a8_path_metrics(self.w8a8_path_metrics)
        self.w8a8_execution_profile = config.w8a8_execution_profile
        if self.w8a8_execution_profile is not None:
            self.w8a8_execution_profile = bind_runtime(
                self.w8a8_execution_profile,
                current_runtime_signature(rank),
                input_dtype=str(hf_config.dtype).removeprefix("torch."),
                strict=config.w8a8_dispatch_strict,
            )
        self.w8a8_producer_fusion = config.w8a8_producer_fusion and (
            self.w8a8_execution_profile is None
            or self.w8a8_execution_profile.compatible
        )
        set_w8a8_producer_fusion(self.w8a8_producer_fusion)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = get_model_class(hf_config)(hf_config)
        self.load_report = load_model(
            self.model, config.model, metadata=config.quant_artifact_metadata
        )
        self.eagle3_proposer = None
        if config.speculative and config.speculative_method == "eagle3":
            # 与目标模型同一 torch.set_default_dtype/device 上下文内构造，权重加载
            # 后即已在 cuda + hf_config.dtype 上，无需额外 .to()；embed_tokens 是
            # 对目标模型词嵌入的引用，不是独立权重，见 load_eagle3_checkpoint 的
            # docstring。tp>1 已在 Config.__post_init__ 显式拒绝（EAGLE-3 不支持 TP）。
            eagle3_model = load_eagle3_checkpoint(
                config.eagle3_model, hf_config, self.model.model.embed_tokens
            ).eval()
            self.eagle3_proposer = Eagle3Proposer(
                eagle3_model, config.num_speculative_tokens, config.eagle3_draft_kv_max_tokens
            )
        self.sampler = Sampler()
        # 驱逐分数张量在 allocate_kv_cache 才存在；warmup 序列无 block_table 不触碰。
        # speculative transaction 绝不能跨 engine step，所有入口都显式检查/清理。
        self.kv_score_sum = None
        self._pending_eviction_score: PendingEvictionScore | None = None
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        self.reset_w8a8_path_metrics()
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
        self.dist_url = getattr(self, "dist_url", "tcp://localhost:2333")
        dist.init_process_group(
            "nccl", self.dist_url, world_size=self.world_size, rank=self.rank
        )
        torch.cuda.set_device(self.rank)

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            self.destroy_cudagraph()
        torch.cuda.synchronize()
        set_w8a8_path_metrics(None)
        dist.destroy_process_group()

    def reset_w8a8_path_metrics(self) -> None:
        """device 上清零，不读取计数器；graph capture 后调用以排除 warmup。"""
        if self.w8a8_path_metrics is not None:
            self.w8a8_path_metrics.zero_()

    def get_w8a8_path_metrics(self) -> dict[str, dict[str, int]]:
        """benchmark 结束时唯一允许的 host 同步读取入口。"""
        if self.w8a8_path_metrics is None:
            return {
                "unfused": {"calls": 0, "token_rows": 0},
                "fused": {"calls": 0, "token_rows": 0},
            }
        return read_w8a8_path_metrics(self.w8a8_path_metrics)

    def _log_w8a8_runtime(self) -> None:
        metadata = self.config.quant_artifact_metadata
        manifest_path = Path(self.config.model) / ARTIFACT_MANIFEST_FILENAME
        artifact_triple = None
        if manifest_path.is_file():
            artifact_triple = list(load_artifact_manifest(manifest_path).version_triple)
        profile = self.w8a8_execution_profile
        fallback_reasons = (
            list(profile.compatibility_reasons)
            if profile is not None
            else ["profile_not_configured"]
        )
        print(
            "W8A8_RUNTIME "
            + json.dumps(
                {
                    "artifact_path": metadata.path if metadata else self.config.model,
                    "artifact_triple": artifact_triple,
                    "profile_id": profile.profile_id if profile else None,
                    "profile_compatible": profile.compatible if profile else None,
                    "producer_fusion_enabled": self.w8a8_producer_fusion,
                    "producer_fusion_capability": {
                        "rmsnorm_qkv": self.w8a8_producer_fusion,
                        "rmsnorm_gate_up": self.w8a8_producer_fusion,
                        "silu_mul_down": self.w8a8_producer_fusion,
                        "o_proj": False,
                    },
                    "fallback_reasons": fallback_reasons,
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
                raise RuntimeError(
                    f"W8A8 启动检查 logits 形状应为 {expected}，实际 {tuple(logits.shape)}"
                )
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("W8A8 启动检查发现非有限 logits")
            temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
            if self.rank == 0:
                self.sampler(logits, temperatures)
        finally:
            reset_context()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # 分数表只被 PagedEviction 消费；关驱逐时不分配，写入核随之走 HAS_SCORE=False。
        # 预算除法与真实分配必须用同一个开关，否则块数会算错 4 字节/块。
        enable_eviction_score = config.kv_eviction_budget_tokens is not None
        block_bytes = kv_block_bytes(
            hf_config,
            self.block_size,
            config.kvcache_dtype,
            self.world_size,
            enable_eviction_score,
        )
        config.num_kvcache_blocks = (
            int(total * config.gpu_memory_utilization - used - peak + current)
            // block_bytes
        )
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
        bind_kv_cache_to_modules(self.model, payload, scale_cache, score_sum)

    def _reset_block_scores(self, block_ids: list[int]) -> None:
        """分配后首写块的驱逐分数清零。

        语义等价于设计中的「_allocate_block 时清零」：分配事件发生在调度进程，
        GPU 张量在 worker 进程，改在首写前的 eager 段清零（同 stream 先于写入核，
        不进 CUDA graph）。前缀命中的共享块不在写入区间，保留首次写入分数。
        """
        if self.kv_score_sum is None or not block_ids:
            return
        idx = torch.tensor(block_ids, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        self.kv_score_sum[idx] = 0.0

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [
            seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs
        ]
        block_tables = torch.tensor(
            block_tables, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        reset_blocks = []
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
            if not seq.block_table:  # warmup
                continue
            write_start = start - seq.num_evicted_tokens
            write_end = end - seq.num_evicted_tokens
            reset_blocks.extend(
                first_write_blocks(
                    seq.block_table, write_start, write_end, self.block_size
                )
            )
            start_block = write_start // self.block_size
            end_block = (write_end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += write_start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = (
                        seq.block_table[i] * self.block_size
                        + write_end
                        - i * self.block_size
                    )
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:  # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        cu_seqlens_q = torch.tensor(
            cu_seqlens_q, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(
            cu_seqlens_k, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        self._reset_block_scores(reset_blocks)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        reset_blocks = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            # RoPE 位置按真实 token 序号增长；物理寻址（槽位、上下文长度）
            # 一律由保留长度驱动——绝对位置与保留长度分离（stage4 设计 3.6）。
            positions.append(len(seq) - 1)
            context_lens.append(seq.retained_tokens)
            slot_mapping.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )
            if seq.last_block_num_tokens == 1:  # 新块首写
                reset_blocks.append(seq.block_table[-1])
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        # 主机侧列表求最大值，再转张量——`max()` 作用于 CUDA 张量会逐元素
        # 触发设备到主机同步（每个 decode step 同步 batch 次）。与 prefill 的
        # max_seqlen_k 算法一致（model_runner.py:362-363）。
        max_seqlen_k = max(context_lens) if context_lens else 0
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        context_lens = torch.tensor(
            context_lens, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        self._reset_block_scores(reset_blocks)
        set_context(
            False,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(
            temperatures, dtype=torch.float32, pin_memory=True
        ).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        return_eagle_features: bool = False,
    ):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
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
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][
                :bs, : context.block_tables.size(1)
            ] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = (
            self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        )
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = (
            self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        )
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
            get_context().logits_indices = torch.arange(
                end - start, device=input_ids.device
            )
            rows.append(self.run_model(input_ids, positions, True))
            reset_context()
            start = end
        return torch.cat(rows, dim=0)

    def verify_seq(self, seq: Sequence, seq_logits: torch.Tensor) -> list[int]:
        # 部分 prefill 未完成：本序列不产出 token
        if (
            seq.is_prefill
            and seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_prompt_tokens
        ):
            return []
        d = len(seq.draft_tokens)
        rows = seq_logits if d > 0 else seq_logits[-1:]
        if seq.temperature == 0:
            # 贪心验证只比较 argmax；避免把零温度送入 softmax 的除法路径。
            return rejection_verify(seq.draft_tokens, rows, self.sampler, temperature=0)
        temps = torch.full(
            (rows.size(0),), seq.temperature, dtype=torch.float32, device=rows.device
        )
        probs = self.sampler.probs(rows, temps)
        return rejection_verify(
            seq.draft_tokens, probs, self.sampler, temperature=seq.temperature
        )

    @torch.inference_mode()
    def run_speculative(
        self, seqs: list[Sequence], dead_seq_ids: list[int] | None = None
    ) -> list[list[int]] | None:
        """执行一步投机验证，并为启用驱逐的组合路径建立 score transaction。"""
        if self._pending_eviction_score is not None:
            raise RuntimeError("上一步 speculative score transaction 尚未提交或丢弃")
        try:
            is_eagle3 = self.eagle3_proposer is not None
            if is_eagle3:
                if dead_seq_ids:
                    self.eagle3_proposer.release(dead_seq_ids)
                for seq in seqs:
                    # k=0 的 closure step 没有占位，也不会调用 proposer。
                    if not seq.is_prefill and seq.draft_tokens:
                        assert self.eagle3_proposer.has_state(seq.seq_id), (
                            f"seq {seq.seq_id} 预留了 draft 槽位但没有 draft 状态，"
                            f"说明其 prefill 阶段漏了 advance()"
                        )
                        seq.fill_draft_slots(self.eagle3_proposer.propose(seq))

            input_ids, positions = self.prepare_prefill(seqs)
            logits_indices: list[int] = []
            kept: list[int] = []
            spans: list[EvictionScoreSpan] = []
            offset = 0
            for seq in seqs:
                q = seq.num_scheduled_tokens
                spans.append(EvictionScoreSpan(seq.seq_id, offset, q, seq.is_prefill))
                if seq.is_prefill:
                    logits_indices.append(offset + q - 1)
                    kept.append(1)
                else:
                    logits_indices.extend(range(offset, offset + q))
                    kept.append(q)
                offset += q

            context = get_context()
            context.logits_indices = torch.tensor(
                logits_indices, dtype=torch.int64, device=input_ids.device
            )
            if self.kv_score_sum is not None:
                score_delta = torch.zeros(
                    offset, dtype=torch.float32, device=input_ids.device
                )
                context.kv_score_delta = score_delta
                self._pending_eviction_score = PendingEvictionScore(
                    score_delta, context.slot_mapping, tuple(spans)
                )

            if is_eagle3:
                logits, fused = self.run_model(
                    input_ids, positions, True, return_eagle_features=True
                )
            else:
                logits = self.run_model(input_ids, positions, True)
            accepted_lists = None
            if self.rank == 0:
                chunks = torch.split(logits, kept, dim=0)
                accepted_lists = [
                    self.verify_seq(seq, chunk) for seq, chunk in zip(seqs, chunks)
                ]
                if is_eagle3:
                    for seq, accepted, span in zip(seqs, accepted_lists, spans):
                        if seq.speculation_disabled:
                            continue
                        seq_fused = fused[
                            span.offset : span.offset + span.query_rows
                        ]
                        if seq.is_prefill:
                            # prefill query 都是真实 token，与 verify 是否产出 next 无关。
                            start = seq.num_cached_tokens
                            tokens = seq.token_ids[start : start + span.query_rows]
                            self.eagle3_proposer.advance(
                                seq.seq_id, seq_fused, start, tokens
                            )
                        else:
                            # EAGLE 状态只接收 rejection_verify 接受前缀；最终 stop
                            # 截断属于 scheduler/score transaction 的独立提交边界。
                            n = len(accepted)
                            tokens = [seq.last_committed_token()] + accepted[: n - 1]
                            self.eagle3_proposer.advance(
                                seq.seq_id,
                                seq_fused[:n],
                                seq.num_cached_tokens,
                                tokens,
                            )
            return accepted_lists
        except Exception:
            self._pending_eviction_score = None
            raise
        finally:
            reset_context()

    def commit_speculative_scores(self, commit_rows_by_seq_id: dict[int, int]) -> None:
        """把 transaction 中每条序列的最终 query 前缀并入正式 block score。"""
        pending = self._pending_eviction_score
        if pending is None:
            raise RuntimeError("没有可提交的 speculative score transaction")
        try:
            expected_ids = {span.seq_id for span in pending.spans}
            if len(expected_ids) != len(pending.spans):
                raise ValueError("score transaction 含重复 seq_id span")
            expected_offset = 0
            for span in pending.spans:
                if span.offset != expected_offset or span.query_rows < 1:
                    raise ValueError(
                        f"seq {span.seq_id} score span 不连续或为空: {span}"
                    )
                expected_offset += span.query_rows
            if (
                pending.delta.dtype != torch.float32
                or pending.delta.ndim != 1
                or not pending.delta.is_contiguous()
                or pending.slot_mapping.dtype != torch.int32
                or pending.slot_mapping.ndim != 1
                or not pending.slot_mapping.is_contiguous()
                or pending.slot_mapping.numel() != expected_offset
                or pending.delta.numel() != expected_offset
                or pending.slot_mapping.device != pending.delta.device
            ):
                raise ValueError("score transaction 的 delta/slot_mapping 契约不合法")
            if self.kv_score_sum is None:
                raise RuntimeError("正式 block score 表不存在，不能提交 transaction")
            if (
                self.kv_score_sum.dtype != torch.float32
                or self.kv_score_sum.ndim != 1
                or not self.kv_score_sum.is_contiguous()
                or self.kv_score_sum.device != pending.delta.device
            ):
                raise ValueError("正式 block score 表契约不合法")
            if set(commit_rows_by_seq_id) != expected_ids:
                raise ValueError(
                    "score commit seq_id 集合不匹配："
                    f"expected={sorted(expected_ids)}, actual={sorted(commit_rows_by_seq_id)}"
                )
            index_parts = []
            for span in pending.spans:
                rows = commit_rows_by_seq_id[span.seq_id]
                if type(rows) is not int or not 0 <= rows <= span.query_rows:
                    raise ValueError(
                        f"seq {span.seq_id} commit_rows={rows!r} 不在 "
                        f"[0, {span.query_rows}]"
                    )
                if span.is_prefill and rows not in (0, span.query_rows):
                    raise ValueError(
                        f"seq {span.seq_id} prefill score 只能全量提交或丢弃，收到 {rows}"
                    )
                if rows:
                    index_parts.append(
                        torch.arange(
                            span.offset,
                            span.offset + rows,
                            dtype=torch.int64,
                            device=pending.delta.device,
                        )
                    )
            if index_parts:
                indices = torch.cat(index_parts)
                slots = pending.slot_mapping[indices]
                valid = slots != -1
                self.kv_score_sum.index_add_(
                    0,
                    (slots[valid] // self.block_size).to(torch.int64),
                    pending.delta[indices][valid],
                )
        finally:
            self._pending_eviction_score = None

    def release_speculative_states(self, seq_ids: list[int]) -> None:
        """同一步释放 finish 序列的 EAGLE 持久状态；ngram 模式为空操作。"""
        if self.eagle3_proposer is not None:
            self.eagle3_proposer.release(seq_ids)

    def discard_speculative_scores(self) -> None:
        """异常退出当前 engine step 时解除 pending transaction 的 device 引用。"""
        self._pending_eviction_score = None

    def assert_no_pending_speculative_scores(self) -> None:
        """驱逐读取正式 score 前验证不存在尚未提交的 query transaction。"""
        if self._pending_eviction_score is not None:
            raise RuntimeError("PagedEviction 前仍存在 pending speculative score transaction")

    @torch.inference_mode()
    def capture_cudagraph(self):
        if hasattr(self, "graphs"):
            self.destroy_cudagraph()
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
        self.graph_bs = sorted(
            {bs for bs in [1, 2, 4, 8] if bs <= max_bs}
            | set(range(16, max_bs + 1, 16))
            | {max_bs}
        )
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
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
        )
        self.cudagraph_signature = self._current_cudagraph_signature()
        self.cudagraph_generation = getattr(self, "cudagraph_generation", 0) + 1

    def _current_cudagraph_signature(self) -> tuple[str, str | None, str]:
        """graph 只属于当前 artifact/profile/kernel 三元组，禁止跨配置复用。"""
        profile = self.w8a8_execution_profile
        return (
            str(Path(self.config.model).resolve()),
            profile.profile_id if profile is not None else None,
            "triton-w8a8-v1",
        )

    def destroy_cudagraph(self) -> None:
        """切换 artifact/profile 前清除 runner 持有的全部旧 graph 引用。"""
        graphs = getattr(self, "graphs", None)
        if graphs is not None:
            graphs.clear()
        for name in ("graphs", "graph_pool", "graph_vars", "graph_bs"):
            if hasattr(self, name):
                delattr(self, name)
        self.cudagraph_signature = None
