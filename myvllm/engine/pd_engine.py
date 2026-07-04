import os

# TorchInductor 在部分环境下编译极小的 Sampler 会触发 addr2line 符号化挂死；
# PD 原型不需要编译收益，默认关闭 torch.compile（数值等价，走 eager 采样）。
# 须在 import torch 前 setdefault；spawn 子进程继承本环境变量。
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

from collections import deque
from dataclasses import dataclass, fields
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoTokenizer

from myvllm.config import Config
from myvllm.engine.kv_backend import set_attention_backend
from myvllm.engine.model_runner import ModelRunner, get_model_class
from myvllm.engine.sequence import Sequence
from myvllm.layers.linear import set_quant_mode
from myvllm.layers.sampler import Sampler
from myvllm.sampling_params import SamplingParams
from myvllm.utils.context import reset_context
from myvllm.utils.loader import load_model


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """返回覆盖给定 token 数所需的整页 block 数。"""
    return (num_tokens + block_size - 1) // block_size


def kv_bytes(hf_config, seq_len: int, block_size: int, world_size: int = 1) -> int:
    """按 paged block 格式的理论 KV 大小（2 = K/V 两路）。"""
    num_kv_heads = hf_config.num_key_value_heads // world_size
    head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
    nb = blocks_needed(seq_len, block_size)
    return 2 * hf_config.num_hidden_layers * nb * block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize


def extract_kv(kv_cache: torch.Tensor, block_ids: list[int]) -> torch.Tensor:
    """gather 一条序列占用的 block，堆成单张量（连续拷贝，独立生命周期）。
    kv_cache: [2, L, N, block_size, H, D] -> [2, L, len(block_ids), block_size, H, D]"""
    idx = torch.as_tensor(block_ids, dtype=torch.long, device=kv_cache.device)
    return kv_cache[:, :, idx].contiguous()


def scatter_kv(dst_kv_cache: torch.Tensor, dst_block_ids: list[int], payload: torch.Tensor) -> None:
    """把 payload 写进 dst 的指定 block（尾块整块写入，超出 seq_len 的垃圾无害）。"""
    idx = torch.as_tensor(dst_block_ids, dtype=torch.long, device=dst_kv_cache.device)
    dst_kv_cache[:, :, idx] = payload.to(dst_kv_cache.device, dtype=dst_kv_cache.dtype)


class FreeListAllocator:
    """PD worker 私有的极简分页分配器：只管 free block id，不做 hash/prefix cache。"""

    def __init__(self, num_blocks: int):
        self.free: deque[int] = deque(range(num_blocks))

    def alloc(self, n: int) -> list[int]:
        assert len(self.free) >= n, f"KV blocks 不足：需 {n}，剩 {len(self.free)}"
        return [self.free.popleft() for _ in range(n)]

    def free_blocks(self, ids: list[int]) -> None:
        self.free.extend(ids)

    def ensure(self, block_table: list[int], num_tokens: int, block_size: int) -> None:
        need = blocks_needed(num_tokens, block_size) - len(block_table)
        if need > 0:
            block_table.extend(self.alloc(need))


@dataclass
class KVMeta:
    """随 prefill KV payload 传给 decode worker 的请求控制元数据。"""

    req_id: int
    seq_len: int
    first_token: int
    temperature: float
    max_tokens: int
    ignore_eos: bool
    eos: int


class _PDWorkerBase(ModelRunner):
    """复用 ModelRunner 的建模/分页零件，但用自己的 __init__ 走 world_size=1、
    指定端口、enforce_eager、私有 free-list 分配器。不调用 ModelRunner.__init__
    （其含 TP shm loop / cudagraph，对 PD 原型是负担）。"""

    def __init__(self, config, dist_url: str, pd_num_blocks: int = 64):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        Sequence.block_size = self.block_size
        self.enforce_eager = config.enforce_eager
        self.pd_num_blocks = pd_num_blocks
        set_attention_backend(config.attention_backend)
        set_quant_mode(config.quantization)
        self.world_size = 1
        self.rank = 0
        self.event = None
        self.dist_url = dist_url
        self._init_distributed()
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = get_model_class(hf_config)(hf_config)
        self.load_report = load_model(self.model, config.model, metadata=config.quant_artifact_metadata)
        self.sampler = Sampler()
        # PD 原型只分配 FP16 KV，不启用主引擎的 INT8 驱逐分数页；但复用的
        # prepare_prefill() 会统一检查该属性，必须在 warmup 前显式声明边界。
        self.kv_score_sum = None
        self.warmup_model()
        self.allocate_kv_cache()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)
        self.allocator = FreeListAllocator(config.num_kvcache_blocks)

    def allocate_kv_cache(self):
        """固定小 KV cache，绕开 ModelRunner 贪心显存探测。
        原型串行单序列只需几十个 block；两个 worker 共享一张卡，贪心抢显存会互相饿死。"""
        config = self.config
        hf_config = config.hf_config
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        config.num_kvcache_blocks = self.pd_num_blocks
        self.kv_cache = torch.empty(
            2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim
        )
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1


class PrefillWorker(_PDWorkerBase):
    """执行完整 prompt prefill，并导出独立生命周期的 paged KV payload。"""

    @torch.inference_mode()
    def prefill(self, token_ids, temperature, max_tokens, ignore_eos):
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, ignore_eos=ignore_eos)
        seq = Sequence(token_ids, sp)
        self.allocator.ensure(seq.block_table, seq.num_tokens, self.block_size)
        seq.num_cached_tokens = 0
        seq.num_scheduled_tokens = seq.num_tokens
        first_token = self.run([seq], True)[0]  # 写 KV 进 cache + 采样首 token
        payload = extract_kv(self.kv_cache, seq.block_table)  # 独立拷贝
        self.allocator.free_blocks(seq.block_table)  # KV 已拷入 payload，块可回收
        return first_token, payload


class DecodeWorker(_PDWorkerBase):
    """接收 prefill payload、重建本地 block table 并持续 decode。"""

    def _stop(self, seq, meta) -> bool:
        last = seq.last_token
        return (not meta.ignore_eos and last == meta.eos) or seq.num_completion_tokens >= meta.max_tokens

    @torch.inference_mode()
    def decode(self, payload, meta, emit, on_scattered=None):
        seq_len = meta.seq_len
        block_table: list[int] = []
        self.allocator.ensure(block_table, seq_len + 1, self.block_size)  # 预留首生成 token
        nb_recv = blocks_needed(seq_len, self.block_size)
        scatter_kv(self.kv_cache, block_table[:nb_recv], payload)
        if on_scattered is not None:
            torch.cuda.synchronize()  # 确保 scatter kernel 完成再 ack
            on_scattered()

        sp = SamplingParams(temperature=meta.temperature, max_tokens=meta.max_tokens, ignore_eos=meta.ignore_eos)
        seq = Sequence([0] * seq_len + [meta.first_token], sp)  # 占位 prompt id + 首 token
        seq.num_prompt_tokens = seq_len
        seq.is_prefill = False
        seq.block_table = block_table
        seq.num_cached_tokens = seq_len

        emit(meta.first_token)  # 首 token 已在 prefill 采出
        if self._stop(seq, meta):
            self.allocator.free_blocks(seq.block_table)
            return

        temps = torch.tensor([meta.temperature], dtype=torch.float32, device="cuda")
        while True:
            self.allocator.ensure(seq.block_table, seq.num_tokens, self.block_size)
            input_ids, positions = self.prepare_decode([seq])
            logits = self.run_model(input_ids, positions, False)
            token = int(self.sampler(logits, temps).item())
            reset_context()
            seq.append_token(token)
            emit(token)
            if self._stop(seq, meta):
                break
        self.allocator.free_blocks(seq.block_table)


def _assert_ipc_compatible():
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    assert "expandable_segments:True" not in conf, (
        "expandable_segments:True 与 CUDA IPC 不兼容，请在启动前取消该环境变量"
    )


def _prefill_main(config, dist_url, prefill_in, kv_queue, ack_q, ready_ev, use_ipc, pd_num_blocks):
    w = PrefillWorker(config, dist_url, pd_num_blocks)
    ready_ev.set()
    while True:
        item = prefill_in.get()
        if item is None:
            break
        req_id, token_ids, temp, maxt, ign = item
        torch.cuda.synchronize()
        t0 = perf_counter()
        first, payload = w.prefill(token_ids, temp, maxt, ign)
        torch.cuda.synchronize()
        prefill_ms = (perf_counter() - t0) * 1e3
        meta = KVMeta(req_id, len(token_ids), first, temp, maxt, ign, config.eos)
        if use_ipc:
            kv_queue.put((payload, meta, prefill_ms))
            ack_q.get()  # 等 decode scatter 完成，payload 期间保持存活
            del payload
        else:
            kv_queue.put((payload.cpu(), meta, prefill_ms))
            del payload
    dist.destroy_process_group()


def _decode_main(config, dist_url, kv_queue, result_out, ack_q, ready_ev, use_ipc, pd_num_blocks):
    w = DecodeWorker(config, dist_url, pd_num_blocks)
    ready_ev.set()
    while True:
        item = kv_queue.get()
        if item is None:
            break
        payload, meta, prefill_ms = item
        torch.cuda.synchronize()
        t_recv = perf_counter()
        gpu_payload = payload if use_ipc else payload.cuda()
        toks = []
        t_scatter = t_recv

        def on_scattered():
            nonlocal t_scatter
            t_scatter = perf_counter()
            if use_ipc:
                ack_q.put(1)

        w.decode(gpu_payload, meta, emit=toks.append, on_scattered=on_scattered)
        torch.cuda.synchronize()
        t_end = perf_counter()
        transfer_ms = (t_scatter - t_recv) * 1e3
        decode_ms = (t_end - t_scatter) * 1e3
        result_out.put(
            (meta.req_id, toks, {"prefill_ms": prefill_ms, "transfer_ms": transfer_ms, "decode_ms": decode_ms})
        )
    result_out.put(None)
    dist.destroy_process_group()


class PDEngine:
    """prefill/decode 双进程原型的协调器。

    两个 worker 各自拥有模型与 KV allocator；跨进程只传复制后的 paged payload
    或显式 CUDA IPC handle，不共享主引擎的 prefix cache 与 block manager。
    """

    def __init__(self, model, use_ipc=False, worker_gpu_util=0.35, pd_num_blocks=64, **kwargs):
        _assert_ipc_compatible()
        config_fields = {f.name for f in fields(Config)}
        ckw = {k: v for k, v in kwargs.items() if k in config_fields}
        ckw["gpu_memory_utilization"] = worker_gpu_util
        self.pd_num_blocks = pd_num_blocks
        self.config = Config(model, **ckw)
        Sequence.block_size = self.config.kvcache_block_size
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
        self.config.eos = self.tokenizer.eos_token_id
        self.use_ipc = use_ipc

        ctx = mp.get_context("spawn")
        self.prefill_in = ctx.Queue()
        self.kv_queue = ctx.Queue()
        self.result_out = ctx.Queue()
        self.ack_q = ctx.Queue()
        ready_p, ready_d = ctx.Event(), ctx.Event()

        # prefill 先起并分配 KV，再起 decode，避免同时探测 free 显存打架
        # 端口避开 LLMEngine 的默认 2333，防止与参照引擎/前次残留撞 EADDRINUSE
        self.p_proc = ctx.Process(
            target=_prefill_main,
            args=(
                self.config,
                "tcp://localhost:2555",
                self.prefill_in,
                self.kv_queue,
                self.ack_q,
                ready_p,
                use_ipc,
                pd_num_blocks,
            ),
        )
        self.p_proc.start()
        ready_p.wait()
        self.d_proc = ctx.Process(
            target=_decode_main,
            args=(
                self.config,
                "tcp://localhost:2556",
                self.kv_queue,
                self.result_out,
                self.ack_q,
                ready_d,
                use_ipc,
                pd_num_blocks,
            ),
        )
        self.d_proc.start()
        ready_d.wait()
        self.last_stats = {}

    def generate(self, prompts, sampling_params):
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        ids = [self.tokenizer.encode(p) if isinstance(p, str) else p for p in prompts]
        results = {}
        for req_id, (tok_ids, sp) in enumerate(zip(ids, sampling_params)):
            if sp.uses_distribution_filters or sp.presence_penalty != 0:
                raise ValueError("PD engine 暂不支持 top-p/top-k/min-p/presence penalty")
            # 串行：投一个，收完一个再投下一个（prefill i 完才发 i+1）
            self.prefill_in.put((req_id, tok_ids, sp.temperature, sp.max_tokens, sp.ignore_eos))
            rid, toks, stats = self.result_out.get()
            results[rid] = toks
            self.last_stats[rid] = stats
        outputs = []
        for req_id in sorted(results):
            token_ids = results[req_id]
            outputs.append({"text": self.tokenizer.decode(token_ids), "token_ids": token_ids})
        return outputs

    def close(self):
        self.prefill_in.put(None)
        self.kv_queue.put(None)
        self.p_proc.join()
        self.d_proc.join()
