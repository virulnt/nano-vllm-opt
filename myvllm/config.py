import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384 # 单次迭代的吞吐边界
    max_num_seqs: int = 512
    max_model_len: int = 4096  # 模型的上下文极限
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = 0
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    # attention 后端（全链路 prefill+decode）："triton"（自研 kernel，默认）| "flash_attn"（对比基线，需装库）
    attention_backend: str = "triton"
    # 量化: None（fp16，默认）| "int8"（W8A8：权重 per-channel int8、激活 per-token 动态 int8）
    quantization: str | None = None

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert self.attention_backend in ("flash_attn", "triton")
        assert self.quantization in (None, "int8")
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings) # 训练时确定的最大绝对上下文长度， 由位置编码确认
