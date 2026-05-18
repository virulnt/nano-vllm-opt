"""四组基线配置的唯一定义处：权重精度 × KV Cache 精度的二乘二。

`perf_matrix.py`、`needle_probe.py`、`scripts/eval_recovery.py` 三条评测链路此前
各自硬编码三配置表，B2（原精度权重 + INT8 KV）因此长期缺列。本模块把四元组
`(label, 权重来源, quantization, kvcache_dtype)` 收敛为一处，调用方只传两条模型
路径即可展开成完整基线集合。

引擎侧无需任何改动：`build_kv_backend` 只看 `kvcache_dtype`，与 `quantization`
正交，故 B2 是既有参数空间里本就存在、只是没人接线的一格。
"""

from dataclasses import dataclass

from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode

# 权重来源占位符：build_configs 时替换为实际路径。
_FP = "fp"
_W8A8 = "w8a8"


@dataclass(frozen=True, slots=True)
class Baseline:
    """一组基线的完整身份。"""

    label: str          # 机器可读标签，作 JSON 键
    code: str           # 报告里的编号 B0..B3
    title: str          # 中文表头
    model_path: str
    quantization: str | None
    kvcache_dtype: str

    @property
    def int8_kv(self) -> bool:
        # 经 KVQuantMode 判档，不比字符串：kvcache_dtype 允许别名（"int8"）与
        # 规范名（"int8_per_token_head"）两种拼写，字符串比较会漏掉后者。
        return get_kv_quant_mode(self.kvcache_dtype) is KVQuantMode.INT8_PER_TOKEN_HEAD


# (label, code, 中文表头, 权重来源, quantization, kvcache_dtype)
_TABLE = [
    ("fp16", "B0", "原精度权重 + FP16 KV", _FP, None, "fp16"),
    ("w8a8_fp16kv", "B1", "W8A8 + FP16 KV", _W8A8, "w8a8", "fp16"),
    ("bf16_int8kv", "B2", "原精度权重 + INT8 KV", _FP, None, "int8"),
    ("w8a8_int8kv", "B3", "W8A8 + INT8 KV", _W8A8, "w8a8", "int8"),
]

ALL_LABELS = [row[0] for row in _TABLE]
# 上下文长度网格：Qwen3-4B 原生上下文 32K，扫到原生上限为止。
LENGTHS = [2048, 4096, 8192, 16384, 32768]


def build_configs(fp: str, w8a8: str, labels: list[str] | None = None) -> list[Baseline]:
    """展开成实际可跑的基线列表；labels 为 None 时给出全部四组。"""
    wanted = set(labels) if labels else None
    if wanted is not None:
        unknown = wanted - set(ALL_LABELS)
        if unknown:
            raise ValueError(f"未知基线标签：{sorted(unknown)}，可选 {ALL_LABELS}")
    sources = {_FP: fp, _W8A8: w8a8}
    return [
        Baseline(label, code, title, sources[source], quant, kv)
        for label, code, title, source, quant, kv in _TABLE
        if wanted is None or label in wanted
    ]
