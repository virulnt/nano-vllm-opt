"""基线配置的唯一定义处：权重精度 × KV Cache 精度。

`perf_matrix.py`、`needle_probe.py`、`scripts/eval_recovery.py` 三条评测链路此前
各自硬编码三配置表，B2（原精度权重 + INT8 KV）因此长期缺列。本模块把四元组
`(label, 权重来源, quantization, kvcache_dtype)` 收敛为一处，调用方只传模型
路径即可展开成完整基线集合。

引擎侧无需任何改动：`build_kv_backend` 只看 `kvcache_dtype`，与 `quantization`
正交，故 B2 是既有参数空间里本就存在、只是没人接线的一格。

B4（FP8 权重 + FP16 KV）是第三条权重血缘，产物为 compressed-tensors
`float-quantized`（FP8_DYNAMIC），与 B1/B3 的 `int-quantized` 不是同一份文件，
故必须单独给路径（`fp8=`）。不给 `fp8` 时默认集合退回原来的四格，而不是
悄悄拿 INT8 产物顶替——两条血缘混用会让"FP8 比 INT8 慢多少"这类结论失真。
"""

from dataclasses import dataclass

from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode

# 权重来源占位符：build_configs 时替换为实际路径。
_FP = "fp"
_W8A8 = "w8a8"
_FP8 = "fp8"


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
    ("w8a8_fp16kv", "B1", "W8A8-INT8 + FP16 KV", _W8A8, "w8a8", "fp16"),
    ("bf16_int8kv", "B2", "原精度权重 + INT8 KV", _FP, None, "int8"),
    ("w8a8_int8kv", "B3", "W8A8-INT8 + INT8 KV", _W8A8, "w8a8", "int8"),
    ("w8a8_fp8_fp16kv", "B4", "W8A8-FP8 + FP16 KV", _FP8, "w8a8_fp8", "fp16"),
]

ALL_LABELS = [row[0] for row in _TABLE]
# 需要 FP8 产物路径才能展开的标签；不传 `fp8=` 时它们不进默认集合。
FP8_LABELS = [row[0] for row in _TABLE if row[3] == _FP8]
# 上下文长度网格：Qwen3-4B 原生上下文 32K，扫到原生上限为止。
LENGTHS = [2048, 4096, 8192, 16384, 32768]


def build_configs(
    fp: str, w8a8: str, labels: list[str] | None = None, *, fp8: str | None = None
) -> list[Baseline]:
    """展开成实际可跑的基线列表。

    Args:
        fp: 原精度权重路径（B0/B2）。
        w8a8: compressed-tensors `int-quantized` 产物路径（B1/B3）。
        labels: 标签子集；None 时给出全部**可展开**的基线——没传 `fp8` 就是
            原来的四格，传了才多出 B4。
        fp8: compressed-tensors `float-quantized`（FP8_DYNAMIC）产物路径（B4）。

    Raises:
        ValueError: 标签不存在，或显式点名 FP8 基线却没给 `fp8` 路径。后者宁可
            报错也不静默丢格：调用方点名了 B4 却拿回四格结果，会把"没跑"读成
            "跑了但没差别"。
    """
    wanted = set(labels) if labels else None
    if wanted is not None:
        unknown = wanted - set(ALL_LABELS)
        if unknown:
            raise ValueError(f"未知基线标签：{sorted(unknown)}，可选 {ALL_LABELS}")
        if fp8 is None and (missing := wanted & set(FP8_LABELS)):
            raise ValueError(f"基线 {sorted(missing)} 需要 --fp8 指向 FP8 产物路径")
    sources = {_FP: fp, _W8A8: w8a8, _FP8: fp8}
    return [
        Baseline(label, code, title, sources[source], quant, kv)
        for label, code, title, source, quant, kv in _TABLE
        if (wanted is None or label in wanted)
        and (source != _FP8 or fp8 is not None)
    ]
