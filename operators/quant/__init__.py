"""FP8 激活量化入口：仅在执行 GPU 路径时加载 CuTe DSL。"""


def fp8_quant_per_token(x):
    from .activation_fp8 import quantize_activation

    return quantize_activation('quant', x)


def rmsnorm_quantized_fp8(x, weight, eps, residual=None, *, weight_offset=0.0):
    from .activation_fp8 import quantize_activation

    return quantize_activation('norm' if residual is None else 'residual', x, residual, weight, eps, weight_offset)


def attention_gate_quantized_fp8(x, gate):
    from .activation_fp8 import quantize_activation

    return quantize_activation('attention', x, gate)


def gated_rmsnorm_quantized_fp8(x, gate, weight, eps):
    from .activation_fp8 import quantize_activation

    return quantize_activation('gdn', x, gate, weight, eps)
