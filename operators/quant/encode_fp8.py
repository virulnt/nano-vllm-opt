"""激活（非 KV）量化的 block 归约与 E4M3 舍入策略。"""

import cutlass
from cutlass import Float8E4M3FN, Float32, cute
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl import dsl_user_op

THREADS = 256


@dsl_user_op
def div_rn(a, b, *, loc=None, ip=None):
    # scale 可能是 subnormal；禁止倒数近似和 flush-to-zero。
    return Float32(llvm.inline_asm(
        Float32.mlir_type, [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "div.rn.f32 $0, $1, $2;", "=f,f,f", loc=loc, ip=ip,
    ))


@cute.jit
def encode(v, scale, inv):
    ratio = Float32(0)
    if v == float("inf"):
        ratio = Float32(448)
    elif v == -float("inf"):
        ratio = Float32(-448)
    elif inv == float("inf"):
        ratio = div_rn(v, scale)
    else:
        ratio = v * inv
    if ratio > 448.0:
        ratio = Float32(448)
    elif ratio < -448.0:
        ratio = Float32(-448)
    return Float8E4M3FN(ratio)


@cute.jit
def store_row(values, dst, scales, row, tid, peak, peaks, width: cutlass.Constexpr):
    for step in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(peak, 16 >> step)
        peak = cute.arch.fmax(peak, other)
    if tid % 32 == 0:
        peaks[tid // 32] = peak
    cute.arch.sync_threads()
    for w in cutlass.range_constexpr(THREADS // 32):
        peak = cute.arch.fmax(peak, peaks[w])
    scale = Float32(1)
    if peak > 0:
        scale = div_rn(peak, Float32(448))
    if tid == 0:
        cute.make_tensor(scales + row, (1,))[0] = scale
    inv = div_rn(Float32(1), scale)
    for i in cutlass.range_constexpr(cute.size(values)):
        col = tid + i * THREADS
        if col < width:
            v = Float32(values[i])
            dst[col] = encode(v, scale, inv)
