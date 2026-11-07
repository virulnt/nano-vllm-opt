"""CuTe 裸指针入口的编译缓存与当前流发射。"""

from functools import cache

import cuda.bindings.driver as cuda
import torch
from cutlass import cute
from cutlass.cute.runtime import make_ptr


@cache
def _compile(device, entry, pointer_types, scalars):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("CuTe 算子必须在 CUDA graph capture 前按相同参数预热")
    ptrs = tuple(
        make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=dtype.width // 8)
        for dtype in pointer_types
    )
    # 动态参数只以类型作缓存键；CuTe 数值实例的哈希在每层命中时也会执行。
    examples = tuple(s(1) if isinstance(s, type) else s for s in scalars)
    return cute.compile(entry, *ptrs, *examples, cuda.CUstream(0), options="--enable-tvm-ffi")


def launch(entry, tensors, pointer_types, scalars, *args):
    device = tensors[0].device
    with torch.cuda.device(device):
        compiled = _compile(device, entry, pointer_types, scalars)
        compiled(*(t.data_ptr() for t in tensors), *args, torch.cuda.current_stream(device).cuda_stream)
