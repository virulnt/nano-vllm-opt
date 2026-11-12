"""单卡 CuTe 路径的硬件准入。"""

from functools import cache

import torch


@cache
def require_rtx5090(device: int | torch.device) -> int:
    """调用方传已解析的设备索引；返回分档需要的 SM 数。"""
    prop = torch.cuda.get_device_properties(device)
    if (prop.major, prop.minor) != (12, 0) or prop.name != "NVIDIA GeForce RTX 5090":
        raise RuntimeError(f"CuTe requires RTX 5090 (SM120); got {prop.name} (SM{prop.major}{prop.minor})")
    return prop.multi_processor_count
