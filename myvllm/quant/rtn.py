"""RTN 量化与 GPTQ v1 原生 layout 的打包/解包纯函数。

纯函数：不碰文件系统、不依赖 nn.Module、不依赖 GPTQModel，CPU 与 GPU 皆可跑。
这里的 unpack 同时作为 W4A16 checkpoint 格式验证与反量化 oracle。

格式约定（GPTQModel 7.3.1 的 FORMAT.GPTQ，即 v1，已在真实 checkpoint 上核实）：

    qweight: (K // 8, N) int32  —— 沿 K 每 8 个 4bit 值 LSB-first 打进一个 int32
    scales:  (K // g, N) fp16   —— 每 group 每输出列一个
    qzeros:  (K // g, N // 8) int32 —— 沿 N 打包；对称量化下每 nibble 存 7
    g_idx:   (K,) int32 == arange(K) // g（desc_act=False）

零点有两个值，必须分开记：真实零点是 8；v1 序列化前做过 qzeros -= 1，所以
盘上存的是 7，消费方 +1 还原。Marlin 路径不读 qzeros、直接隐含零点 8，
所以 nano-vllm 的 dequant 也硬编码 8——而任何走 qzeros 的参考实现都得先 +1。
"""

import torch

# 对称 4bit 的真实零点
GPTQ_ZERO_POINT = 8
# v1 checkpoint 里 qzeros 的存储值（= 真实零点 - 1）
GPTQ_V1_STORED_ZERO = 7
# 每个 int32 打包多少个 4bit 值
PACK_FACTOR = 8
# 对称 4bit 的正半幅：量化到 [-7, 7] 再加零点
_SYM_MAX = 7.0
# scale 的下界必须取 fp16 能表示的最小正规数：scale 落盘就是 fp16，任何比这更小的
# 下界都会在 .to(float16) 时归零，守卫等于没写。归零的后果是整个 group 静默变成 0，
# 而逐权重误差被其余正常 group 稀释掉，测试抓不住。
# （Qwen3-4B 实测最小非零 scale 8.4e-5，只比这个值高 1.4 倍，余量并不宽。）
_MIN_SCALE = torch.finfo(torch.float16).tiny


def quantize_group_sym(w: torch.Tensor, g_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """对称 group RTN 量化。

    Args:
        w: (N, K) 权重，nn.Linear 的原始朝向（输出维在前）。fp16/bf16 直接传，
           不必先 .float()——内部会在转置那一步一并升到 fp32
        g_size: group 大小，须整除 K

    Returns:
        q: (K, N) uint8，取值 [0, 15]，已加零点 8——注意转置成了 GPTQ 的 K-major
        scales: (K // g_size, N) fp16
    """
    n, k = w.shape
    assert k % g_size == 0, f"K={k} 不能被 group 大小 {g_size} 整除"
    # 先转置后升精度：反过来会多一份全尺寸 fp32 中间张量，且慢三成
    wt = w.t().contiguous().float()                        # (K, N)
    absmax = wt.reshape(k // g_size, g_size, n).abs().amax(dim=1)   # (K//g, N)
    scales = (absmax / _SYM_MAX).clamp(min=_MIN_SCALE)
    scales_exp = scales.repeat_interleave(g_size, dim=0)   # (K, N)
    q = (wt / scales_exp).round().to(torch.int32) + GPTQ_ZERO_POINT
    return q.clamp(0, 15).to(torch.uint8), scales.to(torch.float16)


def pack_int4_gptq(q: torch.Tensor) -> torch.Tensor:
    """(K, N) uint8 nibble → (K//8, N) int32，沿 K 方向 LSB-first 打包。"""
    k, n = q.shape
    assert k % PACK_FACTOR == 0, f"K={k} 不能被 {PACK_FACTOR} 整除"
    # 在 int64 上累加：最高那个 nibble 要左移 28 位，15 << 28 已超出 int32 正区间，
    # 直接在 int32 上做会丢位；累加完再整体转 int32（按位截断，与 GPTQ 一致）。
    grouped = q.to(torch.int64).reshape(k // PACK_FACTOR, PACK_FACTOR, n)
    packed = torch.zeros(k // PACK_FACTOR, n, dtype=torch.int64, device=q.device)
    for i in range(PACK_FACTOR):
        packed |= (grouped[:, i, :] & 0xF) << (4 * i)
    return packed.to(torch.int32)


def unpack_int4_gptq(qweight: torch.Tensor) -> torch.Tensor:
    """(K//8, N) int32 → (K, N) uint8，pack_int4_gptq 的逆。"""
    rows, n = qweight.shape
    shifts = 4 * torch.arange(PACK_FACTOR, device=qweight.device, dtype=torch.int32)
    # 负数右移是算术移位、会拖高位符号，但随后的 & 0xF 把它们全掩掉
    q = (qweight.unsqueeze(1) >> shifts.view(1, PACK_FACTOR, 1)) & 0xF
    return q.reshape(rows * PACK_FACTOR, n).to(torch.uint8)


def dequant_gptq_sym(qweight: torch.Tensor, scales: torch.Tensor, g_size: int) -> torch.Tensor:
    """反量化回 (N, K) fp16，零点按 Marlin 的约定硬编码为 8（不读 qzeros）。

    名字里的 sym 是硬前提，不是修饰：只对 sym=True 的 checkpoint 成立。喂一个
    非对称的进来不会报错，会安静地算出错误权重——这正是量化路径最难查的一类故障，
    所以把前提写进函数名，让调用方在写下这个名字时就得先确认它。
    """
    q = unpack_int4_gptq(qweight).to(torch.float32)        # (K, N)
    scales_exp = scales.float().repeat_interleave(g_size, dim=0)
    w = (q - GPTQ_ZERO_POINT) * scales_exp                 # (K, N)
    return w.t().contiguous().to(torch.float16)


def make_qzeros_v1_sym(k: int, n: int, g_size: int, device=None) -> torch.Tensor:
    """产 v1 对称量化的常量 qzeros：(K//g, N//8) int32，每 nibble 为 7。

    nano-vllm 自己不读 qzeros（Marlin 隐含零点 8），写它纯粹是为了让产物符合
    GPTQ v1 标准格式，能被 GPTQModel / transformers 之类的外部工具加载。
    """
    assert n % PACK_FACTOR == 0, f"N={n} 不能被 {PACK_FACTOR} 整除"
    assert k % g_size == 0, f"K={k} 不能被 group 大小 {g_size} 整除"
    word = 0
    for i in range(PACK_FACTOR):
        word |= GPTQ_V1_STORED_ZERO << (4 * i)             # 0x77777777，正数不溢出
    return torch.full((k // g_size, n // PACK_FACTOR), word, dtype=torch.int32, device=device)


def make_g_idx(k: int, g_size: int, device=None) -> torch.Tensor:
    """产 desc_act=False 的顺序 g_idx：(K,) int32 == arange(K) // g_size。"""
    return torch.arange(k, dtype=torch.int32, device=device) // g_size
