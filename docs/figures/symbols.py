"""架构图里的简写 ↔ 代码名：唯一对照表。

图中的维度与公式量一律用这里的简写；函数、kernel、类、Config 字段、存储张量等没有简写的对象照写代码全名。
一个简写只对应一个代码名，不复用；代码不因文档改名。

    python docs/figures/symbols.py            # 输出 docs/README.md「统一维度与记号」表
    python docs/figures/symbols.py 05 03      # 输出指定图底部的「符号 ↔ 代码」行
    python docs/figures/symbols.py --check    # 校验 FIGURES 里引用的简写都在 TABLE 中

只用标准库。
"""

import argparse

# 简写: (代码名, 含义, Qwen3.5-4B 取值)
TABLE = {
    "B": ("len(seqs)", "本步序列数", None),
    "T": ("cu_seqlens_q[-1]", "packed query token 总数；纯单 token decode 时 T=B", None),
    "q_i": ("seq.num_scheduled_tokens", "第 i 条序列本轮 query 数", None),
    "d": ("hidden_size", "hidden size", "2560"),
    "I": ("intermediate_size", "MLP 中间维度", "9216"),
    "P": ("num_blocks", "KV 物理块总数", None),
    "S_blk": ("block_size", "每块 token 数（KV 页长）", "16"),
    "J": ("block_tables.shape[1]", "batch 内最长 block table 的块数", None),
    "L_A": ("full_attention 层数", "full-attention 层数", "8"),
    "L_G": ("linear_attention 层数", "GDN 层数", "24"),
    "R": ("HybridStatePool.capacity", "一个 GDN pool 的 slot 容量（各 pool 分别计算）", None),
    "H_q": ("num_heads", "attention query heads", "16"),
    "H_kv": ("num_kv_heads", "attention KV heads", "4"),
    "D": ("head_dim", "attention head_dim", "256"),
    "H_k": ("num_key_heads", "GDN key heads", "16"),
    "H_v": ("num_value_heads", "GDN value heads", "32"),
    "D_k": ("key_head_dim", "GDN key head_dim", "128"),
    "D_v": ("value_head_dim", "GDN value head_dim", "128"),
    "C": ("conv_dim", "GDN conv 通道数 2H_kD_k+H_vD_v", "8192"),
    "w": ("conv_kernel_size", "GDN 卷积窗口宽度", "4"),
    "M / N_in / N_out": ("GEMM 行数 / input_size / output_size", "Linear 的行数 / 输入宽度 / 输出宽度", None),
    "A_q / s_A": ("x_q / x_scale", "W8A8 量化激活 / per-token scale", None),
    "W_q / s_W": ("weight / weight_scale", "W8A8 量化权重 / per-channel scale", None),
    "K_q / V_q": ("k_cache / v_cache", "8-bit KV payload", None),
    "s_K / s_V": ("k_scales / v_scales", "KV per-token-per-head scale", None),
    "s_min": ("KV_SCALE_MIN", "KV scale 下限", "1e-6"),
    "U": ("num_splits", "decode 沿 context 的 split 数", None),
    "L_max": ("max_context_len", "本批最长 context", None),
    "N_SM": ("sm_count", "SM 数", None),
    "gate_out": ("attention 的 gate（q_proj 后半）", "attention 输出门", None),
    "β": ("beta", "GDN 写入步长 σ(b)", None),
    "g": ("gate（GDN 衰减门）", "GDN 衰减门（log 域，≤0）", None),
    "S_t": ("recurrent_state_cache[state_slots[b]]", "一个请求一层的 GDN recurrent state", None),
    "q_hat / k_hat": ("L2 归一化后的 query / key", "GDN 中 L2 归一化的 q / k", None),
    "h_i": ("hash_blocks 注册的链式 hash", "第 i 块的链式 block hash", None),
    "τ_KV": ("KV 连续命中的 token 边界", "KV 连续命中的 token 边界", None),
    "τ*": ("GDNCheckpointManager.clamp 的返回值", "退到最深可用 GDN checkpoint 后的可恢复边界", None),
    "T1 / T2": ("_t1 / _t2", "ARC 驻留分区（recent / reused）", None),
    "B1 / B2": ("_b1 / _b2", "ARC ghost（只存 hash）", None),
    "T1_active / T2_active": ("_t1_active / _t2_active", "在用块回池后要进入的分区", None),
    "pending_T1 / T2": ("_pending_t1 / _pending_t2", "GDN checkpoint 已预留未发布的归属", None),
    "p": ("target_t1", "ARC 的 T1 目标大小", None),
    "c": ("ARC 容量（capacity）", "ARC 容量", None),
}

# 图编号: (本图用到的简写, 附注行)；图 04、11 不使用简写。
FIGURES = {
    "01": (
        ["T", "d", "R", "P", "H_q", "H_kv", "D", "H_k", "H_v", "D_k", "D_v", "C", "w", "A_q / s_A", "W_q / s_W"],
        "SiLU(gate)·up 中的 gate / up 是 gate_up_proj 输出的前后两半（MLP 专用），不是 attention 输出门或 GDN 衰减门",
    ),
    "02": (["B", "T", "q_i"], None),
    "03": (
        [
            "h_i",
            "τ_KV",
            "τ*",
            "S_blk",
            "L_A",
            "P",
            "H_kv",
            "D",
            "K_q / V_q",
            "s_K / s_V",
            "R",
            "L_G",
            "C",
            "w",
            "H_v",
            "D_k",
            "D_v",
        ],
        "τ_gpu = GPU 层可命中的最深边界；conv / recurrent 两行即 conv_states / recurrent_states 的一份 checkpoint",
    ),
    "05": (
        [
            "T",
            "B",
            "R",
            "d",
            "H_k",
            "H_v",
            "D_k",
            "D_v",
            "C",
            "w",
            "β",
            "g",
            "S_t",
            "q_hat / k_hat",
            "M / N_in / N_out",
            "A_q / s_A",
            "W_q / s_W",
        ],
        None,
    ),
    "06": (
        [
            "T",
            "B",
            "H_q",
            "H_kv",
            "D",
            "P",
            "S_blk",
            "L_A",
            "K_q / V_q",
            "s_K / s_V",
            "s_min",
            "U",
            "L_max",
            "N_SM",
            "gate_out",
            "A_q / s_A",
        ],
        None,
    ),
    "07": (
        ["T1 / T2", "B1 / B2", "T1_active / T2_active", "pending_T1 / T2", "p", "c", "h_i"],
        "ARC 规则在 hybrid/cache_policy.py（adapt_target_t1 / prefers_t1_victim），KV 与 GDN checkpoint 共用",
    ),
    "08": (["B", "d", "C", "w", "R", "H_k", "H_v", "D_k", "D_v", "β", "g", "S_t", "q_hat / k_hat"], None),
    "09": (
        ["T1 / T2", "B1 / B2", "pending_T1 / T2", "p"],
        (
            "GPU 层 FREE / PENDING / PUBLISHED 是概念状态（代码无同名枚举）；"
            "host 层 FREE / CAPTURING / READY = _HOST_FREE / _HOST_CAPTURING / _HOST_READY"
        ),
    ),
    "10": (
        ["T", "d", "I", "M / N_in / N_out", "A_q / s_A", "W_q / s_W", "gate_out", "L_A", "P", "S_blk", "H_kv"],
        "SiLU(gate)·up 中的 gate / up 是 gate_up_proj 输出的前后两半（MLP 专用），不是 gate_out 或 GDN 的 g",
    ),
}


def footer_items(num: str) -> list[str]:
    """某张图底部对照行的条目（`简写 = 代码名`），不含换行；渲染时由绘图端按宽度折行。"""
    syms, _ = FIGURES[num]
    return [f"{s} = {TABLE[s][0]}" for s in syms]


def footer_text(num: str) -> str:
    syms, extra = FIGURES[num]
    text = "符号 ↔ 代码：" + " · ".join(footer_items(num)) if syms else ""
    return text + (("\n" if text else "") + extra if extra else "")


def markdown_table() -> str:
    rows = ["| 简写 | 含义 | 代码名 | Qwen3.5-4B |", "| --- | --- | --- | --- |"]
    for sym, (code, meaning, value) in TABLE.items():
        rows.append(f"| `{sym}` | {meaning} | `{code}` | {value or '—'} |")
    return "\n".join(rows)


def check() -> None:
    unknown = {num: [s for s in syms if s not in TABLE] for num, (syms, _) in FIGURES.items()}
    unknown = {num: syms for num, syms in unknown.items() if syms}
    if unknown:
        raise SystemExit(f"FIGURES 引用了 TABLE 中没有的简写：{unknown}")
    print(f"ok：{len(TABLE)} 个简写，{len(FIGURES)} 张图")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("nums", nargs="*", help="图编号；缺省时输出 README 记号表")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.nums:
        for num in args.nums:
            print(f"[{num.zfill(2)}]\n{footer_text(num.zfill(2))}\n")
    else:
        print(markdown_table())


if __name__ == "__main__":
    main()
