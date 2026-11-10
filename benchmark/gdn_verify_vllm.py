"""RTX 5090 B1T5：vLLM 的 Qwen3.5 GDN MTP verify 链路，与 benchmark/gdn_verify.py 同口径。

分两段运行；vLLM 以 --no-deps 装入本项目环境时两段可用同一环境，依赖冲突时分开：
  reference：本项目环境，从零 conv 历史用分离路径（CuTe conv + SIMT verify + gated_norm）
             算出 5 位置输出与 5 份递归状态，连同输入一起保存。
  vllm：     装有 vLLM 的环境，按 vLLM 自身状态设计执行——递归状态 [HV,V,K]，
             conv 用加宽到 width-1+num_spec 的单窗口加 num_accepted_tokens 平移，而非 5 份 checkpoint。
计时范围取投影之后、out_proj 之前，复现安装版 vLLM 的 eager 算子，再捕获 CUDA Graph：
  0.17：b/a 拷成连续、core_attn_out 清零与写回、Triton conv update、qkv 重排、gating、
        FLA 递归、gated RMSNorm（Qwen3_5GatedDeltaNet.forward）。
  0.32 起：按 QwenGatedDeltaNetAttention 的分派选择。编译了 CUDA MTP op 时可一次执行
        gating、递归与 gated RMSNorm；缺少该 op 的默认配置走 QKV 重排、Triton 融合
        gating/递归、core 写回，再调用 RMSNormGated 的 CUDA 实现。
"""
import argparse
import os
from importlib.metadata import version
from statistics import median
from types import SimpleNamespace

import torch

STEPS_DEFAULT, ROUNDS_DEFAULT = 32, 21


def make_inputs(seed, steps):
    torch.manual_seed(seed)
    rand = lambda *shape: torch.randn(shape, device='cuda', dtype=torch.bfloat16)
    source = rand(steps, 5, 12288)
    ba, log, bias, norm = rand(5, 64), rand(32).float(), rand(32), rand(128)
    w, pool = rand(8192, 4), rand(24, 32, 128, 128)
    return {'source': source, 'ba': ba, 'log': log, 'bias': bias, 'norm': norm, 'w': w, 'pool': pool}


def reference(args):
    from operators.gdn.conv import causal_conv_update_packed_multi
    from operators.gdn.dispatch import gdn_decode_core_simt_multi_packed
    from operators.gdn.gated_norm import gated_norm

    t = make_inputs(args.seed, args.steps)
    # 零 conv 历史让两种 conv 状态布局的初值无需互相换算。
    hist, pool = torch.zeros(24, 8192, 4, device='cuda', dtype=torch.bfloat16), t['pool'].clone()
    dst = torch.arange(5, device='cuda').view(1, 5)
    src, cu = dst[:, 0].clone(), torch.tensor([0, 5], device='cuda')
    x, z = t['source'][0, :, :8192].clone(), t['source'][0, :, 8192:].view(5, 32, 128)
    out = torch.empty(5, 32, 128, device='cuda', dtype=torch.bfloat16)
    causal_conv_update_packed_multi(x, hist, t['w'], src, dst, cu)
    gdn_decode_core_simt_multi_packed(x, t['ba'], t['log'], t['bias'], pool, src, dst, cu, out=out)
    gated_norm(out, z, t['norm'], out=out)
    torch.save({**{k: v.cpu() for k, v in t.items()}, 'out_ref': out.cpu(), 'states_ref': pool[:5].cpu(),
                'state_layout': 'VK', 'seed': args.seed, 'steps': args.steps}, args.data)


def run_vllm(args):
    import vllm
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    modern = tuple(int(x) for x in vllm.__version__.split('.')[:2]) >= (0, 32)
    fused_path = False
    if modern:
        from vllm import _custom_ops as ops
        from vllm import envs

        has_cuda_mtp = hasattr(torch.ops._C, 'fused_gdn_decode_post_conv_mtp')
        kernel = envs.VLLM_GDN_DECODE_KERNEL.strip().lower()
        if kernel == 'cuda' and not has_cuda_mtp and 'VLLM_GDN_DECODE_KERNEL' in os.environ:
            raise RuntimeError('VLLM_GDN_DECODE_KERNEL=cuda requires the compiled CUDA MTP op')
        fused_path = kernel == 'cuda' and has_cuda_mtp
        if not fused_path:
            from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
            from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating_delta_rule_update
            from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

            heads = SimpleNamespace(key_dim=2048, value_dim=4096, tp_size=1, head_k_dim=128, head_v_dim=128)
    else:
        from vllm.model_executor.layers.fla.ops import fused_recurrent_gated_delta_rule
        from vllm.model_executor.layers.fla.ops.layernorm_guard import rmsnorm_fn
        from vllm.model_executor.models.qwen3_next import fused_gdn_gating

    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError('This verify benchmark requires an SM120 GPU')
    d = torch.load(args.data)
    t = {k: v.cuda() for k, v in d.items() if isinstance(v, torch.Tensor)}
    source, inputs = t['source'], t['source'].clone()
    steps = source.size(0)
    # vLLM 把槽号 <= 0 视为无状态（0 号保留），本臂槽号整体 +1，初始池随之平移一位。
    # 旧 reference 没有布局标签，按原有 KV 文件格式读取。
    layout = d.get('state_layout', 'KV')
    if layout not in ('VK', 'KV'):
        raise ValueError(f'unknown state layout {layout!r}')
    if layout == 'KV':
        for key in ('pool', 'states_ref'):
            t[key] = t[key].transpose(-1, -2).contiguous()
    ssm_initial = t['pool'].roll(1, 0)
    ssm = ssm_initial.clone()
    conv_buf = torch.zeros(24, 3 + 4, 8192, device='cuda', dtype=torch.bfloat16)
    conv_state = conv_buf.transpose(-1, -2)                      # vLLM 视图 [N,dim,state_len]
    groups = torch.arange(1, 21, device='cuda', dtype=torch.int32).view(4, 1, 5)
    conv_idx = groups[:, :, 0].contiguous()
    accepted = torch.ones(1, device='cuda', dtype=torch.int32)
    qsl = torch.tensor([0, 5], device='cuda', dtype=torch.int32)
    ba, log, bias, norm, w = t['ba'], t['log'], t['bias'], t['norm'], t['w']

    def step_fused(i, g=None):
        g = i % 4 if g is None else g
        mixed_qkv, z = inputs[i, :, :8192], inputs[i, :, 8192:].reshape(5, 32, 128)
        b, a = ba.chunk(2, dim=-1)
        core = torch.zeros(5, 32, 128, device='cuda', dtype=torch.bfloat16)
        mixed = causal_conv1d_update(mixed_qkv, conv_state, w, None, 'silu', conv_state_indices=conv_idx[g],
                                     num_accepted_tokens=accepted, query_start_loc=qsl, max_query_len=5,
                                     validate_data=False)
        ops.fused_gdn_decode_post_conv_mtp(
            mixed_qkv=mixed, a=a, b=b, A_log=log, dt_bias=bias, state_indices=groups[g], cu_seqlens=qsl,
            num_accepted_tokens=accepted, state=ssm, output_gate=z, norm_weight=norm, out=core,
            scale=128**-0.5, norm_eps=1e-6, output_gate_activation='silu')
        return core

    def step_split(i, g=None):
        g = i % 4 if g is None else g
        mixed_qkv, z = inputs[i, :, :8192], inputs[i, :, 8192:].reshape(5, 32, 128)
        b, a = ba.chunk(2, dim=-1)
        b, a = b.contiguous(), a.contiguous()
        core = torch.zeros(5, 32, 128, device='cuda', dtype=torch.bfloat16)
        mixed = causal_conv1d_update(mixed_qkv, conv_state, w, None, 'silu', conv_state_indices=conv_idx[g],
                                     num_accepted_tokens=accepted, query_start_loc=qsl, max_query_len=5,
                                     **({'validate_data': False} if modern else {}))
        if modern:
            q, k, v = QwenGatedDeltaNetAttention.rearrange_mixed_qkv(heads, mixed)
            o, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=log, a=a, b=b, dt_bias=bias, q=q, k=k, v=v, initial_state=ssm, inplace_final_state=True,
                cu_seqlens=qsl, ssm_state_indices=groups[g], num_accepted_tokens=accepted,
                use_qk_l2norm_in_kernel=True)
            core.copy_(o.squeeze(0))
            return rmsnorm_fn(core, norm, None, z=z, eps=1e-6, group_size=None,
                              norm_before_gate=True, activation='silu')
        q, k, v = torch.split(mixed, [2048, 2048, 4096], dim=-1)
        q, k, v = (x.reshape(1, 5, -1, 128).contiguous() for x in (q, k, v))
        gate, beta = fused_gdn_gating(log, a, b, bias)
        o, _ = fused_recurrent_gated_delta_rule(q, k, v, gate, beta, initial_state=ssm, inplace_final_state=True,
                                                cu_seqlens=qsl, ssm_state_indices=groups[g],
                                                num_accepted_tokens=accepted, use_qk_l2norm_in_kernel=True)
        core.copy_(o.view(5, 32, 128))
        y = rmsnorm_fn(core.reshape(-1, 128), norm, None, z=z.reshape(-1, 128), eps=1e-6, group_size=None,
                       norm_before_gate=True)
        return y.view(5, 32, 128)

    if fused_path:
        path = 'conv+fused_gdn_decode_post_conv_mtp'
    elif modern:
        path = 'conv+rearrange_mixed_qkv+fused_sigmoid_gating_delta_rule_update+copy+rmsnorm_fn'
    else:
        path = 'conv+gating+fla_recurrent+rmsnorm'
    step = step_fused if fused_path else step_split

    def reset():
        inputs.copy_(source)
        ssm.copy_(ssm_initial)
        conv_buf.zero_()

    reset()
    actual = step(0, g=0).clone()
    states = ssm[1:6].float()
    rel = lambda a, r: ((a.float() - r.float()).norm() / r.float().norm()).item()
    errors = {'out': rel(actual, t['out_ref']), 'states': rel(states, t['states_ref'])}
    if not max(errors.values()) <= 0.02:
        raise RuntimeError(('vllm', errors))
    reset()
    for i in range(steps):   # Triton JIT / autotune 须在 capture 之前完成
        step(i)
    torch.cuda.synchronize()
    reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(steps):
            step(i)
    samples = []
    for _ in range(args.rounds):
        reset()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); graph.replay(); b.record(); b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / steps)
    print({'vllm_median_us': median(samples), 'relative_l2': errors}, flush=True)
    from benchmark.protocol import fingerprint_dataset, write_result_document

    write_result_document(args.out, {'samples_us': {'vllm': samples}, 'median_us': {'vllm': median(samples)},
                                     'relative_l2': {'vllm': errors}, 'vllm_version': vllm.__version__,
                                     'vllm_wheel': version('vllm'), 'vllm_path': path, 'reference_layout': layout},
                          config=vars(args),
                          dataset_fingerprint=fingerprint_dataset([{
                              'seed': d['seed'], 'dtype': 'bf16', 'batch': 1, 'positions': 5,
                              'projected_shape': list(source.shape), 'state_shape': list(t['pool'].shape),
                          }]), warmup=1, repeats=args.rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('reference', 'vllm'))
    p.add_argument('--data', required=True)
    p.add_argument('--out')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--steps', type=int, default=STEPS_DEFAULT)
    p.add_argument('--rounds', type=int, default=ROUNDS_DEFAULT)
    args = p.parse_args()
    if args.mode == 'reference':
        reference(args)
    else:
        if not args.out:
            p.error('--out is required for vllm mode')
        run_vllm(args)


if __name__ == '__main__':
    main()
