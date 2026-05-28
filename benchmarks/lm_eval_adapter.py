"""nano-vllm 的 lm-eval 适配器：进程内驱动真实引擎做 loglikelihood 与生成。

无 logprobs 服务端，故 loglikelihood 走 forward_logits 全位置 logits；
generate_until 走批处理 generate，因 SamplingParams 无 stop 字段而在字符串层截断。
"""
import torch
from lm_eval.api.model import LM

from myvllm import SamplingParams


def encode_pair(tokenizer, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """联合分词（boundary-aware），语义对齐 lm-eval，避免 BPE 跨界 merge 算错边界。"""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    if context == "":
        return [], tokenizer.encode(continuation)
    whole = tokenizer.encode(context + continuation)
    ctx_ids = tokenizer.encode(context)
    return ctx_ids, whole[len(ctx_ids):]


def _truncate(text: str, until: list[str]) -> str:
    """在最早出现的任一 stop 串处截断；无命中则返回全文。"""
    cut = len(text)
    for stop in until:
        idx = text.find(stop)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut]


class NanoVLLMLM(LM):
    """进程内适配器：用真实引擎的 forward_logits/generate 驱动 lm-eval。"""

    def __init__(self, llm, tokenizer, max_length: int = 2048, prefix_token_id=None):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self._max_length = max_length
        self._prefix_token_id = (
            prefix_token_id
            if prefix_token_id is not None
            else getattr(tokenizer, "eos_token_id", 0)
        )

    @property
    def prefix_token_id(self) -> int:
        return self._prefix_token_id

    def _score(self, ctx_ids: list[int], cont_ids: list[int]) -> tuple[float, bool]:
        if not ctx_ids:
            ctx_ids = [self._prefix_token_id]
        # 保全 continuation，从 context 左侧截断
        room = self._max_length - len(cont_ids)
        if room < 1:
            raise ValueError(
                f"continuation 长度 {len(cont_ids)} 超过 max_length {self._max_length}"
            )
        ctx_ids = ctx_ids[-room:]
        input_ids = ctx_ids + cont_ids
        logits = self.llm.forward_logits(input_ids)          # [len, vocab]
        start = len(ctx_ids) - 1
        pred = logits[start:start + len(cont_ids)].float()   # 预测 continuation 段
        logprobs = torch.log_softmax(pred, dim=-1)
        tgt = torch.tensor(cont_ids, device=logprobs.device)
        ll = float(logprobs.gather(1, tgt[:, None]).squeeze(1).sum())
        is_greedy = bool((pred.argmax(-1) == tgt).all())
        return ll, is_greedy

    def loglikelihood(self, requests) -> list[tuple[float, bool]]:
        out = []
        for req in requests:
            context, continuation = req.args
            ctx_ids, cont_ids = encode_pair(self.tokenizer, context, continuation)
            out.append(self._score(ctx_ids, cont_ids))
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("本适配器不支持 rolling PPL 任务（另有 PPL 工具）")

    def generate_until(self, requests) -> list[str]:
        # 按 (max_gen_toks, tuple(until)) 分组批量生成，最后按原序恢复
        groups: dict[tuple, list[int]] = {}
        for i, req in enumerate(requests):
            _ctx, kw = req.args
            key = (int(kw.get("max_gen_toks", 256)), tuple(kw.get("until", [])))
            groups.setdefault(key, []).append(i)
        results: list[str | None] = [None] * len(requests)
        for (max_gen_toks, until), idxs in groups.items():
            prompts = [requests[i].args[0] for i in idxs]
            sp = SamplingParams(temperature=0.0, max_tokens=max_gen_toks)
            outs = self.llm.generate(prompts, sp, use_tqdm=False)
            for i, o in zip(idxs, outs):
                results[i] = _truncate(o["text"], list(until))
        return results
