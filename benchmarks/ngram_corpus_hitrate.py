"""共享 n-gram 语料对 draft 命中率的提升——合成 workload 基准

不依赖 GPU / 真实模型：纯 CPU 模拟多条并发 decode 序列，只测 proposer 层的
命中率（是否提出了非空 draft）。draft 最终是否被接受走的是独立的拒绝采样，
不影响这里要回答的问题——"语料来源从单序列自身历史扩大到跨序列共享之后，
命中率提升了多少"。

workload 构造：
  - 每条序列由"唯一内容"（各序列独立随机、彼此几乎不重复）和"共享 idiom
    片段"（从一个小词表池里挑，模拟不同请求间共同出现的样板代码/套话）交替
    拼成。
  - 部分序列会在自己内部把某个 idiom 用两次，模拟同一序列内的自然重复
    （比如循环体、重复表达式），让"仅自身历史"方案也有命中机会，不至于
    对照组直接是 0、制造虚假对比。
  - 多条序列按 round-robin 交替推进（模拟并发 decode），共享语料随各序列的
    真实生成增量更新，复现引擎里的时序：一段 idiom 要"被别的序列生成过"之
    后，后来的序列才可能借到。
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.ngram_corpus import SharedNgramCorpus
from myvllm.engine.ngram_proposer import NgramProposer

NGRAM_MIN, NGRAM_MAX, K = 2, 3, 3
CORPUS_MAX_ENTRIES = 8192

VOCAB_UNIQUE = 10_000         # "唯一内容" token id 空间
IDIOM_POOL_SIZE = 8
IDIOM_LEN_RANGE = (4, 7)
NUM_SEQUENCES = 60
SEQ_LEN_RANGE = (60, 120)
SELF_REPEAT_FRACTION = 0.3    # 这部分序列会在自己内部把 idiom 重复插入一次
UNIQUE_CHUNK_RANGE = (4, 9)   # 每段唯一内容的长度范围
SEED = 0


def build_idiom_pool(rng: random.Random) -> list[list[int]]:
    pool = []
    next_id = VOCAB_UNIQUE
    for _ in range(IDIOM_POOL_SIZE):
        length = rng.randint(*IDIOM_LEN_RANGE)
        pool.append(list(range(next_id, next_id + length)))
        next_id += length
    return pool


def build_sequence(rng: random.Random, idiom_pool: list[list[int]], seq_len: int,
                    self_repeat: bool) -> list[int]:
    """拼一条模拟 decode 流：唯一内容段落间穿插 1 个共享 idiom；
    self_repeat=True 时额外把同一个 idiom 在本序列里再插入一次。"""
    idiom = rng.choice(idiom_pool)
    stream: list[int] = []
    inserted_once = False
    inserted_twice = False
    while len(stream) < seq_len:
        stream.extend(rng.choices(range(VOCAB_UNIQUE), k=rng.randint(*UNIQUE_CHUNK_RANGE)))
        if not inserted_once:
            stream.extend(idiom)
            inserted_once = True
        elif self_repeat and not inserted_twice:
            stream.extend(idiom)
            inserted_twice = True
    return stream[:seq_len]


def simulate(sequences: list[list[int]]) -> dict:
    proposer = NgramProposer(K, NGRAM_MAX, NGRAM_MIN)
    corpus = SharedNgramCorpus(K, NGRAM_MAX, NGRAM_MIN, max_entries=CORPUS_MAX_ENTRIES)

    total_steps = 0
    hits_self_only = 0
    hits_with_corpus = 0
    corpus_only_hits = 0
    corpus_hit_correct = 0

    cursors = [NGRAM_MIN + 1 for _ in sequences]  # 留够最短匹配窗口再开始提案
    active = list(range(len(sequences)))
    while active:
        still_active = []
        for s in active:
            i = cursors[s]
            seq = sequences[s]
            context = seq[:i]
            self_draft = proposer.propose(context)
            corpus_draft = corpus.lookup(context) if not self_draft else []

            total_steps += 1
            if self_draft:
                hits_self_only += 1
                hits_with_corpus += 1
            elif corpus_draft:
                hits_with_corpus += 1
                corpus_only_hits += 1
                if corpus_draft[0] == seq[i]:
                    corpus_hit_correct += 1

            cursors[s] = i + 1
            corpus.record(seq[:i + 1])   # 揭示真实 token 后提交进共享语料
            if i + 1 < len(seq):
                still_active.append(s)
        active = still_active

    return dict(
        total_steps=total_steps,
        hit_rate_self_only=hits_self_only / total_steps,
        hit_rate_with_corpus=hits_with_corpus / total_steps,
        corpus_only_hits=corpus_only_hits,
        corpus_draft_precision=(corpus_hit_correct / corpus_only_hits) if corpus_only_hits else float("nan"),
        corpus_entries=len(corpus),
    )


def main():
    rng = random.Random(SEED)
    idiom_pool = build_idiom_pool(rng)
    sequences = [
        build_sequence(rng, idiom_pool, rng.randint(*SEQ_LEN_RANGE),
                       self_repeat=(rng.random() < SELF_REPEAT_FRACTION))
        for _ in range(NUM_SEQUENCES)
    ]

    r = simulate(sequences)

    print(f"合成 workload：{NUM_SEQUENCES} 条并发序列，共 {r['total_steps']} 个 decode 步，"
          f"共享 idiom 池 {IDIOM_POOL_SIZE} 个 "
          f"(ngram_min={NGRAM_MIN}, ngram_max={NGRAM_MAX}, k={K})\n")
    print(f"{'方案':<24}{'命中率':>10}")
    print("-" * 34)
    print(f"{'仅自身历史（现状）':<24}{r['hit_rate_self_only']*100:>9.1f}%")
    print(f"{'自身历史 + 共享语料':<24}{r['hit_rate_with_corpus']*100:>9.1f}%")
    print("-" * 34)

    uplift = r["hit_rate_with_corpus"] - r["hit_rate_self_only"]
    corpus_share = r["corpus_only_hits"] / (r["hit_rate_with_corpus"] * r["total_steps"])
    print(f"\n命中率绝对提升 {uplift*100:.1f} 个百分点；"
          f"共享语料贡献了全部命中步里的 {corpus_share*100:.1f}%")
    print(f"共享语料命中的 draft，首 token 预测正确率：{r['corpus_draft_precision']*100:.1f}%"
          f"（衡量命中是否真的有预测力，不是凑巧非空）")
    print(f"语料表最终大小：{r['corpus_entries']} 条（上限 {CORPUS_MAX_ENTRIES}）")


if __name__ == "__main__":
    main()
