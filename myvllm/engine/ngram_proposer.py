class NgramProposer:
    """Prompt-lookup 提案器：在序列自身 token 历史里找最近一次与当前后缀匹配的
    位置，拷贝其后 k 个 token 作为 draft。纯 CPU、无状态（每次读传入的 token_ids）。"""

    def __init__(self, k: int, ngram_max: int, ngram_min: int):
        assert k >= 1 and ngram_max >= ngram_min >= 1
        self.k = k
        self.ngram_max = ngram_max
        self.ngram_min = ngram_min

    def propose(self, token_ids: list[int]) -> list[int]:
        n = len(token_ids)
        # 后缀最长可取 n-1（至少留 1 个更早位置供匹配）
        max_size = min(self.ngram_max, n - 1)
        for size in range(max_size, self.ngram_min - 1, -1):
            suffix = token_ids[n - size:]
            # 从最近往前找 suffix 的更早出现（排除后缀自身 start=n-size）
            for start in range(n - size - 1, -1, -1):
                if token_ids[start:start + size] == suffix:
                    draft = token_ids[start + size:start + size + self.k]
                    if draft:
                        return draft
        return []
