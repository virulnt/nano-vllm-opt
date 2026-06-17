from collections import OrderedDict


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


class SharedNgramCorpus:
    """跨序列共享的 n-gram → 延续 表。"""

    def __init__(self, k: int, ngram_max: int, ngram_min: int, max_entries: int = 65536,
                 window: int | None = None):
        self.k = k
        self.ngram_max = ngram_max
        self.ngram_min = ngram_min
        self.max_entries = max_entries
        # record 每步调用一次，只重扫尾部窗口，开销与序列总长无关。
        # 默认窗口留够 2 倍 (ngram_max + k) 余量，足以覆盖一步内新增的 token。
        self.window = window if window is not None else 4 * (ngram_max + k)
        self._table: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._table)

    def record(self, token_ids: list[int]) -> None:
        n = len(token_ids)
        lo = max(0, n - self.window)
        for size in range(self.ngram_min, self.ngram_max + 1):
            for end in range(max(size, lo), n):
                continuation = token_ids[end:end + self.k]
                if not continuation:
                    continue
                context = tuple(token_ids[end - size:end])
                self._put(context, tuple(continuation))

    def _put(self, context: tuple[int, ...], continuation: tuple[int, ...]) -> None:
        if context in self._table:
            del self._table[context]           # 重新插入以更新"最近写入"顺序
        elif len(self._table) >= self.max_entries:
            self._table.popitem(last=False)     # 淘汰最久未写入的一条
        self._table[context] = continuation

    def lookup(self, token_ids: list[int]) -> list[int]:
        n = len(token_ids)
        for size in range(min(self.ngram_max, n), self.ngram_min - 1, -1):
            context = tuple(token_ids[n - size:])
            hit = self._table.get(context)
            if hit:
                return list(hit)
        return []
