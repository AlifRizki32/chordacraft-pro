"""Order-n Markov Baseline on identical token shards for objective Quality Gate comparison (Bab 7.1)."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


class MarkovBaseline:
    """N-gram Markov language model with backoff & Laplace smoothing."""

    def __init__(self, vocab_size: int, order: int = 4, alpha: float = 0.05) -> None:
        self.vocab_size = int(vocab_size)
        self.order = max(2, int(order))
        self.alpha = float(alpha)
        self.counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self.totals: dict[tuple[int, ...], int] = defaultdict(int)
        self.unigram: Counter[int] = Counter()
        self.unigram_total: int = 0

    def fit(self, tokens: np.ndarray | list[int], max_tokens: int | None = 2_000_000) -> "MarkovBaseline":
        arr = np.asarray(tokens, dtype=np.int64)
        if max_tokens is not None and len(arr) > max_tokens:
            arr = arr[:max_tokens]
        n = len(arr)
        ctx_len = self.order - 1
        for i in range(n):
            tok = int(arr[i])
            self.unigram[tok] += 1
            self.unigram_total += 1
            if i >= ctx_len:
                ctx = tuple(int(x) for x in arr[i - ctx_len : i])
                self.counts[ctx][tok] += 1
                self.totals[ctx] += 1
            if i >= 1:
                ctx1 = (int(arr[i - 1]),)
                self.counts[ctx1][tok] += 1
                self.totals[ctx1] += 1
        return self

    def next_prob(self, context: tuple[int, ...], target: int) -> float:
        for k in (len(context), 1):
            if k <= 0:
                continue
            sub = context[-k:]
            tot = self.totals.get(sub, 0)
            if tot > 0:
                cnt = self.counts[sub].get(target, 0)
                return (cnt + self.alpha) / (tot + self.alpha * self.vocab_size)
        return (self.unigram.get(target, 0) + self.alpha) / (
            self.unigram_total + self.alpha * self.vocab_size
        )

    def eval_nll_ppl(self, tokens: np.ndarray | list[int], max_tokens: int | None = 200_000) -> tuple[float, float]:
        arr = np.asarray(tokens, dtype=np.int64)
        if max_tokens is not None and len(arr) > max_tokens:
            arr = arr[:max_tokens]
        ctx_len = self.order - 1
        nll = 0.0
        count = 0
        for i in range(ctx_len, len(arr)):
            tok = int(arr[i])
            if tok == 0:  # ignore PAD
                continue
            ctx = tuple(int(x) for x in arr[i - ctx_len : i])
            p = max(1e-12, self.next_prob(ctx, tok))
            nll -= math.log(p)
            count += 1
        mean_nll = nll / max(1, count)
        return mean_nll, math.exp(min(20.0, mean_nll))

    def sample(self, prefix: list[int], max_new_tokens: int = 256, eos_id: int = 2, seed: int = 42) -> list[int]:
        rng = random.Random(seed)
        seq = list(prefix)
        ctx_len = self.order - 1
        for _ in range(max_new_tokens):
            ctx = tuple(seq[-ctx_len:]) if len(seq) >= ctx_len else tuple(seq)
            dist_counter = self.counts.get(ctx)
            if not dist_counter and seq:
                dist_counter = self.counts.get((seq[-1],))
            if not dist_counter:
                dist_counter = self.unigram
            items = list(dist_counter.items())
            total = sum(w for _, w in items)
            r = rng.uniform(0, total)
            acc = 0.0
            chosen = items[-1][0]
            for tok, w in items:
                acc += w
                if acc >= r:
                    chosen = tok
                    break
            seq.append(int(chosen))
            if chosen == eos_id:
                break
        return seq


def fit_and_eval_shard(
    train_bin: Path,
    val_bin: Path,
    vocab_size: int,
    order: int = 4,
    max_train_tokens: int = 2_000_000,
    max_val_tokens: int = 200_000,
) -> tuple[MarkovBaseline, dict[str, float]]:
    train_arr = np.memmap(train_bin, dtype="<u2", mode="r")
    val_arr = np.memmap(val_bin, dtype="<u2", mode="r")
    mk = MarkovBaseline(vocab_size=vocab_size, order=order).fit(train_arr, max_tokens=max_train_tokens)
    nll, ppl = mk.eval_nll_ppl(val_arr, max_tokens=max_val_tokens)
    return mk, {"markov_val_nll": round(nll, 5), "markov_val_ppl": round(ppl, 4)}
