from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple


class BM25Index:
    """Simple BM25 implementation for keyword retrieval."""

    def __init__(self, tokenized_docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs: List[List[str]] = [list(doc) for doc in tokenized_docs]
        self.k1 = k1
        self.b = b
        self.doc_freq: Dict[str, int] = defaultdict(int)
        self.term_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []

        for doc in self.docs:
            counts = Counter(doc)
            self.term_freqs.append(counts)
            self.doc_lens.append(len(doc))
            for term in counts.keys():
                self.doc_freq[term] += 1

        self.avg_doc_len = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        self.doc_count = len(self.docs)

    def score(self, query_tokens: Sequence[str], doc_idx: int) -> float:
        if doc_idx >= self.doc_count or self.doc_count == 0:
            return 0.0

        score = 0.0
        term_counts = self.term_freqs[doc_idx]
        doc_len = self.doc_lens[doc_idx] or 1

        for term in query_tokens:
            if term not in term_counts:
                continue
            df = self.doc_freq.get(term, 0)
            idf = math.log(1 + (self.doc_count - df + 0.5) / (df + 0.5))
            tf = term_counts[term]
            denom = tf + self.k1 * (1 - self.b + self.b * doc_len / (self.avg_doc_len or 1.0))
            score += idf * (tf * (self.k1 + 1)) / denom

        return score

    def search(self, query_tokens: Sequence[str], top_k: int = 10) -> List[Tuple[int, float]]:
        scored = [(idx, self.score(query_tokens, idx)) for idx in range(self.doc_count)]
        ranked = [item for item in scored if item[1] > 0]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[: max(1, top_k)]
