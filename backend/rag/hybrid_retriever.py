from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

from backend.models.domain import RetrievedChunk
from backend.rag.rag_pipeline import retrieve as semantic_retrieve
from backend.utils.bm25 import BM25Index
from backend.utils.text import clamp, jaccard_overlap, tokenize


LOGGER = logging.getLogger("rag.hybrid")


class HybridRetriever:
    """Hybrid retriever using FAISS semantic + BM25 keyword search with score reranking."""

    def __init__(
        self,
        project_root: Path,
        top_k: int = 6,
        candidate_pool_k: int = 14,
        min_final_score: float = 0.12,
    ) -> None:
        self.project_root = project_root
        self.top_k = max(1, top_k)
        self.candidate_pool_k = max(self.top_k, candidate_pool_k)
        self.min_final_score = min_final_score

        processed_dir = project_root / "data" / "processed"
        self.mapping_file = processed_dir / "os_chunk_mapping.json"
        self.mapping: List[Dict[str, object]] = self._load_mapping()

        docs = [tokenize(str(item.get("content", ""))) for item in self.mapping]
        self.keyword_index = BM25Index(docs)

    def _load_mapping(self) -> List[Dict[str, object]]:
        if not self.mapping_file.exists():
            LOGGER.warning("Mapping file missing for hybrid retrieval: %s", self.mapping_file)
            return []
        raw = self.mapping_file.read_text(encoding="utf-8")
        data = json.loads(raw or "[]")
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]

    def retrieve(self, question: str, top_k: int | None = None) -> List[RetrievedChunk]:
        if not question.strip() or not self.mapping:
            return []

        effective_top_k = max(1, top_k or self.top_k)
        query_tokens = tokenize(question)

        semantic_hits = semantic_retrieve(
            query=question,
            top_k=self.candidate_pool_k,
            project_root=self.project_root,
        )
        keyword_hits = self.keyword_index.search(query_tokens, top_k=self.candidate_pool_k)

        sem_scores: Dict[int, float] = {}
        for hit in semantic_hits:
            idx = int(hit.get("id", -1))
            if idx < 0:
                continue
            raw_score = float(hit.get("score", 0.0))
            sem_scores[idx] = clamp((raw_score + 1.0) / 2.0, 0.0, 1.0)

        kw_scores_raw = {idx: score for idx, score in keyword_hits}
        max_kw = max(kw_scores_raw.values()) if kw_scores_raw else 1.0
        kw_scores = {idx: score / max_kw for idx, score in kw_scores_raw.items()}

        candidate_ids = set(sem_scores.keys()) | set(kw_scores.keys())
        reranked: List[RetrievedChunk] = []

        for idx in candidate_ids:
            if idx < 0 or idx >= len(self.mapping):
                continue
            record = self.mapping[idx]
            content = str(record.get("content", "")).strip()
            if len(content) < 50:
                continue

            doc_tokens = tokenize(content)
            overlap = jaccard_overlap(query_tokens, doc_tokens)
            semantic_score = sem_scores.get(idx, 0.0)
            keyword_score = kw_scores.get(idx, 0.0)
            final = 0.55 * semantic_score + 0.35 * keyword_score + 0.10 * overlap

            if final < self.min_final_score:
                continue

            reranked.append(
                RetrievedChunk(
                    id=idx,
                    topic=str(record.get("topic", "Unknown")),
                    content=content,
                    semantic_score=semantic_score,
                    keyword_score=keyword_score,
                    overlap_score=overlap,
                    final_score=final,
                )
            )

        reranked.sort(key=lambda item: item.final_score, reverse=True)

        # Context filtering and de-duplication.
        unique_chunks: List[RetrievedChunk] = []
        seen_fingerprints: set[str] = set()
        for chunk in reranked:
            fingerprint = chunk.content[:160]
            if fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(fingerprint)
            unique_chunks.append(chunk)
            if len(unique_chunks) >= effective_top_k:
                break

        return unique_chunks
