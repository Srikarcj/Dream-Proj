from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence

from backend.models.domain import PYQRecord, RetrievedChunk
from backend.models.schemas import PYQItem
from backend.rag.hybrid_retriever import HybridRetriever
from backend.services.llm_client import LLMClient, LLMResponseError
from backend.services.prompt_templates import build_pyq_solution_prompt
from backend.utils.bm25 import BM25Index
from backend.utils.text import jaccard_overlap, normalize_whitespace, tokenize


HEADER_RE = re.compile(
    r"^(?P<topic>.+?):\s*GATE\s+CSE\s+(?P<year>\d{4})(?:\s*Set\s*(?P<set>\d+))?\s*\|\s*Question:\s*(?P<qid>.+)$",
    re.IGNORECASE,
)


class PYQService:
    """Retrieves relevant PYQs by topic and question intent."""

    def __init__(
        self,
        project_root: Path,
        llm_client: LLMClient,
        retriever: HybridRetriever,
    ) -> None:
        self.project_root = project_root
        self.llm_client = llm_client
        self.retriever = retriever

        processed = project_root / "data" / "processed"
        self.dataset_path = processed / "pyq_dataset.json"
        self.source_txt = processed / "raw_text" / "volume2-411-496.txt"

        self.records = self._load_or_build_dataset()
        tokenized = [tokenize(record.question + " " + record.topic) for record in self.records]
        self.keyword_index = BM25Index(tokenized_docs=tokenized)
        self.solution_cache: Dict[int, str] = {}

    def retrieve(self, question: str, topic: str, top_k: int = 2) -> List[PYQItem]:
        """Retrieve top-k PYQs for a query and synthesize concise solutions."""
        if not self.records:
            return []

        query = normalize_whitespace(f"{question} {topic}")
        query_tokens = tokenize(query)

        keyword_hits = self.keyword_index.search(query_tokens, top_k=max(6, top_k * 3))
        max_kw = max((score for _, score in keyword_hits), default=1.0)

        scored: List[tuple[int, float]] = []
        for idx, kw_score in keyword_hits:
            record = self.records[idx]
            doc_tokens = tokenize(record.question + " " + record.topic)
            overlap = jaccard_overlap(query_tokens, doc_tokens)
            topic_bonus = 0.12 if record.topic.lower() in topic.lower() or topic.lower() in record.topic.lower() else 0.0
            final = 0.70 * (kw_score / max_kw) + 0.30 * overlap + topic_bonus
            scored.append((idx, final))

        scored.sort(key=lambda item: item[1], reverse=True)
        selected = scored[: max(1, top_k)]

        pyq_items: List[PYQItem] = []
        for idx, _score in selected:
            record = self.records[idx]
            solution = self._solve_pyq(record)
            pyq_items.append(
                PYQItem(
                    year=record.year,
                    question=record.question,
                    solution=solution,
                    topic=record.topic,
                )
            )

        return pyq_items

    def _solve_pyq(self, record: PYQRecord) -> str:
        if record.id in self.solution_cache:
            return self.solution_cache[record.id]

        related_context = self.retriever.retrieve(record.question, top_k=4)
        prompt = build_pyq_solution_prompt(
            pyq_question=record.question,
            pyq_topic=record.topic,
            context_chunks=related_context,
        )

        try:
            solution = self.llm_client.generate(prompt, temperature=0.1, max_tokens=220)
            clean_solution = normalize_whitespace(solution)
            if len(clean_solution) < 10:
                raise LLMResponseError("PYQ solution too short")
        except Exception:
            fallback = self._fallback_solution(related_context)
            clean_solution = fallback

        self.solution_cache[record.id] = clean_solution
        return clean_solution

    @staticmethod
    def _fallback_solution(context_chunks: Sequence[RetrievedChunk]) -> str:
        if not context_chunks:
            return "Available context is insufficient for a confident full solution. Review topic fundamentals first."

        first = normalize_whitespace(context_chunks[0].content)
        preview = first[:260].strip()
        return f"Use the core OS principle from retrieved context: {preview}. Apply this logic step-by-step to eliminate wrong options."

    def _load_or_build_dataset(self) -> List[PYQRecord]:
        if self.dataset_path.exists():
            try:
                return self._load_dataset(self.dataset_path)
            except Exception:
                pass

        records = self._parse_source_text()
        if records:
            self._save_dataset(records)
        return records

    def _load_dataset(self, path: Path) -> List[PYQRecord]:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw or "[]")
        records: List[PYQRecord] = []
        if not isinstance(data, list):
            return records

        for item in data:
            if not isinstance(item, dict):
                continue
            records.append(
                PYQRecord(
                    id=int(item.get("id", 0)),
                    year=str(item.get("year", "Unknown")),
                    topic=str(item.get("topic", "Operating Systems")),
                    question=str(item.get("question", "")).strip(),
                )
            )
        return [rec for rec in records if rec.question]

    def _save_dataset(self, records: Sequence[PYQRecord]) -> None:
        serializable = [asdict(record) for record in records]
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset_path.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _parse_source_text(self) -> List[PYQRecord]:
        if not self.source_txt.exists():
            return []

        lines = self.source_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
        records: List[PYQRecord] = []

        current_topic = ""
        current_year = ""
        question_lines: List[str] = []

        def flush() -> None:
            if not current_topic or not question_lines:
                return
            question = normalize_whitespace(" ".join(question_lines))
            if len(question) < 20:
                return
            records.append(
                PYQRecord(
                    id=len(records),
                    year=current_year or "Unknown",
                    topic=current_topic,
                    question=question,
                )
            )

        for raw_line in lines:
            line = normalize_whitespace(raw_line.replace("â˜Ÿ", "").replace("â€", "-").replace("â€™", "'"))
            if not line:
                continue

            header_match = HEADER_RE.match(line)
            if header_match:
                flush()
                current_topic = header_match.group("topic").strip()
                current_year = header_match.group("year").strip()
                question_lines = []
                continue

            if not current_topic:
                continue

            lowered = line.lower()
            if lowered.startswith("gatecse") or lowered.startswith("answer key"):
                flush()
                current_topic = ""
                current_year = ""
                question_lines = []
                continue

            if re.match(r"^\d+(?:\.\d+)+$", line):
                continue

            if len(line) < 3:
                continue

            question_lines.append(line)

        flush()

        deduped: List[PYQRecord] = []
        seen = set()
        for record in records:
            key = normalize_whitespace(record.question.lower())[:220]
            if key in seen:
                continue
            seen.add(key)
            deduped.append(
                PYQRecord(
                    id=len(deduped),
                    year=record.year,
                    topic=record.topic,
                    question=record.question,
                )
            )

        return deduped
