"""
Chunk cleaned OS dataset into RAG-friendly segments.

Input:
- data/processed/os_clean.json

Output:
- data/processed/os_chunks.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


LOGGER = logging.getLogger("os_chunker")


@dataclass(frozen=True)
class ChunkConfig:
    project_root: Path
    input_file: Path
    output_file: Path
    min_words: int = 300
    max_words: int = 500
    target_words: int = 450
    overlap_words: int = 50

    @classmethod
    def from_root(cls, project_root: Path) -> "ChunkConfig":
        return cls(
            project_root=project_root,
            input_file=project_root / "data" / "processed" / "os_clean.json",
            output_file=project_root / "data" / "processed" / "os_chunks.json",
        )


@dataclass
class ChunkStats:
    input_records: int = 0
    output_chunks: int = 0
    skipped_records: int = 0


class WordTokenizer:
    _space_re = re.compile(r"\s+")

    @classmethod
    def split_words(cls, text: str) -> List[str]:
        normalized = cls._space_re.sub(" ", text).strip()
        if not normalized:
            return []
        return normalized.split(" ")

    @classmethod
    def join_words(cls, words: Sequence[str]) -> str:
        return " ".join(words).strip()


class ChunkBuilder:
    def __init__(self, min_words: int, max_words: int, target_words: int, overlap_words: int) -> None:
        if min_words <= 0 or max_words <= 0 or target_words <= 0:
            raise ValueError("Chunk sizes must be positive integers.")
        if min_words > max_words:
            raise ValueError("min_words cannot be greater than max_words.")
        if not (min_words <= target_words <= max_words):
            raise ValueError("target_words must be between min_words and max_words.")
        if overlap_words < 0:
            raise ValueError("overlap_words cannot be negative.")
        if overlap_words >= min_words:
            raise ValueError("overlap_words must be less than min_words.")

        self.min_words = min_words
        self.max_words = max_words
        self.target_words = target_words
        self.overlap_words = overlap_words

    def build_chunks(self, words: Sequence[str]) -> List[List[str]]:
        total = len(words)
        if total == 0:
            return []
        if total <= self.max_words:
            return [list(words)]

        chunks: List[List[str]] = []
        start = 0

        while start < total:
            proposed_end = min(start + self.target_words, total)
            remaining = total - proposed_end

            if 0 < remaining < self.min_words:
                if total - start <= self.max_words:
                    proposed_end = total
                else:
                    proposed_end = max(proposed_end, total - self.min_words)
                    proposed_end = min(proposed_end, start + self.max_words)

            end = min(proposed_end, total)
            if end <= start:
                break

            chunk = list(words[start:end])
            chunks.append(chunk)

            if end == total:
                break

            start = max(0, end - self.overlap_words)

        chunks = self._repair_small_tail(chunks)
        return chunks

    def _repair_small_tail(self, chunks: List[List[str]]) -> List[List[str]]:
        if len(chunks) < 2:
            return chunks

        last = chunks[-1]
        if len(last) >= self.min_words:
            return chunks

        prev = chunks[-2]
        combined = prev + last

        if len(combined) <= self.max_words:
            chunks[-2] = combined
            chunks.pop()
            return chunks

        # Redistribute between the last two chunks while keeping constraints.
        new_prev_size = len(combined) - self.min_words
        if self.min_words <= new_prev_size <= self.max_words:
            chunks[-2] = combined[:new_prev_size]
            chunks[-1] = combined[new_prev_size:]
        return chunks


class OSChunkingPipeline:
    def __init__(self, config: ChunkConfig) -> None:
        self.config = config
        self.builder = ChunkBuilder(
            min_words=config.min_words,
            max_words=config.max_words,
            target_words=config.target_words,
            overlap_words=config.overlap_words,
        )
        self.stats = ChunkStats()

    def run(self) -> ChunkStats:
        records = self._read_input()
        self.stats.input_records = len(records)
        chunks = self._chunk_records(records)
        self.stats.output_chunks = len(chunks)
        self._write_output(chunks)
        return self.stats

    def _read_input(self) -> List[Dict[str, str]]:
        if not self.config.input_file.exists():
            LOGGER.warning("Input file does not exist: %s", self.config.input_file)
            return []

        raw = self.config.input_file.read_text(encoding="utf-8")
        data = json.loads(raw or "[]")
        if not isinstance(data, list):
            raise ValueError("os_clean.json must contain a JSON array.")
        return [item for item in data if isinstance(item, dict)]

    def _chunk_records(self, records: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
        output: List[Dict[str, str]] = []

        for idx, record in enumerate(records):
            topic = str(record.get("topic", "")).strip() or "Unknown"
            content = str(record.get("content", "")).strip()
            if not content:
                self.stats.skipped_records += 1
                LOGGER.warning("Skipping empty content at record index %d", idx)
                continue

            words = WordTokenizer.split_words(content)
            if not words:
                self.stats.skipped_records += 1
                LOGGER.warning("Skipping non-tokenizable content at record index %d", idx)
                continue

            word_chunks = self.builder.build_chunks(words)
            for chunk_words in word_chunks:
                chunk_text = WordTokenizer.join_words(chunk_words)
                if not chunk_text:
                    continue
                output.append({"topic": topic, "content": chunk_text})
        return output

    def _write_output(self, chunks: List[Dict[str, str]]) -> None:
        self.config.output_file.parent.mkdir(parents=True, exist_ok=True)
        self.config.output_file.write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        LOGGER.info("Wrote %d chunks to %s", len(chunks), self.config.output_file)


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Chunk os_clean.json into overlapping 300-500 word segments."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help=f"Project root path (default: {default_root})",
    )
    parser.add_argument("--min-words", type=int, default=300)
    parser.add_argument("--max-words", type=int, default=500)
    parser.add_argument("--target-words", type=int, default=450)
    parser.add_argument("--overlap-words", type=int, default=50)
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    config = ChunkConfig.from_root(args.project_root.resolve())
    config = ChunkConfig(
        project_root=config.project_root,
        input_file=config.input_file,
        output_file=config.output_file,
        min_words=args.min_words,
        max_words=args.max_words,
        target_words=args.target_words,
        overlap_words=args.overlap_words,
    )

    pipeline = OSChunkingPipeline(config)
    stats = pipeline.run()
    LOGGER.info(
        "Done. InputRecords=%d, OutputChunks=%d, SkippedRecords=%d",
        stats.input_records,
        stats.output_chunks,
        stats.skipped_records,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
