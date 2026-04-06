"""
Clean and structure Operating Systems text corpus.

Input:
- data/processed/raw_text/*.txt

Output:
- data/processed/os_clean.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Set


LOGGER = logging.getLogger("os_cleaner")


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    input_dir: Path
    output_file: Path
    header_repeat_threshold: int = 3
    context_window: int = 1

    @classmethod
    def from_root(cls, project_root: Path) -> "PipelineConfig":
        return cls(
            project_root=project_root,
            input_dir=project_root / "data" / "processed" / "raw_text",
            output_file=project_root / "data" / "processed" / "os_clean.json",
        )


@dataclass
class PipelineStats:
    discovered_files: int = 0
    processed_files: int = 0
    empty_after_cleaning: int = 0
    structured_topics: int = 0


class TextSanitizer:
    _space_re = re.compile(r"\s+")
    _only_symbols_re = re.compile(r"^[\W_]+$")
    _page_patterns = [
        re.compile(r"^\d+$", re.IGNORECASE),
        re.compile(r"^page\s+\d+(\s+of\s+\d+)?$", re.IGNORECASE),
        re.compile(r"^\d+\s*/\s*\d+$", re.IGNORECASE),
        re.compile(r"^\[\s*\d+\s*\]$", re.IGNORECASE),
        re.compile(r"^[ivxlcdm]{1,8}$", re.IGNORECASE),
    ]

    @classmethod
    def clean_lines(
        cls, text: str, header_repeat_threshold: int
    ) -> List[str]:
        normalized = unicodedata.normalize("NFKC", text).replace("\x00", " ")
        lines = [cls._normalize_line(raw) for raw in normalized.splitlines()]
        lines = [line for line in lines if line and not cls._is_page_number(line)]

        repeated_headers = cls._find_repeated_headers(
            lines, threshold=header_repeat_threshold
        )
        if repeated_headers:
            lines = [
                line
                for line in lines
                if cls._canonical(line) not in repeated_headers
            ]

        return cls._remove_repeated_lines(lines)

    @classmethod
    def _normalize_line(cls, line: str) -> str:
        return cls._space_re.sub(" ", line).strip()

    @classmethod
    def _canonical(cls, line: str) -> str:
        return cls._space_re.sub(" ", line).strip().lower()

    @classmethod
    def _is_page_number(cls, line: str) -> bool:
        normalized = cls._canonical(line)
        if not normalized:
            return True
        if any(p.match(normalized) for p in cls._page_patterns):
            return True
        if normalized.startswith("page ") and any(ch.isdigit() for ch in normalized):
            return True
        return False

    @classmethod
    def _looks_like_header_or_footer(cls, line: str) -> bool:
        if len(line) > 100:
            return False
        if len(line.split()) > 12:
            return False
        if cls._only_symbols_re.match(line):
            return False
        # Short, often repeated title/footer-like lines are treated as candidates.
        return True

    @classmethod
    def _find_repeated_headers(cls, lines: Sequence[str], threshold: int) -> Set[str]:
        candidates = [
            cls._canonical(line) for line in lines if cls._looks_like_header_or_footer(line)
        ]
        counts = Counter(candidates)
        return {line for line, count in counts.items() if count >= threshold}

    @classmethod
    def _remove_repeated_lines(cls, lines: Sequence[str]) -> List[str]:
        seen: Set[str] = set()
        cleaned: List[str] = []
        for line in lines:
            key = cls._canonical(line)
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(line)
        return cleaned


class TopicClassifier:
    TOPIC_PATTERNS: Dict[str, List[str]] = {
        "Process Management": [
            r"\bprocess(?:es)?\b",
            r"\bthread(?:s)?\b",
            r"\bpcb\b",
            r"\bcontext switch(?:ing)?\b",
        ],
        "CPU Scheduling": [
            r"\bschedul(?:e|ing|er)\b",
            r"\bfcfs\b",
            r"\bsjf\b",
            r"\bround robin\b",
            r"\bpriority scheduling\b",
            r"\bmultilevel queue\b",
        ],
        "Deadlock": [
            r"\bdeadlock(?:s)?\b",
            r"\bmutual exclusion\b",
            r"\bresource allocation graph\b",
            r"\bbanker'?s algorithm\b",
        ],
        "Memory Management": [
            r"\bmemory\b",
            r"\bpaging\b",
            r"\bsegmentation\b",
            r"\bvirtual memory\b",
            r"\bpage fault\b",
            r"\btlb\b",
        ],
        "File System": [
            r"\bfile system\b",
            r"\bfilesystem\b",
            r"\binode(?:s)?\b",
            r"\bdirectory\b",
            r"\bdirectories\b",
            r"\bfree space management\b",
        ],
    }

    def __init__(self, context_window: int = 1) -> None:
        self.context_window = context_window
        self._compiled = {
            topic: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            for topic, patterns in self.TOPIC_PATTERNS.items()
        }
        self._topic_lines: Dict[str, List[str]] = {topic: [] for topic in self._compiled}
        self._topic_seen: Dict[str, Set[str]] = {topic: set() for topic in self._compiled}

    def ingest(self, lines: Sequence[str]) -> None:
        for idx, line in enumerate(lines):
            matched_topics = self._match_topics(line)
            if not matched_topics:
                continue
            start = max(0, idx - self.context_window)
            end = min(len(lines), idx + self.context_window + 1)
            context = lines[start:end]
            for topic in matched_topics:
                self._append_unique(topic, context)

    def records(self) -> List[Dict[str, str]]:
        output: List[Dict[str, str]] = []
        for topic, lines in self._topic_lines.items():
            if not lines:
                continue
            output.append({"topic": topic, "content": "\n".join(lines)})
        return output

    def _match_topics(self, line: str) -> List[str]:
        matched: List[str] = []
        for topic, patterns in self._compiled.items():
            if any(pattern.search(line) for pattern in patterns):
                matched.append(topic)
        return matched

    def _append_unique(self, topic: str, lines: Sequence[str]) -> None:
        for line in lines:
            key = TextSanitizer._canonical(line)
            if not key or key in self._topic_seen[topic]:
                continue
            self._topic_seen[topic].add(key)
            self._topic_lines[topic].append(line)


class OSCleaningPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.stats = PipelineStats()
        self.classifier = TopicClassifier(context_window=config.context_window)

    def run(self) -> PipelineStats:
        files = self._discover_input_files()
        self.stats.discovered_files = len(files)

        for path in files:
            text = path.read_text(encoding="utf-8", errors="ignore")
            lines = TextSanitizer.clean_lines(
                text=text,
                header_repeat_threshold=self.config.header_repeat_threshold,
            )
            if not lines:
                self.stats.empty_after_cleaning += 1
                LOGGER.warning("No usable content after cleaning: %s", path.name)
                continue
            self.classifier.ingest(lines)
            self.stats.processed_files += 1

        records = self.classifier.records()
        self.stats.structured_topics = len(records)
        self._write_output(records)
        return self.stats

    def _discover_input_files(self) -> List[Path]:
        if not self.config.input_dir.exists():
            LOGGER.warning("Input directory does not exist: %s", self.config.input_dir)
            return []
        return sorted(
            [p for p in self.config.input_dir.glob("*.txt") if p.is_file()],
            key=lambda p: p.name.lower(),
        )

    def _write_output(self, records: List[Dict[str, str]]) -> None:
        self.config.output_file.parent.mkdir(parents=True, exist_ok=True)
        self.config.output_file.write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        LOGGER.info("Wrote %d topic records to %s", len(records), self.config.output_file)


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Clean raw OS text and structure it by topic."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help=f"Project root path (default: {default_root})",
    )
    parser.add_argument(
        "--header-repeat-threshold",
        type=int,
        default=3,
        help="Minimum repeated occurrences to classify a line as header/footer.",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=1,
        help="Number of surrounding lines to keep around keyword matches.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logs.",
    )
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    config = PipelineConfig.from_root(args.project_root.resolve())
    config = PipelineConfig(
        project_root=config.project_root,
        input_dir=config.input_dir,
        output_file=config.output_file,
        header_repeat_threshold=max(2, args.header_repeat_threshold),
        context_window=max(0, args.context_window),
    )
    pipeline = OSCleaningPipeline(config)
    stats = pipeline.run()
    LOGGER.info(
        "Done. DiscoveredFiles=%d, ProcessedFiles=%d, EmptyAfterCleaning=%d, Topics=%d",
        stats.discovered_files,
        stats.processed_files,
        stats.empty_after_cleaning,
        stats.structured_topics,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
