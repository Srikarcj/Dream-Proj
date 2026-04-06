"""
Extract raw text from books, PYQs, and notes for the AI Professor OS project.

Sources:
- data/raw/books (*.pdf)
- data/raw/pyqs (*.pdf)
- data/raw/notes (*.txt)

Outputs:
- data/processed/raw_text/*.txt
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    import fitz  # PyMuPDF
except ImportError as exc:  # pragma: no cover - import guard
    raise SystemExit(
        "PyMuPDF is required. Install with: pip install pymupdf"
    ) from exc


LOGGER = logging.getLogger("raw_text_extractor")


@dataclass(frozen=True)
class ExtractionConfig:
    project_root: Path
    books_dir: Path
    pyqs_dir: Path
    notes_dir: Path
    output_dir: Path

    @classmethod
    def from_root(cls, project_root: Path) -> "ExtractionConfig":
        return cls(
            project_root=project_root,
            books_dir=project_root / "data" / "raw" / "books",
            pyqs_dir=project_root / "data" / "raw" / "pyqs",
            notes_dir=project_root / "data" / "raw" / "notes",
            output_dir=project_root / "data" / "processed" / "raw_text",
        )


@dataclass
class ExtractionStats:
    discovered: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped_empty: int = 0


class TextCleaner:
    _junk_pattern = re.compile(r"^[\W_]+$|^\d{1,4}$")
    _space_pattern = re.compile(r"\s+")

    @classmethod
    def clean(cls, text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text).replace("\x00", " ")
        lines: List[str] = []
        for raw_line in normalized.splitlines():
            line = cls._space_pattern.sub(" ", raw_line).strip()
            if not line:
                continue
            if cls._is_junk(line):
                continue
            lines.append(line)
        return "\n".join(lines).strip()

    @classmethod
    def _is_junk(cls, line: str) -> bool:
        if cls._junk_pattern.match(line):
            return True
        if len(line) <= 2 and not any(ch.isalnum() for ch in line):
            return True
        return False


class PDFExtractor:
    @staticmethod
    def extract(path: Path) -> str:
        page_text: List[str] = []
        with fitz.open(path) as pdf_doc:
            for page in pdf_doc:
                page_text.append(page.get_text("text"))
        return "\n".join(page_text)


class NotesExtractor:
    @staticmethod
    def extract(path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="ignore")


class RawTextPipeline:
    def __init__(self, config: ExtractionConfig) -> None:
        self.config = config
        self.stats = ExtractionStats()
        self._name_registry: Dict[str, Path] = {}

    def run(self) -> ExtractionStats:
        self._ensure_directories()
        for source_path, source_type in self._discover_files():
            self.stats.discovered += 1
            self._process_single(source_path=source_path, source_type=source_type)
        return self.stats

    def _ensure_directories(self) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def _discover_files(self) -> Iterable[Tuple[Path, str]]:
        yield from ((p, "books") for p in self._glob_case_insensitive(self.config.books_dir, ".pdf"))
        yield from ((p, "pyqs") for p in self._glob_case_insensitive(self.config.pyqs_dir, ".pdf"))
        yield from ((p, "notes") for p in self._glob_case_insensitive(self.config.notes_dir, ".txt"))

    @staticmethod
    def _glob_case_insensitive(folder: Path, extension: str) -> List[Path]:
        if not folder.exists():
            LOGGER.warning("Missing source directory: %s", folder)
            return []
        extension = extension.lower()
        return sorted(
            [
                path
                for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() == extension
            ],
            key=lambda p: p.name.lower(),
        )

    def _process_single(self, source_path: Path, source_type: str) -> None:
        try:
            raw_text = self._extract_text(source_path, source_type)
            cleaned_text = TextCleaner.clean(raw_text)
            if not cleaned_text:
                self.stats.skipped_empty += 1
                LOGGER.warning("Skipped empty text after cleaning: %s", source_path)
                return

            out_path = self._build_output_path(source_path)
            out_path.write_text(cleaned_text + "\n", encoding="utf-8")
            self.stats.succeeded += 1
            LOGGER.info("Extracted: %s -> %s", source_path.name, out_path.name)
        except Exception as exc:  # pragma: no cover - defensive runtime handling
            self.stats.failed += 1
            LOGGER.exception("Failed to process %s: %s", source_path, exc)

    @staticmethod
    def _extract_text(source_path: Path, source_type: str) -> str:
        if source_type in {"books", "pyqs"}:
            return PDFExtractor.extract(source_path)
        if source_type == "notes":
            return NotesExtractor.extract(source_path)
        raise ValueError(f"Unsupported source type: {source_type}")

    def _build_output_path(self, source_path: Path) -> Path:
        target_name = f"{source_path.stem}.txt" if source_path.suffix.lower() == ".pdf" else source_path.name

        if target_name in self._name_registry and self._name_registry[target_name] != source_path:
            parent_name = source_path.parent.name
            target_name = f"{source_path.stem}_{parent_name}.txt"

        self._name_registry[target_name] = source_path
        return self.config.output_dir / target_name


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Extract raw text from OS books, PYQs, and notes."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help=f"Path to project root (default: {default_root})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    config = ExtractionConfig.from_root(args.project_root.resolve())
    pipeline = RawTextPipeline(config)
    stats = pipeline.run()

    LOGGER.info(
        "Done. Discovered=%d, Succeeded=%d, Failed=%d, SkippedEmpty=%d",
        stats.discovered,
        stats.succeeded,
        stats.failed,
        stats.skipped_empty,
    )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    sys.exit(main())
