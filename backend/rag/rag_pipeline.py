"""
RAG indexing and retrieval pipeline for OS chunks.

Input:
- data/processed/os_chunks.json

Outputs:
- data/processed/os_chunks.index.faiss
- data/processed/os_chunk_mapping.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import faiss
except ImportError as exc:  # pragma: no cover - import guard
    raise SystemExit("faiss-cpu is required. Install with: pip install faiss-cpu") from exc

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:  # pragma: no cover - import guard
    raise SystemExit(
        "sentence-transformers is required. Install with: pip install sentence-transformers"
    ) from exc


LOGGER = logging.getLogger("os_rag")


@dataclass(frozen=True)
class RAGConfig:
    project_root: Path
    chunks_file: Path
    index_file: Path
    mapping_file: Path
    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 64

    @classmethod
    def from_root(
        cls,
        project_root: Path,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
    ) -> "RAGConfig":
        processed = project_root / "data" / "processed"
        return cls(
            project_root=project_root,
            chunks_file=processed / "os_chunks.json",
            index_file=processed / "os_chunks.index.faiss",
            mapping_file=processed / "os_chunk_mapping.json",
            model_name=model_name,
            batch_size=batch_size,
        )


@dataclass
class IndexStats:
    discovered_chunks: int = 0
    indexed_chunks: int = 0
    embedding_dim: int = 0
    skipped_chunks: int = 0


class ChunkRepository:
    def __init__(self, chunks_file: Path, mapping_file: Path) -> None:
        self.chunks_file = chunks_file
        self.mapping_file = mapping_file

    def load_chunks(self) -> List[Dict[str, str]]:
        if not self.chunks_file.exists():
            LOGGER.warning("Chunks file not found: %s", self.chunks_file)
            return []

        raw = self.chunks_file.read_text(encoding="utf-8")
        data = json.loads(raw or "[]")
        if not isinstance(data, list):
            raise ValueError("os_chunks.json must contain a JSON list.")

        chunks: List[Dict[str, str]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            topic = str(item.get("topic", "")).strip() or "Unknown"
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            chunks.append({"topic": topic, "content": content})
        return chunks

    def save_mapping(self, chunks: Sequence[Dict[str, str]]) -> None:
        mapping: List[Dict[str, object]] = []
        for idx, chunk in enumerate(chunks):
            mapping.append(
                {
                    "id": idx,
                    "topic": chunk["topic"],
                    "content": chunk["content"],
                }
            )
        self.mapping_file.parent.mkdir(parents=True, exist_ok=True)
        self.mapping_file.write_text(
            json.dumps(mapping, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def load_mapping(self) -> List[Dict[str, object]]:
        if not self.mapping_file.exists():
            LOGGER.warning("Chunk mapping not found: %s", self.mapping_file)
            return []

        raw = self.mapping_file.read_text(encoding="utf-8")
        data = json.loads(raw or "[]")
        if not isinstance(data, list):
            raise ValueError("os_chunk_mapping.json must contain a JSON list.")
        return [item for item in data if isinstance(item, dict)]


class EmbeddingService:
    def __init__(self, model_name: str, batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)

    @property
    def embedding_dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)


class FaissStore:
    @staticmethod
    def build_index(embeddings: np.ndarray, embedding_dim: int) -> faiss.IndexFlatIP:
        index = faiss.IndexFlatIP(embedding_dim)
        if embeddings.size > 0:
            index.add(embeddings)
        return index

    @staticmethod
    def save(index: faiss.Index, index_file: Path) -> None:
        index_file.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(index_file))

    @staticmethod
    def load(index_file: Path) -> faiss.Index:
        if not index_file.exists():
            raise FileNotFoundError(f"FAISS index not found at: {index_file}")
        return faiss.read_index(str(index_file))


class OSRAGPipeline:
    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self.repo = ChunkRepository(config.chunks_file, config.mapping_file)
        self.embedder = get_embedder(config.model_name, config.batch_size)

    def create_index(self) -> IndexStats:
        stats = IndexStats()
        chunks = self.repo.load_chunks()
        stats.discovered_chunks = len(chunks)

        texts: List[str] = []
        kept_chunks: List[Dict[str, str]] = []
        for chunk in chunks:
            content = chunk.get("content", "").strip()
            if not content:
                stats.skipped_chunks += 1
                continue
            texts.append(content)
            kept_chunks.append(chunk)

        embeddings = self.embedder.encode_texts(texts)
        stats.embedding_dim = self.embedder.embedding_dim
        index = FaissStore.build_index(embeddings=embeddings, embedding_dim=stats.embedding_dim)
        stats.indexed_chunks = len(kept_chunks)

        FaissStore.save(index, self.config.index_file)
        self.repo.save_mapping(kept_chunks)
        LOGGER.info(
            "Saved index (%d vectors) to %s", stats.indexed_chunks, self.config.index_file
        )
        LOGGER.info("Saved mapping (%d records) to %s", stats.indexed_chunks, self.config.mapping_file)
        return stats

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, object]]:
        clean_query = query.strip()
        if not clean_query:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        mapping = self.repo.load_mapping()
        if not mapping:
            LOGGER.warning("Empty mapping; run create_index() first.")
            return []

        index = FaissStore.load(self.config.index_file)
        if index.ntotal == 0:
            LOGGER.warning("Index is empty; run create_index() after preparing chunks.")
            return []

        query_emb = self.embedder.encode_texts([clean_query])
        search_k = min(top_k, int(index.ntotal))
        scores, indices = index.search(query_emb, search_k)

        hits: List[Dict[str, object]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(mapping):
                continue
            record = mapping[idx]
            hits.append(
                {
                    "id": int(record.get("id", idx)),
                    "topic": str(record.get("topic", "Unknown")),
                    "content": str(record.get("content", "")),
                    "score": float(score),
                }
            )
        return hits


@lru_cache(maxsize=4)
def get_embedder(model_name: str, batch_size: int) -> EmbeddingService:
    LOGGER.info("Loading embedding model: %s", model_name)
    return EmbeddingService(model_name=model_name, batch_size=batch_size)


def build_pipeline(
    project_root: Optional[Path] = None,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> OSRAGPipeline:
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    config = RAGConfig.from_root(root, model_name=model_name, batch_size=batch_size)
    return OSRAGPipeline(config=config)


def create_index(
    project_root: Optional[Path] = None,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> Dict[str, int]:
    """
    Build embeddings from os_chunks.json and persist FAISS + chunk mapping.
    """
    pipeline = build_pipeline(project_root=project_root, model_name=model_name, batch_size=batch_size)
    stats = pipeline.create_index()
    return {
        "discovered_chunks": stats.discovered_chunks,
        "indexed_chunks": stats.indexed_chunks,
        "embedding_dim": stats.embedding_dim,
        "skipped_chunks": stats.skipped_chunks,
    }


def retrieve(
    query: str,
    top_k: int = 5,
    project_root: Optional[Path] = None,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> List[Dict[str, object]]:
    """
    Retrieve top-k semantically similar chunks from persisted FAISS index.
    """
    pipeline = build_pipeline(project_root=project_root, model_name=model_name, batch_size=batch_size)
    return pipeline.retrieve(query=query, top_k=top_k)


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build and query OS FAISS index.")
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument("--model-name", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--verbose", action="store_true")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("create-index", help="Create FAISS index and mapping.")

    query_parser = subparsers.add_parser("query", help="Run semantic retrieval.")
    query_parser.add_argument("--query", required=True, type=str)
    query_parser.add_argument("--top-k", default=5, type=int)
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    if args.command == "create-index":
        stats = create_index(
            project_root=args.project_root,
            model_name=args.model_name,
            batch_size=args.batch_size,
        )
        LOGGER.info("Index build complete: %s", stats)
        return 0

    if args.command == "query":
        results = retrieve(
            query=args.query,
            top_k=args.top_k,
            project_root=args.project_root,
            model_name=args.model_name,
            batch_size=args.batch_size,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
