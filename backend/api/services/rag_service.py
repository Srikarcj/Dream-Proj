from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

from backend.rag.rag_pipeline import create_index, retrieve


LOGGER = logging.getLogger("api.rag_service")


class RAGService:
    def __init__(self, project_root: Path, default_top_k: int = 5) -> None:
        self.project_root = project_root
        self.default_top_k = default_top_k

        processed_dir = self.project_root / "data" / "processed"
        self.chunks_file = processed_dir / "os_chunks.json"
        self.index_file = processed_dir / "os_chunks.index.faiss"
        self.mapping_file = processed_dir / "os_chunk_mapping.json"

        self._ensure_index_ready()

    def retrieve_context(self, query: str, top_k: int | None = None) -> List[Dict[str, object]]:
        search_k = top_k or self.default_top_k
        return retrieve(query=query, top_k=search_k, project_root=self.project_root)

    def _ensure_index_ready(self) -> None:
        if self.index_file.exists() and self.mapping_file.exists():
            return
        if not self.chunks_file.exists():
            LOGGER.warning("Chunk file is missing. Retrieval will return no context: %s", self.chunks_file)
            return
        LOGGER.info("FAISS index not found. Building index from os_chunks.json.")
        create_index(project_root=self.project_root)

