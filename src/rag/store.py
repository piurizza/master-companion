"""FAISS vector store with a JSONL sidecar for chunk metadata."""

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray

from src.rag.chunker import Chunk


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk]) -> None:
        self.index = index
        self.chunks = chunks

    @classmethod
    def build(cls, embeddings: NDArray[np.float32], chunks: list[Chunk]) -> "VectorStore":
        dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype(np.float32))
        return cls(index, chunks)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "index.faiss"))
        with open(out / "chunks.jsonl", "w") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        src = Path(path)
        index = faiss.read_index(str(src / "index.faiss"))
        chunks: list[Chunk] = []
        with open(src / "chunks.jsonl") as f:
            for line in f:
                chunks.append(Chunk(**json.loads(line)))
        return cls(index, chunks)

    def search(self, query_vec: NDArray[np.float32], k: int) -> list[Chunk]:
        q = query_vec.astype(np.float32).reshape(1, -1)
        _, ids = self.index.search(q, k)
        return [self.chunks[i] for i in ids[0] if 0 <= i < len(self.chunks)]
