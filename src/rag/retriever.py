"""Retriever that encodes queries and searches a VectorStore."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from src.rag.chunker import Chunk
from src.rag.store import VectorStore


class Retriever:
    def __init__(self, store: VectorStore, model: SentenceTransformer) -> None:
        self.store = store
        self.model = model

    @classmethod
    def load(cls, index_path: str | Path, model_name: str) -> "Retriever":
        store = VectorStore.load(index_path)
        model = SentenceTransformer(model_name)
        return cls(store, model)

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        vecs = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)

    def query(self, text: str, k: int = 5) -> list[Chunk]:
        vec = self.encode([text])[0]
        return self.store.search(vec, k)
