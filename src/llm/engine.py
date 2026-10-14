"""LLM inference engine using llama-cpp-python."""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import cast

from llama_cpp import Llama
from llama_cpp.llama_types import (
    ChatCompletionRequestMessage,
    CreateChatCompletionResponse,
    CreateChatCompletionStreamResponse,
)

from src.llm.config import GameConfig
from src.rag.chunker import Chunk
from src.rag.context import find_page_refs, format_context, merge_chunks
from src.rag.retriever import Retriever

_RECENT_TURNS = 3


class LLMEngine:
    """Wraps llama-cpp-python for chat inference, with optional RAG context."""

    def __init__(self, config: GameConfig, retriever: Retriever | None = None) -> None:
        self.config = config
        self.retriever = retriever
        self._page_ref_re = re.compile(config.page_ref_pattern, re.IGNORECASE)
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                f"Download a GGUF model and place it at: {model_path.resolve()}"
            )
        self._model = Llama(
            model_path=str(model_path),
            n_ctx=config.n_ctx,
            n_gpu_layers=config.n_gpu_layers,
            n_batch=config.n_batch,
            n_threads=config.n_threads,
            flash_attn=config.flash_attn,
            verbose=False,
        )

    def _build_query(self, messages: list[dict[str, str]]) -> str:
        """Concatenate the last few turns so follow-ups retain context."""
        recent = messages[-(_RECENT_TURNS * 2) :]
        return "\n".join(m["content"] for m in recent if m.get("content"))

    def _page_chunks(self, text: str) -> list[Chunk]:
        """Return chunks for every explicit page reference in text."""
        if not self.retriever:
            return []
        refs = find_page_refs(text, self._page_ref_re)
        return [c for c in self.retriever.store.chunks if c.page_idx in refs]

    def _retrieve_context(self, messages: list[dict[str, str]]) -> str:
        if not self.retriever or not messages:
            return ""
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        semantic = self.retriever.query(self._build_query(messages), k=self.config.rag_top_k)
        merged = merge_chunks(self._page_chunks(last_user), semantic)
        if not merged:
            return ""
        return format_context(merged, self.config.page_label, self.config.roster_label)

    def _build_messages(
        self, messages: list[dict[str, str]]
    ) -> list[ChatCompletionRequestMessage]:
        system = self.config.system_prompt
        context = self._retrieve_context(messages)
        if context:
            instructions = self.config.rag_instructions.format(
                game=self.config.name, context=context
            )
            system = f"{system}\n\n{instructions}"
        full = [{"role": "system", "content": system}, *messages]
        return cast(list[ChatCompletionRequestMessage], full)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a response for the given message history."""
        response = cast(
            CreateChatCompletionResponse,
            self._model.create_chat_completion(
                messages=self._build_messages(messages),
                temperature=temperature or self.config.temperature,
                max_tokens=max_tokens or self.config.max_tokens,
            ),
        )
        return response["choices"][0]["message"]["content"] or ""

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream a response token by token."""
        stream = cast(
            Iterator[CreateChatCompletionStreamResponse],
            self._model.create_chat_completion(
                messages=self._build_messages(messages),
                temperature=temperature or self.config.temperature,
                max_tokens=max_tokens or self.config.max_tokens,
                stream=True,
            ),
        )
        for chunk in stream:
            choice = chunk["choices"][0]
            token = choice["delta"].get("content") if "delta" in choice else None
            if isinstance(token, str) and token:
                yield token
