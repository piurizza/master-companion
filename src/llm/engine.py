"""LLM inference engine using llama-cpp-python."""

from collections.abc import Iterator
from pathlib import Path

from llama_cpp import Llama

from src.llm.config import GameConfig


class LLMEngine:
    """Wraps llama-cpp-python for chat inference."""

    def __init__(self, config: GameConfig) -> None:
        self.config = config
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
            verbose=False,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a response for the given message history."""
        full_messages = [
            {"role": "system", "content": self.config.system_prompt},
            *messages,
        ]
        response = self._model.create_chat_completion(
            messages=full_messages,
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
        )
        return response["choices"][0]["message"]["content"] or ""

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream a response token by token."""
        full_messages = [
            {"role": "system", "content": self.config.system_prompt},
            *messages,
        ]
        stream = self._model.create_chat_completion(
            messages=full_messages,
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {})
            token = delta.get("content", "")
            if token:
                yield token
