"""Configuration for game systems and LLM settings."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RAG_INSTRUCTIONS = """\
Manual excerpts. STRICT RULES:
- Use ONLY the information contained in these excerpts.
- If the excerpts do not contain enough information, reply EXACTLY: \
"I can't find anything about this in the manual." Add nothing else.
- Do NOT fill gaps with general knowledge of fantasy or other tabletop RPG systems.
- Do NOT invent classes, abilities, spells, NPCs or mechanics that do not appear \
literally in the excerpts.
- If the user mentions concepts foreign to the manual (for example races or classes \
from other games), point out that they are not part of {game}.

Excerpts:

{context}"""


@dataclass
class GameConfig:
    """Configuration for a specific game system."""

    name: str
    language: str
    system_prompt: str
    model_path: str
    manual_path: str = ""
    temperature: float = 0.7
    max_tokens: int = 1024
    n_ctx: int = 4096
    n_gpu_layers: int = -1  # -1 = all layers on GPU
    n_batch: int = 512
    n_threads: int | None = None  # None = llama.cpp picks
    flash_attn: bool = True

    # Retrieval
    rag_enabled: bool = False
    rag_index_path: str = ""
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    rag_top_k: int = 5
    rag_chunk_size: int = 600
    rag_chunk_overlap: int = 100
    synthetic_rosters: list[dict[str, Any]] = field(default_factory=list)

    # Prompting: rag_instructions takes {game} and {context}; labels tag each excerpt
    rag_instructions: str = DEFAULT_RAG_INSTRUCTIONS
    page_ref_pattern: str = r"\b(?:page|pg\.?|p\.)\s*(\d{1,3})\b"
    page_label: str = "page"
    roster_label: str = "list"

    # PDF cleanup: strip_patterns are multiline regexes removed from every page
    skip_pages_before: int = 0
    tail_markers: list[str] = field(default_factory=list)
    strip_patterns: list[str] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GameConfig":
        """Load game configuration from a YAML file."""
        with open(path) as f:
            data: dict[str, Any] = yaml.safe_load(f)
        data.pop("fine_tune", None)  # legacy, ignored
        return cls(**data)

    @classmethod
    def available_configs(cls, config_dir: str | Path = "config") -> list[str]:
        """List available game system config files."""
        config_path = Path(config_dir)
        if not config_path.exists():
            return []
        return sorted(p.stem for p in config_path.glob("*.yaml"))
