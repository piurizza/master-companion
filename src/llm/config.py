"""Configuration for game systems and LLM settings."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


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

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GameConfig":
        """Load game configuration from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    @classmethod
    def available_configs(cls, config_dir: str | Path = "config") -> list[str]:
        """List available game system config files."""
        config_path = Path(config_dir)
        if not config_path.exists():
            return []
        return [p.stem for p in config_path.glob("*.yaml")]


@dataclass
class AppConfig:
    """Top-level application configuration."""

    config_dir: str = "config"
    default_game: str = "fabula_ultima"
    host: str = "0.0.0.0"
    port: int = 8501
    auth_password: str = ""
    ngrok_authtoken: str = ""
    share_port: int = 8501

    _game_configs: dict[str, GameConfig] = field(default_factory=dict, repr=False)

    def get_game_config(self, game: str | None = None) -> GameConfig:
        """Load and cache a game config by name."""
        game = game or self.default_game
        if game not in self._game_configs:
            path = Path(self.config_dir) / f"{game}.yaml"
            self._game_configs[game] = GameConfig.from_yaml(path)
        return self._game_configs[game]
