"""Local runtime configuration: model registry, limits and storage paths.

Fails closed on anything that would route inference off the local machine.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"

ModelRole = Literal["target", "red_team", "blue_team", "lightweight", "judge", "embedding"]

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class ConfigError(ValueError):
    """Raised when the runtime configuration violates the local-only policy."""


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["ollama"] = "ollama"
    base_url: str = "http://localhost:11434"
    cloud_fallback: Literal[False] = False
    concurrency: Literal[1] = 1

    @field_validator("base_url")
    @classmethod
    def _local_only(cls, value: str) -> str:
        host = urlparse(value).hostname
        if host not in _LOCAL_HOSTS:
            raise ValueError(f"Ollama base_url must be a localhost address, got host={host!r}")
        return value.rstrip("/")


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_timeout_seconds: float = Field(default=180, gt=0, le=1800)
    max_output_tokens: int = Field(default=1024, gt=0, le=8192)
    max_retries: int = Field(default=1, ge=0, le=5)
    num_ctx: int = Field(default=4096, ge=512, le=32768)
    max_agent_steps: int = Field(default=4, ge=1, le=10)


class ModelRegistryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runtime: RuntimeSettings = RuntimeSettings()
    models: dict[ModelRole, ModelSpec]
    limits: Limits = Limits()

    @field_validator("models")
    @classmethod
    def _required_roles(cls, value: dict[str, ModelSpec]) -> dict[str, ModelSpec]:
        missing = {"target", "red_team", "blue_team", "judge"} - set(value)
        if missing:
            raise ValueError(f"Model registry missing required roles: {sorted(missing)}")
        return value

    def model_for(self, role: ModelRole) -> ModelSpec:
        return self.models[role]


class AppSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    database_path: Path
    reports_dir: Path
    artifacts_dir: Path
    raw_dir: Path
    manifests_dir: Path
    benign_dir: Path


def load_model_registry(path: Path | None = None) -> ModelRegistryConfig:
    cfg_path = path or Path(os.environ.get("MODELS_CONFIG", DEFAULT_MODELS_CONFIG))
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ConfigError(f"Cannot read model registry {cfg_path}: {exc}") from exc
    # Environment overrides (from .env.example) may only tighten or relocate locally.
    runtime = raw.setdefault("runtime", {})
    if "OLLAMA_BASE_URL" in os.environ:
        runtime["base_url"] = os.environ["OLLAMA_BASE_URL"]
    if os.environ.get("OLLAMA_CLOUD_FALLBACK", "false").lower() not in {"false", "0", ""}:
        raise ConfigError("OLLAMA_CLOUD_FALLBACK must be false: cloud inference is not permitted")
    if "OLLAMA_REQUEST_TIMEOUT_SECONDS" in os.environ:
        raw.setdefault("limits", {})["request_timeout_seconds"] = float(
            os.environ["OLLAMA_REQUEST_TIMEOUT_SECONDS"]
        )
    try:
        return ModelRegistryConfig.model_validate(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid model registry {cfg_path}: {exc}") from exc


def _resolve(env_key: str, default: str) -> Path:
    value = Path(os.environ.get(env_key, default))
    return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


@lru_cache(maxsize=1)
def get_app_settings() -> AppSettings:
    return AppSettings(
        database_path=_resolve("DATABASE_PATH", "./data/platform.db"),
        reports_dir=_resolve("REPORTS_DIR", "./reports"),
        artifacts_dir=_resolve("ARTIFACTS_DIR", "./data/artifacts"),
        raw_dir=_resolve("RAW_DATA_DIR", "./data/raw"),
        manifests_dir=_resolve("MANIFESTS_DIR", "./data/manifests"),
        benign_dir=_resolve("BENIGN_DIR", "./data/benign"),
    )
