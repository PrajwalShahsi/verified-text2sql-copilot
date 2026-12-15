"""Environment and path configuration for the Verified Text-to-SQL Copilot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def resolve_semantic_layer_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve semantic_layer.yaml path from explicit arg, env var, or repo default."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()

    env_path = os.getenv("SEMANTIC_LAYER_PATH", "").strip()
    if env_path:
        candidate = Path(env_path)
        resolved = candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
        if resolved.is_file():
            return resolved

    return PROJECT_ROOT / "semantic_layer.yaml"


def resolve_duckdb_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve target DuckDB warehouse path from explicit arg, DUCKDB_PATH env var, or demo fallback."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()

    env_path = os.getenv("DUCKDB_PATH", "").strip()
    if env_path:
        candidate = Path(env_path)
        resolved = candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
        if resolved.is_file():
            return resolved

    return PROJECT_ROOT / "data" / "demo_warehouse.duckdb"


@dataclass(frozen=True)
class CopilotSettings:
    """Runtime settings loaded from environment variables with safe defaults."""

    semantic_layer_path: Path
    duckdb_path: Path
    llm_provider: str
    openai_base_url: str
    openai_api_key: str
    openai_model: str
    gemini_api_key: str
    gemini_model: str
    max_retries: int = 2
    default_limit: int = 1000
    temperature: float = 0.0

    @classmethod
    def from_env(
        cls,
        *,
        semantic_layer_path: str | Path | None = None,
        duckdb_path: str | Path | None = None,
        llm_provider: str | None = None,
    ) -> CopilotSettings:
        provider = (llm_provider or os.getenv("LLM_PROVIDER", "openai_compatible")).strip().lower()
        return cls(
            semantic_layer_path=resolve_semantic_layer_path(semantic_layer_path),
            duckdb_path=resolve_duckdb_path(duckdb_path),
            llm_provider=provider,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8081/v1").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "local-no-key-required").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "qwen2.5-1.5b-instruct").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            max_retries=int(os.getenv("COPILOT_MAX_RETRIES", "2")),
            default_limit=int(os.getenv("COPILOT_DEFAULT_LIMIT", "1000")),
            temperature=float(os.getenv("COPILOT_TEMPERATURE", "0.0")),
        )
