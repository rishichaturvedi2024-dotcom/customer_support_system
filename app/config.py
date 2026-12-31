"""Runtime settings, read from environment variables (or a .env file)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name) or default)


@dataclass(frozen=True)
class Settings:
    llm_model: str = _env("SUPPORT_LLM_MODEL", "llama3")
    embed_model: str = _env("SUPPORT_EMBED_MODEL", "nomic-embed-text")
    ollama_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    data_dir: str = _env("SUPPORT_DATA_DIR", str(ROOT / "data"))
    index_dir: str = _env("SUPPORT_INDEX_DIR", str(ROOT / "chroma_db"))
    memory_db: str = _env("SUPPORT_MEMORY_DB", str(ROOT / "memory.db"))
    store_db: str = _env("SUPPORT_STORE_DB", str(ROOT / "support.db"))
    supervisor_key: str = _env("SUPPORT_SUPERVISOR_KEY", "")
    timeout_seconds: float = 120
    top_k: int = 3
