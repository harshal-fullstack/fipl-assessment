"""Configuration loaded from environment variables (with optional .env support)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    kb_tickets_path: Path
    modules_dir: Path
    index_dir: Path
    index_db_path: Path
    candidate_name: str
    llm_provider: str
    llm_model: str
    llm_api_key: str
    enable_cache: bool
    enable_pii_masking: bool
    top_k_tickets: int
    top_k_module_chunks: int
    min_citation_score: float


def get_settings() -> Settings:
    index_dir = Path(os.getenv("INDEX_DIR", str(REPO_ROOT / "data" / "index")))
    if not index_dir.is_absolute():
        index_dir = REPO_ROOT / index_dir

    kb_tickets_path = Path(
        os.getenv("KB_TICKETS_PATH", str(REPO_ROOT / "data" / "tickets" / "past_tickets.json"))
    )
    if not kb_tickets_path.is_absolute():
        kb_tickets_path = REPO_ROOT / kb_tickets_path

    modules_dir = Path(os.getenv("MODULES_DIR", str(REPO_ROOT / "data" / "modules")))
    if not modules_dir.is_absolute():
        modules_dir = REPO_ROOT / modules_dir

    provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()

    default_model = {
        "gemini": "gemini-3.5-flash-lite",
        "groq": "llama-3.1-8b-instant",
        "openai": "gpt-4o-mini",
    }.get(provider, "deterministic-hybrid-v1")

    return Settings(
        repo_root=REPO_ROOT,
        kb_tickets_path=kb_tickets_path,
        modules_dir=modules_dir,
        index_dir=index_dir,
        index_db_path=index_dir / "kb.sqlite",
        candidate_name=os.getenv("CANDIDATE_NAME", "harshal-fullstack").strip() or "harshal-fullstack",
        llm_provider=provider if provider in ("none", "gemini", "groq", "openai") else "none",
        llm_model=os.getenv("LLM_MODEL", default_model).strip() or default_model,
        llm_api_key=api_key,
        enable_cache=os.getenv("ENABLE_CACHE", "true").strip().lower() not in ("0", "false", "no"),
        enable_pii_masking=os.getenv("ENABLE_PII_MASKING", "true").strip().lower()
        not in ("0", "false", "no"),
        top_k_tickets=int(os.getenv("TOP_K_TICKETS", "5")),
        top_k_module_chunks=int(os.getenv("TOP_K_MODULE_CHUNKS", "5")),
        min_citation_score=float(os.getenv("MIN_CITATION_SCORE", "0.24")),
    )
