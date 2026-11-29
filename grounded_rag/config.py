"""Central configuration. Every knob is overridable through environment variables
(or a local .env file) so the same code runs in the offline demo, CI, and live mode."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load .env for local runs
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is a convenience only
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # --- corpus / data ---
    corpus_dir: Path = field(default_factory=lambda: Path(_env("CORPUS_DIR", str(PROJECT_ROOT / "data" / "corpus"))))
    mock_api_dir: Path = field(default_factory=lambda: Path(_env("MOCK_API_DIR", str(PROJECT_ROOT / "data" / "mock_apis"))))

    # --- chunking (see docs/ARCHITECTURE_NOTE.md for the reasoning) ---
    chunk_target_words: int = int(_env("CHUNK_TARGET_WORDS", "110"))
    chunk_overlap_sentences: int = int(_env("CHUNK_OVERLAP_SENTENCES", "1"))
    chunk_max_words: int = int(_env("CHUNK_MAX_WORDS", "180"))

    # --- retrieval ---
    top_k: int = int(_env("TOP_K", "6"))
    min_retrieval_score: float = float(_env("MIN_RETRIEVAL_SCORE", "0.10"))
    chart_lane_k: int = int(_env("CHART_LANE_K", "4"))
    chart_min_score: float = float(_env("CHART_MIN_SCORE", "0.03"))
    context_token_budget: int = int(_env("CONTEXT_TOKEN_BUDGET", "2500"))

    # --- LLM ---
    backend: str = _env("LLM_BACKEND", "mock")  # "live" | "mock"
    model: str = _env("LLM_MODEL", "")  # required for the live backend
    effort: str = _env("LLM_EFFORT", "medium")
    max_tokens: int = int(_env("LLM_MAX_TOKENS", "16000"))
    use_refusal_fallbacks: bool = _env("LLM_USE_FALLBACKS", "1") == "1"
    llm_max_retries: int = int(_env("LLM_MAX_RETRIES", "3"))
    llm_backoff_base_s: float = float(_env("LLM_BACKOFF_BASE_S", "1.0"))
    prompt_version: str = _env("PROMPT_VERSION", "v2")

    # --- agent loop ---
    max_agent_steps: int = int(_env("MAX_AGENT_STEPS", "6"))
    max_repair_attempts: int = int(_env("MAX_REPAIR_ATTEMPTS", "2"))
    tool_timeout_s: float = float(_env("TOOL_TIMEOUT_S", "2.0"))
    tool_max_retries: int = int(_env("TOOL_MAX_RETRIES", "1"))

    # --- guardrails ---
    high_confidence: float = float(_env("HIGH_CONFIDENCE", "0.75"))
    medium_confidence: float = float(_env("MEDIUM_CONFIDENCE", "0.50"))

    # --- service ---
    service_api_key: str | None = os.environ.get("SERVICE_API_KEY") or None


# Prices (USD per 1M tokens) used for cost estimates in the response metadata. Set them to
# the configured model's list prices; the defaults correspond to a large-tier model.
PRICE_IN_PER_MTOK = float(_env("LLM_PRICE_IN_PER_MTOK", "4.00"))
PRICE_OUT_PER_MTOK = float(_env("LLM_PRICE_OUT_PER_MTOK", "20.00"))


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    if model.startswith("mock"):
        return 0.0
    in_price, out_price = PRICE_IN_PER_MTOK, PRICE_OUT_PER_MTOK
    return round(input_tokens / 1e6 * in_price + output_tokens / 1e6 * out_price, 6)


def get_settings() -> Settings:
    return Settings()
