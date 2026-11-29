"""Versioned prompt files. See docs/PROMPT_ITERATIONS.md for the v1 -> v2 rationale."""

from __future__ import annotations

from pathlib import Path

_DIR = Path(__file__).resolve().parent
AVAILABLE_VERSIONS = ("v1", "v2")


def load_system_prompt(version: str) -> str:
    if version not in AVAILABLE_VERSIONS:
        raise ValueError(f"unknown prompt version '{version}', expected one of {AVAILABLE_VERSIONS}")
    return (_DIR / f"system_{version}.md").read_text(encoding="utf-8").strip()


def render_repair_prompt(error_code: str, details: str) -> str:
    return (_DIR / "repair.md").read_text(encoding="utf-8").format(error_code=error_code, details=details).strip()


def render_user_message(query: str, context_blocks: list[str], patient_id: str | None, notes: list[str]) -> str:
    scope = f"Patient in scope: {patient_id}" if patient_id else "Patient in scope: none specified"
    ctx = "\n\n".join(context_blocks) if context_blocks else "(no passages were retrieved)"
    extra = ("\n" + "\n".join(f"Note: {n}" for n in notes)) if notes else ""
    return f"<context>\n{ctx}\n</context>\n\n{scope}{extra}\n\n<question>\n{query}\n</question>"
