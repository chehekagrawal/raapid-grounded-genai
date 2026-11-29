"""Turn raw model text into a validated LLMAnswer, or a precise error the repair loop can
send back to the model.

Failure taxonomy (each one has its own error code so it is countable in logs/metrics):
  empty_output      - no text at all (e.g. the model only produced tool calls or got cut off)
  no_json_object    - prose with no {...} object
  truncated_json    - opening brace never closed (typical of max_tokens cut-off)
  malformed_json    - braces balanced but json.loads fails even after safe repairs
  schema_violation  - valid JSON, fails the pydantic contract (missing/extra/wrong-typed fields)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pydantic import ValidationError

from .schema import LLMAnswer


@dataclass
class ParseFailure(Exception):
    code: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_object(text: str) -> str:
    """Return the first balanced top-level {...} span, string-aware."""
    start = text.find("{")
    if start < 0:
        raise ParseFailure("no_json_object", "no '{' found in model output")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ParseFailure("truncated_json", "JSON object is not closed - output was likely cut off")


def _safe_repairs(s: str) -> str:
    """Only repairs that cannot change meaning: trailing commas and smart quotes.
    We deliberately do NOT 'auto-complete' truncated JSON - guessing the missing tail of a
    clinical answer is exactly the kind of silent fabrication we are trying to prevent."""
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s.replace("“", '"').replace("”", '"')


def parse_llm_json(text: str | None) -> dict:
    if not text or not text.strip():
        raise ParseFailure("empty_output", "model returned no text")
    fenced = _FENCE_RE.search(text)
    candidate = fenced.group(1) if fenced else text
    obj_text = _extract_object(candidate)
    try:
        return json.loads(obj_text)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(_safe_repairs(obj_text))
    except json.JSONDecodeError as e:
        raise ParseFailure("malformed_json", f"{e.msg} at line {e.lineno} col {e.colno}") from e


def format_validation_error(e: ValidationError) -> str:
    lines = []
    for err in e.errors()[:12]:
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"- {loc}: {err['msg']}")
    return "\n".join(lines)


def parse_and_validate(text: str | None) -> LLMAnswer:
    data = parse_llm_json(text)
    if not isinstance(data, dict):
        raise ParseFailure("schema_violation", "top-level JSON value must be an object")
    try:
        return LLMAnswer.model_validate(data)
    except ValidationError as e:
        raise ParseFailure("schema_violation", format_validation_error(e)) from e
