"""Tools the model can call inside the reasoning loop.

Every tool:
- declares a JSON Schema that is sent to the model AND enforced locally (jsonschema)
  before execution - the model's arguments are untrusted input;
- runs under a hard timeout in a worker thread, with a bounded retry for transient errors;
- returns a ToolResult that is fed back to the model as a tool_result block (is_error=True
  on failure) and recorded in the response's tool trace for auditability.
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

import jsonschema

from .text import tokenize


class ToolTransientError(Exception):
    """Retryable upstream failure (e.g. HTTP 503 from the mock API)."""


class ToolInputError(Exception):
    """Arguments failed validation; not retried - the model is told to fix them."""


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., dict]

    def to_api(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


@dataclass
class ToolResult:
    call_id: str
    name: str
    input: dict
    ok: bool
    output: dict | None = None
    error: str | None = None
    error_type: str | None = None  # "timeout" | "upstream" | "invalid_input" | "unknown_tool" | "internal"
    latency_ms: int = 0
    attempts: int = 1

    def content_for_model(self) -> str:
        if self.ok:
            return json.dumps(self.output, ensure_ascii=False)
        return json.dumps({"error": self.error_type, "message": self.error}, ensure_ascii=False)


# --------------------------------------------------------------------------- mock backends


class MockICD10Service:
    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.codes: list[dict] = data["codes"]
        self.by_code = {c["code"].upper(): c for c in self.codes}

    def lookup(self, query: str, max_results: int = 3) -> dict:
        q = query.strip()
        if not q:
            raise ToolInputError("query must be a non-empty diagnosis term or ICD-10 code")
        exact = self.by_code.get(q.upper())
        if exact:
            return {"query": q, "match_type": "code", "results": [self._public(exact, 1.0)]}
        q_terms = set(tokenize(q))
        scored = []
        for c in self.codes:
            best = 0.0
            for phrase in [c["description"], *c["synonyms"]]:
                p_terms = set(tokenize(phrase))
                if not p_terms or not q_terms:
                    continue
                overlap = len(q_terms & p_terms)
                # F1-style score: rewards phrases that cover the query without extra terms
                prec, rec = overlap / len(p_terms), overlap / len(q_terms)
                f1 = 0.0 if overlap == 0 else 2 * prec * rec / (prec + rec)
                best = max(best, f1)
            if best >= 0.5:
                scored.append((best, c))
        scored.sort(key=lambda x: (-x[0], x[1]["code"]))
        return {
            "query": q,
            "match_type": "term",
            "results": [self._public(c, round(s, 3)) for s, c in scored[:max_results]],
            "note": "Mock reference data. A certified coder must validate any code before submission.",
        }

    @staticmethod
    def _public(c: dict, score: float) -> dict:
        return {
            "code": c["code"],
            "description": c["description"],
            "billable": c["billable"],
            "hcc_category": c["mock_hcc"],
            "match_score": score,
        }


class MockEligibilityService:
    def __init__(self, path: Path, timeout_sleep_s: float = 5.0) -> None:
        self.members = json.loads(path.read_text(encoding="utf-8"))["members"]
        self.timeout_sleep_s = timeout_sleep_s

    def check(self, member_id: str, service_date: str) -> dict:
        try:
            d = date.fromisoformat(service_date)
        except ValueError as e:
            raise ToolInputError(f"service_date must be YYYY-MM-DD: {e}") from e
        if member_id == "M-99999":
            time.sleep(self.timeout_sleep_s)  # simulated hung upstream
        if member_id == "M-50300":
            raise ToolTransientError("eligibility upstream returned HTTP 503")
        m = self.members.get(member_id)
        if m is None:
            return {"member_id": member_id, "service_date": service_date, "found": False, "eligible": False,
                    "reason": "member not found"}
        start, end = date.fromisoformat(m["coverage_start"]), date.fromisoformat(m["coverage_end"])
        eligible = start <= d <= end
        return {
            "member_id": member_id,
            "service_date": service_date,
            "found": True,
            "eligible": eligible,
            "plan": m["plan"],
            "coverage_start": m["coverage_start"],
            "coverage_end": m["coverage_end"],
            "reason": "active coverage on service date" if eligible else "no active coverage on service date",
        }


def calculate_bmi(weight_kg: float, height_cm: float) -> dict:
    if not (20 <= weight_kg <= 400) or not (100 <= height_cm <= 250):
        raise ToolInputError("weight_kg must be 20-400 and height_cm 100-250")
    bmi = weight_kg / (height_cm / 100) ** 2
    if bmi >= 40:
        cls = "Class 3 obesity (BMI >= 40)"
    elif bmi >= 35:
        cls = "Class 2 obesity (BMI 35-39.9)"
    elif bmi >= 30:
        cls = "Class 1 obesity (BMI 30-34.9)"
    elif bmi >= 25:
        cls = "Overweight (BMI 25-29.9)"
    else:
        cls = "Not overweight (BMI < 25)"
    return {"weight_kg": weight_kg, "height_cm": height_cm, "bmi": round(bmi, 1), "bmi_class": cls}


# --------------------------------------------------------------------------- registry


class ToolRegistry:
    def __init__(self, mock_api_dir: Path, timeout_s: float = 2.0, max_retries: int = 1) -> None:
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.icd = MockICD10Service(Path(mock_api_dir) / "icd10_mock.json")
        self.elig = MockEligibilityService(Path(mock_api_dir) / "eligibility_mock.json")
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")
        self.specs: dict[str, ToolSpec] = {
            s.name: s
            for s in [
                ToolSpec(
                    name="icd10_lookup",
                    description=(
                        "Look up ICD-10-CM codes in the (mock) reference table. Input a diagnosis term exactly "
                        "as documented in the chart (e.g. 'chronic kidney disease stage 3a') or an ICD-10 code. "
                        "Returns candidate codes with descriptions and HCC category. Use this for EVERY code you "
                        "mention - never state a code from memory."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "minLength": 1, "maxLength": 200,
                                      "description": "Diagnosis term as documented, or an ICD-10 code"}
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                    fn=lambda query: self.icd.lookup(query),
                ),
                ToolSpec(
                    name="eligibility_check",
                    description=(
                        "Check a member's plan eligibility on a date of service via the (mock) eligibility API. "
                        "Use when the question involves coverage, eligibility, or authorization for a member ID."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "member_id": {"type": "string", "pattern": "^M-\\d{5}$"},
                            "service_date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                        },
                        "required": ["member_id", "service_date"],
                        "additionalProperties": False,
                    },
                    fn=lambda member_id, service_date: self.elig.check(member_id, service_date),
                ),
                ToolSpec(
                    name="calculate_bmi",
                    description=(
                        "Deterministic BMI calculator. Use it instead of doing arithmetic yourself whenever a "
                        "weight and height are documented and BMI matters to the question."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "weight_kg": {"type": "number"},
                            "height_cm": {"type": "number"},
                        },
                        "required": ["weight_kg", "height_cm"],
                        "additionalProperties": False,
                    },
                    fn=calculate_bmi,
                ),
            ]
        }

    def api_tools(self) -> list[dict]:
        return [s.to_api() for s in self.specs.values()]

    def execute(self, name: str, tool_input: Any, call_id: str | None = None) -> ToolResult:
        call_id = call_id or f"call_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        spec = self.specs.get(name)
        safe_input = tool_input if isinstance(tool_input, dict) else {"_raw": tool_input}
        if spec is None:
            return ToolResult(call_id, name, safe_input, False, error=f"unknown tool '{name}'", error_type="unknown_tool")
        try:
            jsonschema.validate(tool_input, spec.input_schema)
        except jsonschema.ValidationError as e:
            return ToolResult(call_id, name, safe_input, False, error=f"invalid arguments: {e.message}",
                              error_type="invalid_input", latency_ms=int((time.perf_counter() - t0) * 1000))

        attempts = 0
        while True:
            attempts += 1
            future = self._pool.submit(spec.fn, **tool_input)
            try:
                out = future.result(timeout=self.timeout_s)
                return ToolResult(call_id, name, tool_input, True, output=out, attempts=attempts,
                                  latency_ms=int((time.perf_counter() - t0) * 1000))
            except FutureTimeout:
                # A hung dependency is not retried: retrying would double user-facing latency.
                return ToolResult(call_id, name, tool_input, False, error=f"timed out after {self.timeout_s}s",
                                  error_type="timeout", attempts=attempts,
                                  latency_ms=int((time.perf_counter() - t0) * 1000))
            except ToolInputError as e:
                return ToolResult(call_id, name, tool_input, False, error=str(e), error_type="invalid_input",
                                  attempts=attempts, latency_ms=int((time.perf_counter() - t0) * 1000))
            except ToolTransientError as e:
                if attempts <= self.max_retries:
                    time.sleep(0.2 * attempts)
                    continue
                return ToolResult(call_id, name, tool_input, False, error=str(e), error_type="upstream",
                                  attempts=attempts, latency_ms=int((time.perf_counter() - t0) * 1000))
            except Exception as e:  # never let a tool bug crash the request
                return ToolResult(call_id, name, tool_input, False, error=f"{type(e).__name__}: {e}",
                                  error_type="internal", attempts=attempts,
                                  latency_ms=int((time.perf_counter() - t0) * 1000))
