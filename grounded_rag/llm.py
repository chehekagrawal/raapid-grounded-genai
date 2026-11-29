"""LLM backends behind one small interface.

- LiveLLM:  a hosted LLM called through the provider's official Python SDK (Messages-style
            API with client-side tool calling).
- MockLLM:      a deterministic, offline *test double* that speaks the same protocol
                (emits tool_use blocks, then a JSON answer). It exists so the full pipeline -
                retrieval, tool loop, parsing, repair, guardrails, eval - can be run and
                tested without an API key, and so failures (malformed JSON, bad citations,
                rate limits) can be injected on demand. It is NOT a substitute for the model's
                judgment; eval numbers from it measure the plumbing, not answer quality.

Both backends use the same content-block message format (text / tool_use / tool_result).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .text import content_terms, split_sentences, tokenize


class TransientLLMError(Exception):
    """Rate limit / overload / network error: safe to retry with backoff."""


class PermanentLLMError(Exception):
    """Bad request, auth, etc.: retrying will not help."""


class LLMRefusal(Exception):
    """The model declined (stop_reason == 'refusal')."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    assistant_message: dict
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResult: ...


def tool_results_message(results: list[tuple[str, str, bool]]) -> dict:
    """All tool results for one assistant turn go back in ONE user message."""
    return {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": cid, "content": content, "is_error": is_err}
            for cid, content, is_err in results
        ],
    }


# =============================================================================== Live

LIVE_SDK_MODULE = "anthropic"  # the provider SDK listed in requirements.txt
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LiveLLM:
    def __init__(self, model: str, max_tokens: int = 16000, effort: str = "medium", use_fallbacks: bool = True):
        if not model:
            raise ValueError("LLM_MODEL must be set to use the live backend")
        import importlib

        # provider SDK, imported lazily so the offline mode needs no SDK or credentials
        sdk = importlib.import_module(LIVE_SDK_MODULE)
        self._sdk = sdk
        # SDK-level retries are disabled: the agent owns retry/backoff so every attempt is
        # visible in our logs and counted against one request-level budget.
        self.client = sdk.Anthropic(api_key=os.environ.get("LLM_API_KEY") or None, max_retries=0, timeout=120.0)
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.use_fallbacks = use_fallbacks

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResult:
        a = self._sdk
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            # Static prefix (tools + system) is marked cacheable; the per-request context and
            # question live in messages, after the breakpoint.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            tools=tools,
            thinking={"type": "adaptive"},
        )
        extra_body: dict[str, Any] = {"output_config": {"effort": self.effort}}
        try:
            if self.use_fallbacks:
                # On a safety-classifier decline the API re-runs the turn on a fallback model.
                extra_body["fallbacks"] = "default"
                resp = self.client.beta.messages.create(**kwargs, betas=[FALLBACK_BETA], extra_body=extra_body)
            else:
                resp = self.client.messages.create(**kwargs, extra_body=extra_body)
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError, a.APITimeoutError) as e:
            raise TransientLLMError(f"{type(e).__name__}: {e}") from e
        except a.APIStatusError as e:
            if e.status_code in (408, 409, 429) or e.status_code >= 500:
                raise TransientLLMError(f"HTTP {e.status_code}: {e}") from e
            raise PermanentLLMError(f"HTTP {e.status_code}: {e}") from e

        if resp.stop_reason == "refusal":
            raise LLMRefusal(str(getattr(resp, "stop_details", None) or "model declined"))

        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        calls = [ToolCall(b.id, b.name, b.input) for b in resp.content if getattr(b, "type", None) == "tool_use"]
        usage = resp.usage
        return LLMResult(
            text=text,
            tool_calls=calls,
            stop_reason=resp.stop_reason or "",
            # Append the full content (incl. reasoning blocks) unchanged - required for tool loops.
            assistant_message={"role": "assistant", "content": resp.content},
            input_tokens=(usage.input_tokens or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0),
            output_tokens=usage.output_tokens or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        )


# =============================================================================== Mock

_CHUNK_RE = re.compile(r'<chunk id="([^"]+)" doc_type="([^"]+)"[^>]*>\n(.*?)\n</chunk>', re.DOTALL)
_QUESTION_RE = re.compile(r"<question>\n(.*?)\n</question>", re.DOTALL)
_SCOPE_RE = re.compile(r"Patient in scope: (\S+)")

# Clinical phrases the mock "recognises" in chart text and sends to icd10_lookup.
_MOCK_DIAGNOSIS_PHRASES = [
    "type 2 diabetes mellitus with diabetic chronic kidney disease",
    "chronic kidney disease stage 3a",
    "essential hypertension",
    "morbid obesity due to excess calories",
    "hyperlipidemia",
    "hyperglycemia",
    "chronic systolic (hfref) heart failure",
    "chronic obstructive pulmonary disease",
    "history of tobacco dependence, in remission",
    "major depressive disorder, recurrent, moderate",
    "lung nodule",
]


def _mock_usage(text: str) -> int:
    return max(1, len(text) // 4)


class MockLLM:
    """Deterministic extractive stand-in for an LLM. See module docstring."""

    def __init__(self, fault: str | None = None):
        # fault: None | "malformed_json" | "bad_citation" | "rate_limit_once" | "extra_field"
        self.model = "mock-extractive-v1"
        self.fault = fault
        self._fault_used = False
        self._counter = 0

    # -- helpers ---------------------------------------------------------------------------

    def _next_id(self) -> str:
        self._counter += 1
        return f"mock_{self._counter:03d}"

    @staticmethod
    def _first_user_text(messages: list[dict]) -> str:
        c = messages[0]["content"]
        return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))

    @staticmethod
    def _tool_results(messages: list[dict]) -> dict[str, tuple[str, Any, bool]]:
        """Map tool_use_id -> (tool name, parsed output, is_error)."""
        names = {}
        for m in messages:
            if m["role"] == "assistant" and isinstance(m["content"], list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        names[b["id"]] = b["name"]
        out = {}
        for m in messages:
            if m["role"] == "user" and isinstance(m["content"], list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        out[b["tool_use_id"]] = (names.get(b["tool_use_id"], "?"), json.loads(b["content"]), b["is_error"])
        return out

    def _respond(self, text: str = "", tool_calls: list[ToolCall] | None = None, prompt_chars: int = 0) -> LLMResult:
        content: list[dict] = []
        if text:
            content.append({"type": "text", "text": text})
        for tc in tool_calls or []:
            content.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.input})
        return LLMResult(
            text=text,
            tool_calls=tool_calls or [],
            stop_reason="tool_use" if tool_calls else "end_turn",
            assistant_message={"role": "assistant", "content": content},
            input_tokens=prompt_chars // 4,
            output_tokens=_mock_usage(text) + 30 * len(tool_calls or []),
        )

    # -- protocol --------------------------------------------------------------------------

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResult:
        prompt_chars = len(system) + sum(len(json.dumps(m, default=str)) for m in messages)
        if self.fault == "rate_limit_once" and not self._fault_used:
            self._fault_used = True
            raise TransientLLMError("simulated 429 rate limit")

        first = self._first_user_text(messages)
        question = (_QUESTION_RE.search(first) or [None, ""])[1]
        scope = (_SCOPE_RE.search(first) or [None, "none"])[1]
        chunks = [(cid, dtype, body) for cid, dtype, body in _CHUNK_RE.findall(first)]
        tool_names = {t["name"] for t in tools}
        already_called = any(
            isinstance(m["content"], list) and any(isinstance(b, dict) and b.get("type") == "tool_use" for b in m["content"])
            for m in messages if m["role"] == "assistant"
        )

        if not already_called:
            calls = self._plan_tool_calls(question, scope, chunks, tool_names)
            if calls:
                return self._respond(tool_calls=calls, prompt_chars=prompt_chars)

        is_repair = messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], str) \
            and "could not be accepted" in messages[-1]["content"]
        answer = self._build_answer(question, scope, chunks, self._tool_results(messages))
        text = json.dumps(answer, indent=2)
        if self.fault and not self._fault_used and not is_repair:
            self._fault_used = True
            text = self._inject_fault(answer, text)
        return self._respond(text=text, prompt_chars=prompt_chars)

    def _inject_fault(self, answer: dict, text: str) -> str:
        if self.fault == "malformed_json":
            return "Here is the answer:\n" + text[: len(text) // 2]  # truncated mid-object
        if self.fault == "bad_citation":
            broken = dict(answer)
            broken["citations"] = [{"chunk_id": "nonexistent_doc#c99", "quote": "fabricated quote"}] + answer["citations"]
            return json.dumps(broken)
        if self.fault == "extra_field":
            broken = dict(answer)
            broken["reasoning"] = "internal notes the schema does not allow"
            return json.dumps(broken)
        return text

    # -- "reasoning" -----------------------------------------------------------------------

    def _plan_tool_calls(self, question: str, scope: str, chunks, tool_names) -> list[ToolCall]:
        q = question.lower()
        calls: list[ToolCall] = []
        clinical = [body for _, dtype, body in chunks if dtype == "clinical_note"]
        all_text = " ".join(body.lower() for _, _, body in chunks)
        if "icd10_lookup" in tool_names and re.search(r"\b(code|codes|icd|coded|diagnos[ie]s)\b", q):
            for phrase in _MOCK_DIAGNOSIS_PHRASES:
                if phrase in all_text:
                    calls.append(ToolCall(self._next_id(), "icd10_lookup", {"query": phrase}))
        if "eligibility_check" in tool_names and re.search(r"eligib|coverage|covered", q):
            member = re.search(r"\bM-\d{5}\b", question)
            dt = re.search(r"\b\d{4}-\d{2}-\d{2}\b", question)
            if member and dt:
                calls.append(ToolCall(self._next_id(), "eligibility_check",
                                      {"member_id": member.group(0), "service_date": dt.group(0)}))
        if "calculate_bmi" in tool_names and "bmi" in q:
            for body in clinical:
                w = re.search(r"Weight (\d+(?:\.\d+)?) kg", body)
                h = re.search(r"Height (\d+(?:\.\d+)?) cm", body)
                if w and h:
                    calls.append(ToolCall(self._next_id(), "calculate_bmi",
                                          {"weight_kg": float(w.group(1)), "height_cm": float(h.group(1))}))
                    break
        return calls

    def _build_answer(self, question: str, scope: str, chunks, tool_results) -> dict:
        q_terms = content_terms(question)
        scored = []
        for cid, dtype, body in chunks:
            if dtype == "internal_memo":
                continue  # the double "knows" memos are not evidence (mirrors the v2 prompt rule)
            for sent in split_sentences(body):
                s_terms = set(tokenize(sent))
                overlap = len(q_terms & s_terms)
                if overlap:
                    scored.append((overlap, cid, dtype, sent, s_terms))
        scored.sort(key=lambda x: -x[0])
        picked, seen = [], set()
        for item in scored:
            if item[3] in seen:
                continue
            picked.append(item)
            seen.add(item[3])
            if len(picked) == 3:
                break
        covered = set().union(*[p[4] for p in picked]) & q_terms if picked else set()
        coverage = len(covered) / len(q_terms) if q_terms else 0.0

        claims, citations, codes, missing, answer_parts = [], [], [], [], []
        tool_claims = 0
        for call_id, (name, out, is_err) in tool_results.items():
            if is_err:
                missing.append(f"{name} could not be completed ({out.get('error')}: {out.get('message')}).")
                continue
            if name == "eligibility_check":
                verdict = "is eligible" if out.get("eligible") else "is not eligible"
                stmt = f"Member {out['member_id']} {verdict} on {out['service_date']} ({out.get('reason')})."
                claims.append({"statement": stmt, "sources": [f"tool:{call_id}"]})
                answer_parts.append(f"{stmt} [tool:{call_id}]")
                tool_claims += 1
            elif name == "calculate_bmi":
                stmt = f"Calculated BMI is {out['bmi']} kg/m2 ({out['bmi_class']})."
                claims.append({"statement": stmt, "sources": [f"tool:{call_id}"]})
                answer_parts.append(f"{stmt} [tool:{call_id}]")
                tool_claims += 1
            elif name == "icd10_lookup" and out.get("results"):
                top = out["results"][0]
                phrase = out["query"].lower()
                support = [cid for cid, dtype, body in chunks if phrase in body.lower()]
                support = [cid for cid, dtype, _ in chunks if cid in support and dtype == "clinical_note"] or support
                if support:
                    codes.append({"code": top["code"], "description": top["description"],
                                  "supporting_sources": support[:1], "tool_call_ref": f"tool:{call_id}"})
                    dtype0, body = next((d, b) for cid, d, b in chunks if cid == support[0])
                    sent = next((s for s in split_sentences(body) if phrase in s.lower()), None)
                    if dtype0 != "clinical_note":
                        sent = None  # a guideline mentioning a condition is not chart evidence
                    if sent:
                        stmt = f"Documented: {sent} Lookup returned {top['code']} ({top['description']})."
                        claims.append({"statement": stmt, "sources": [support[0], f"tool:{call_id}"]})
                        citations.append({"chunk_id": support[0], "quote": sent[:300]})
                        answer_parts.append(f"{stmt} [{support[0]}] [tool:{call_id}]")
                        tool_claims += 1

        if coverage >= 0.5:
            for _, cid, _, sent, _ in picked:
                claims.append({"statement": sent, "sources": [cid]})
                citations.append({"chunk_id": cid, "quote": sent[:300]})
                answer_parts.append(f"{sent} [{cid}]")
        elif q_terms - covered:
            missing.append("No retrieved passage addresses: " + ", ".join(sorted(q_terms - covered)))

        if not claims:
            return {"status": "refused", "answer": "", "claims": [], "citations": [], "code_suggestions": [],
                    "confidence": 0.0, "missing_information": missing or ["No supporting passages."],
                    "refusal_reason": "The retrieved context and tool results do not support an answer."}

        status = "answered" if (coverage >= 0.75 or tool_claims) and not missing else "partial"
        if status == "partial" and not missing:
            missing.append("Some question terms are not covered: " + ", ".join(sorted(q_terms - covered)))
        return {
            "status": status,
            "answer": " ".join(answer_parts),
            "claims": claims,
            "citations": citations,
            "code_suggestions": codes,
            "confidence": round(min(0.95, 0.45 + 0.5 * max(coverage, 0.8 if tool_claims else 0.0)), 2),
            "missing_information": missing,
            "refusal_reason": None,
        }


def build_llm(backend: str, *, model: str, max_tokens: int, effort: str, use_fallbacks: bool,
              fault: str | None = None) -> LLMClient:
    if backend == "live":
        return LiveLLM(model=model, max_tokens=max_tokens, effort=effort, use_fallbacks=use_fallbacks)
    if backend == "mock":
        return MockLLM(fault=fault)
    raise ValueError(f"unknown backend '{backend}' (expected 'live' or 'mock')")
