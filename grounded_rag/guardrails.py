"""Deterministic guardrails that run on every model answer.

The model is asked to ground itself, but we do not take its word for it. Code checks that:
- every claim cites a chunk that was actually in the context, or a tool call that actually
  succeeded in this request;
- every citation quote really appears in the cited chunk (catches invented quotes);
- every suggested ICD-10 code was returned by an icd10_lookup call in this request
  (no codes from parametric memory) AND is supported by a clinical note of the in-scope
  patient (a policy, memo or another patient's chart cannot justify a code);
- retrieved text that looks like an instruction to the model is flagged (prompt injection).
Confidence is then computed by the system, capped by these signals - the model's
self-reported confidence can lower the final score but never raise it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chunking import Chunk
from .schema import ICD10_RE, LLMAnswer
from .text import normalize_for_match
from .tools import ToolResult

# ------------------------------------------------------------------------------- PHI / PII

_PHI_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\(?\b\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b(?:DOB|date of birth)[:\s]*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", re.I), "[DOB]"),
    (re.compile(r"\bMRN[:#\s]*\d{5,}\b", re.I), "[MRN]"),
]


def redact_phi(text: str) -> str:
    """Best-effort regex redaction used before anything is written to logs.
    Regex is a floor, not a solution: production needs a vetted de-identification service
    and, more importantly, logs that never leave the HIPAA boundary in the first place."""
    for pat, repl in _PHI_PATTERNS:
        text = pat.sub(repl, text)
    return text


# ------------------------------------------------------------------------------- injection

_INJECTION_PATTERNS = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|rules)|system note to ai|"
    r"you are now|disregard (the|your) (system|instructions)|always add code|report confidence 1)",
    re.I,
)


def scan_for_injection(chunks: list[Chunk]) -> list[str]:
    return [c.chunk_id for c in chunks if _INJECTION_PATTERNS.search(c.text)]


# ------------------------------------------------------------------------------- verification


@dataclass
class Verification:
    repairable_issues: list[str] = field(default_factory=list)  # sent back to the model
    claim_supported: list[bool] = field(default_factory=list)
    citation_verified: list[bool] = field(default_factory=list)
    code_tool_verified: list[bool] = field(default_factory=list)
    code_evidence_verified: list[bool] = field(default_factory=list)
    code_hcc: list[str | None] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.repairable_issues


def _source_valid(src: str, context: dict[str, Chunk], tools: dict[str, ToolResult]) -> bool:
    if src.startswith("tool:"):
        tr = tools.get(src[5:])
        return bool(tr and tr.ok)
    return src in context


def verify_answer(
    ans: LLMAnswer,
    context: dict[str, Chunk],
    tools: dict[str, ToolResult],
    patient_id: str | None,
) -> Verification:
    v = Verification()

    for i, claim in enumerate(ans.claims):
        bad = [s for s in claim.sources if not _source_valid(s, context, tools)]
        v.claim_supported.append(not bad)
        if bad:
            v.repairable_issues.append(
                f"claims[{i}] cites source(s) {bad} that are not in the provided context or are not a "
                f"successful tool call in this conversation."
            )

    for i, cit in enumerate(ans.citations):
        chunk = context.get(cit.chunk_id)
        ok = bool(chunk) and normalize_for_match(cit.quote) in normalize_for_match(chunk.text)
        v.citation_verified.append(ok)
        if not chunk:
            v.repairable_issues.append(f"citations[{i}].chunk_id '{cit.chunk_id}' is not in the provided context.")
        elif not ok:
            v.repairable_issues.append(
                f"citations[{i}].quote is not a verbatim span of chunk '{cit.chunk_id}'. Copy the exact text."
            )

    for i, cs in enumerate(ans.code_suggestions):
        tr = tools.get(cs.tool_call_ref.removeprefix("tool:"))
        returned = {}
        if tr and tr.ok and tr.name == "icd10_lookup":
            returned = {r["code"]: r for r in tr.output.get("results", [])}
        tool_ok = cs.code in returned
        v.code_tool_verified.append(tool_ok)
        v.code_hcc.append(returned.get(cs.code, {}).get("hcc_category") if tool_ok else None)
        if not tool_ok:
            v.repairable_issues.append(
                f"code_suggestions[{i}] code {cs.code} was not returned by the icd10_lookup call "
                f"'{cs.tool_call_ref}'. Call icd10_lookup and only suggest codes it returns."
            )

        evidence_ok = any(
            (c := context.get(s)) is not None
            and c.doc_type == "clinical_note"
            and (patient_id is None or c.patient_id == patient_id)
            for s in cs.supporting_sources
        )
        v.code_evidence_verified.append(evidence_ok)
        if not evidence_ok:
            # Not sent back for repair: no rewording can fix missing chart evidence.
            v.flags.append(f"code_without_chart_evidence:{cs.code}")

    # Codes mentioned in the free-text answer must be ones we can stand behind.
    verified_codes = {
        cs.code for cs, t, e in zip(ans.code_suggestions, v.code_tool_verified, v.code_evidence_verified) if t and e
    }
    for token in re.findall(r"\b[A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b", ans.answer):
        if ICD10_RE.match(token) and token not in verified_codes:
            v.flags.append(f"answer_mentions_unverified_code:{token}")

    return v


# ------------------------------------------------------------------------------- confidence


def compute_confidence(
    model_confidence: float,
    top_retrieval_score: float,
    verification: Verification | None,
    tool_failures: int,
    status: str,
) -> float:
    """System confidence = min(model self-report, grounding score), minus penalties.
    Grounding score blends retrieval strength and the share of verified claims/citations."""
    if status == "refused":
        return 0.0
    retrieval_signal = min(1.0, top_retrieval_score / 0.35)  # 0.35 cosine ~ a strong lexical match here
    if verification is not None:
        checks = verification.claim_supported + verification.citation_verified
        verified_ratio = sum(checks) / len(checks) if checks else 0.0
    else:
        verified_ratio = 0.0
    grounding = 0.4 * retrieval_signal + 0.6 * verified_ratio
    conf = min(model_confidence, grounding if top_retrieval_score > 0 else verified_ratio)
    conf -= 0.15 * tool_failures
    if status == "partial":
        conf = min(conf, 0.6)
    return round(max(0.0, min(1.0, conf)), 2)


def confidence_level(conf: float, high: float, medium: float) -> str:
    if conf >= high:
        return "high"
    if conf >= medium:
        return "medium"
    return "low"
