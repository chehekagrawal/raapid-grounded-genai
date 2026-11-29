"""Output contracts.

Two layers:
- `LLMAnswer`  - the JSON object the model must emit. Strict (`extra="forbid"`), with
                 cross-field rules. Anything that fails here goes to the repair loop.
- `ServiceResponse` - what the service returns. Built by code, never by the model: it
                 merges the validated LLMAnswer with retrieval metadata, tool trace,
                 guardrail verdicts and the system-computed confidence/review signal.
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ICD10_RE = re.compile(r"^[A-TV-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")
SOURCE_ID_RE = re.compile(r"^(?:[A-Za-z0-9_.\-]+#c\d+|tool:[A-Za-z0-9_\-]+)$")


# ----------------------------------------------------------------------------- model output


class LLMClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1, max_length=600)
    sources: list[str] = Field(min_length=1, description="chunk ids (doc#cN) or tool call refs (tool:<id>)")

    @field_validator("sources")
    @classmethod
    def _source_format(cls, v: list[str]) -> list[str]:
        bad = [s for s in v if not SOURCE_ID_RE.match(s)]
        if bad:
            raise ValueError(f"invalid source id(s) {bad}; use 'doc_id#cN' or 'tool:<call_id>'")
        return v


class LLMCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(pattern=r"^[A-Za-z0-9_.\-]+#c\d+$")
    quote: str = Field(min_length=3, max_length=500, description="verbatim span copied from the chunk")


class LLMCodeSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    description: str = Field(min_length=1)
    supporting_sources: list[str] = Field(min_length=1)
    tool_call_ref: str = Field(description="tool:<call_id> of the icd10_lookup that returned this code")

    @field_validator("code")
    @classmethod
    def _icd_format(cls, v: str) -> str:
        v = v.strip().upper()
        if not ICD10_RE.match(v):
            raise ValueError(f"'{v}' is not a well-formed ICD-10-CM code")
        return v


class LLMAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "partial", "refused"]
    answer: str = Field(max_length=4000)
    claims: list[LLMClaim] = Field(default_factory=list)
    citations: list[LLMCitation] = Field(default_factory=list)
    code_suggestions: list[LLMCodeSuggestion] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    missing_information: list[str] = Field(default_factory=list)
    refusal_reason: Optional[str] = None

    @model_validator(mode="after")
    def _cross_field_rules(self) -> "LLMAnswer":
        if self.status == "refused":
            if not self.refusal_reason:
                raise ValueError("status 'refused' requires a non-empty refusal_reason")
            if self.code_suggestions:
                raise ValueError("a refused answer must not contain code_suggestions")
        else:
            if not self.claims:
                raise ValueError(f"status '{self.status}' requires at least one claim with sources")
            if not self.answer.strip():
                raise ValueError(f"status '{self.status}' requires a non-empty answer")
            if self.status == "partial" and not self.missing_information:
                raise ValueError("status 'partial' requires missing_information explaining what is missing")
        return self


# ----------------------------------------------------------------------------- service output


class ResponseCitation(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_type: str
    section: str
    quote: str
    verified: bool = Field(description="quote found verbatim (normalised) in the cited chunk")


class ResponseClaim(BaseModel):
    statement: str
    sources: list[str]
    supported: bool


class ResponseCode(BaseModel):
    code: str
    description: str
    hcc_category: Optional[str] = None
    supporting_sources: list[str]
    tool_verified: bool = Field(description="code was returned by an icd10_lookup call in this request")
    evidence_verified: bool = Field(description="supported by a clinical note of the in-scope patient")


class ToolTrace(BaseModel):
    call_id: str
    tool: str
    input: dict
    ok: bool
    error_type: Optional[str] = None
    error: Optional[str] = None
    latency_ms: int
    attempts: int


class RetrievedChunk(BaseModel):
    chunk_id: str
    score: float
    used_in_context: bool


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    llm_calls: int = 0
    est_cost_usd: float = 0.0


class ResponseMetadata(BaseModel):
    request_id: str
    backend: str
    model: str
    prompt_version: str
    latency_ms: int
    repair_attempts: int
    usage: Usage
    retrieval: list[RetrievedChunk]


class ServiceResponse(BaseModel):
    query: str
    patient_id: Optional[str]
    status: Literal["answered", "partial", "refused", "error"]
    answer: str
    claims: list[ResponseClaim]
    citations: list[ResponseCitation]
    code_suggestions: list[ResponseCode]
    tool_calls: list[ToolTrace]
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_level: Literal["high", "medium", "low"]
    missing_information: list[str]
    refusal_reason: Optional[str]
    needs_human_review: bool
    review_reasons: list[str]
    guardrail_flags: list[str]
    metadata: ResponseMetadata
