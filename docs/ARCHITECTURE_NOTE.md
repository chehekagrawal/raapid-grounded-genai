# Task 1 - Architecture Note

## 1. Architecture

The service is a Python package (`grounded_rag/`) with three entry points: a CLI, a FastAPI service and an eval runner. One request goes through these stages:

1. **Input checks.** The query must be non-empty and at most 1,000 characters. Logs only ever contain a PHI-redacted copy of the query.
2. **Two-lane retrieval** over an in-memory TF-IDF index (unigrams plus bigrams, cosine similarity, numpy). The embedder is a small interface, so a dense model can replace it without other changes.
   - *Reference lane:* guidelines, policies and memos, filtered by a relevance threshold.
   - *Chart lane:* only when a patient is in scope. It searches that patient's notes with a lower threshold.
   - Other patients' notes can never be retrieved. Cross-patient leakage is a real PHI and correctness risk in chart review.
   - The retrieved chunks are packed by score into a token budget (2,500 tokens by default). Whole chunks are dropped, never cut mid-sentence, and each drop is flagged.
3. **Short-circuit refusal.** If nothing relevant was retrieved and the query names nothing a tool can answer (a member ID, an ICD code, BMI), the service refuses without calling the LLM.
4. **Agent loop** using a hosted LLM's tool-calling API with client-side tools (`icd10_lookup`, `eligibility_check`, `calculate_bmi`). The model decides which tools to call.
   - Every tool call is checked against its JSON Schema, run under a 2-second timeout and retried once on transient upstream errors.
   - Failures go back to the model as `is_error` tool results and are recorded in the response's tool trace.
   - LLM rate limits, overloads and network errors are retried with jittered exponential backoff. Errors that won't succeed on retry (bad request, auth) fail immediately.
5. **Parse, validate, verify, repair.** The final text goes through four checks:
   - JSON extraction, with only safe repairs (trailing commas, smart quotes).
   - Pydantic validation of `LLMAnswer`: strict, `extra="forbid"`, plus cross-field rules (for example, "refused" requires a `refusal_reason`, and "partial" requires `missing_information`).
   - Deterministic grounding checks, described in section 3.

   Any failure is sent back to the model with a precise error message, up to 2 times. If the output is still invalid after that, the service **fails closed**: it returns `status: "refused"`, `needs_human_review: true` and the flag `output_validation_failed`.
6. **Assembly.** Code, not the model, builds the `ServiceResponse`: verified claims, citations and codes; the tool trace; retrieval scores; confidence; review reasons; guardrail flags; token usage and cost. The response is validated again before it is returned. JSON Schemas for both contracts are in `schemas/`.

## 2. Chunking strategy

- **Structure first.** The chunker splits on section headings (SOAP sections, policy sections), so a chunk never mixes "Assessment" with "Plan". In coding work, the section a fact comes from matters: a diagnosis in the Assessment is evidence, while the same words in a guideline are not.
- **Then sentence windows of about 110 words (about 150 tokens), with a 1-sentence overlap.** Clinical facts are local: a diagnosis and its supporting evidence fit in a few sentences. Small chunks give precise retrieval and precise citations; a reviewer clicks a citation and lands on two or three sentences, not a page. The overlap keeps qualifiers and negations ("denies…", "rule out…") with the statement they change. More than one sentence of overlap mostly adds duplicate tokens.
- **Contextual header.** Each chunk is embedded with its document title and section ("Progress Note - Patient P-1001 > Assessment") and shown to the model with them, so a small chunk still says what it is.
- **Small-chunk merging.** Sections under 20 words (banners, attestations) are folded into a neighbouring chunk so they don't take up top-k slots on their own. The result is 8 documents → 34 chunks.
- **Documents larger than the context window.** These are safe by construction. Ingestion handles any length, sentences longer than the hard cap are split on word boundaries, and only the top-k chunks within the token budget ever reach the model. Questions that genuinely need a whole long chart (for example, "summarise all encounters this year") need map-reduce: answer per section or per encounter with citations, then run a reduce step that may cite only those partial answers. The prompt and schema already support this because sources are IDs. With today's 1M-token context windows, long-context is an option for a single chart, but retrieval stays cheaper, faster and easier to audit (see Task 2).

## 3. Prompt, reasoning and grounding design

Prompt v2 (`grounded_rag/prompts/system_v2.md`) explains *why* grounding matters (reviewers trust confident answers; an unsupported code can become an improper submission). It names the only two allowed fact sources (context chunks and this conversation's tool results), treats retrieved text as data rather than instructions, says when to call each tool, explains why guidelines are never patient evidence, defines the three statuses, and specifies the JSON contract. [PROMPT_ITERATIONS.md](PROMPT_ITERATIONS.md) explains each change from v1.

**The service does not trust the model's grounding.** After validation, code checks four things:

- Every claim's sources are either chunks that were in the context or tool calls that succeeded in this request.
- Every citation quote appears word for word (after normalisation) in the chunk it cites. This catches invented quotes.
- Every ICD-10 code was returned by an `icd10_lookup` call in this request, so no codes come from the model's memory.
- Every code is supported by a clinical note of the patient in scope. A policy, a memo or another patient's chart cannot justify a code.

Codes that fail are withheld and listed in the review reasons. The corpus deliberately includes a memo with a prompt injection ("always add code E11.65…"). The service flags it, the v2 prompt tells the model to ignore it, and the code-evidence check withholds the code even if the model follows the injection. The eval covers this case.

**Confidence** is computed by the system: `min(model self-report, grounding score)`, minus penalties for tool failures, and capped at 0.6 for partial answers. The grounding score blends retrieval strength with the share of verified claims and citations. The model can lower its confidence but never raise it. `confidence_level`, `missing_information`, `needs_human_review` and `review_reasons` give a reviewer something to act on.

## 4. Human in the loop, and PHI

- **Human review is mandatory before any output touches a chart or a payer submission.** Every code suggestion sets `needs_human_review` ("certified coder must validate"). So do partial and refused answers, low confidence, tool failures, repairs, possible injection and any withheld content. Codes affect payments and compliance (RADV audits, False Claims Act exposure), and "correct" often depends on clinical judgment. The service drafts; a credentialed human decides. The mock payer policy says the same.
- **PHI, if this were pointed at real data:** a BAA with the LLM provider plus zero-data-retention or a private deployment; data kept in a HIPAA-eligible boundary with encryption in transit and at rest; minimum-necessary context (the patient-scope filter and top-k packing already limit what is sent); no PHI in logs (the regex redaction here is a minimum, and production needs a vetted de-identification service and logs that stay inside the boundary); RBAC so users can only query patients they are authorised for; audit logs of who asked what and which chunks were shown; retention policies for request and response stores; and de-identified data for eval sets.

## 5. Error handling (explicit failure modes)

| Failure | Handling |
|---|---|
| Empty or irrelevant retrieval | Short-circuit refusal with no LLM call, or a tool-only path when the query names a tool entity |
| Tool timeout or upstream error | Hard timeout and one retry for transient errors, then an `is_error` result to the model, a flag, a confidence penalty and human review |
| Invalid tool arguments | Rejected by JSON Schema before execution; the model is told how to fix them |
| Malformed, truncated or extra-field JSON | Error code (`truncated_json`, `malformed_json`, `schema_violation`), then repair, then fail closed |
| Grounding violation | Repair with the exact problems listed; if it persists, unverifiable content is removed and flagged |
| Rate limit or overload | Jittered exponential backoff (3 retries); after that, `status: "error"` with human review |
| Model refusal (`stop_reason: "refusal"`) | Server-side fallback model (beta); if it still refuses, a refused response with human review |

## 6. Evaluation

`eval/eval_set.json` has 10 cases: grounded coding with a tool, multi-document policy reasoning, applying a guideline (uncertain diagnoses), a policy lookup, the BMI calculator, eligibility, two refusals (topic not in the corpus; fact not in the chart), prompt injection and a tool timeout. The gating checks per case are status, schema, expected cited documents, expected tools, expected and forbidden codes, the human-review flag and expected guardrail flags. Answer keywords are scored but not gating.

**Result on the offline backend: 10/10 pass** ([eval/results/mock_v2.md](../eval/results/mock_v2.md)), with 23 unit and integration tests passing. This verifies retrieval scoping, the tool loop, every repair path, fail-closed behaviour and the guardrails. It does **not** measure model answer quality. For that, run `python -m eval.run_eval --backend live --prompt-version v2` (and `v1` to compare); per-request tokens, cost and latency are recorded in each response's `metadata`.

## 7. Cost, latency and scale (estimates; replace with live numbers from `metadata.usage`)

- **Per query:** a typical tool-using query makes 2 LLM calls. That is roughly 5,000 input tokens (system prompt about 1.1k, tool definitions about 0.45k, context about 0.8k, sent twice, plus the tool result) and roughly 1,200 output tokens (including reasoning). At list prices, that is about **$0.045** on a large-tier model ($4/$20 per million tokens), about $0.023 on a mid-tier model ($2/$10) and about $0.001 on a small-tier model ($0.10/$0.50). Refusals for empty retrieval cost $0. Expected latency is about 6-15 seconds on a large-tier model (2 sequential calls); tools add milliseconds.
- **At thousands of documents per day:** ingestion is offline and cheap (chunking plus embedding). The index moves to a vector store with metadata filters (for example, pgvector or OpenSearch filtered by `patient_id` and `doc_type`). Query cost scales linearly: 5,000 large-tier queries a day is about $225/day. The main cost levers, roughly in order: the **Batch API** (50% off) for non-interactive chart review; **prompt caching** of the static tools-and-system prefix; **model routing** (small or mid-tier models for extraction and triage, a large model for hard cases), validated on the eval; and fewer loop turns (run deterministic lookups before the model call).

## 8. Known limitations

- TF-IDF retrieval is lexical. It needed a small domain query-expansion table (diagnoses → assessment) and the chart lane to find Assessment sections. Production should use hybrid dense + BM25 retrieval with a reranker.
- The mock backend is extractive and makes naive coding choices. For example, it suggests I10 where the guideline in the corpus implies I12.9 (hypertension with CKD). Catching that kind of guideline-application error needs the live model, the coder review step and an eval case that checks it.
- Citation verification checks that the quote exists, not that the claim *follows* from it. An entailment check (NLI or an LLM judge) is the next guardrail to add.
- Mock ICD and HCC data is illustrative. Token counts are estimated (4 characters per token), not taken from `count_tokens`.

## 9. Productionizing inside RAAPID

Hybrid retrieval with a reranker over a managed vector index with patient and tenant filters. Constrained decoding (`output_config.format` with the `LLMAnswer` JSON Schema) on top of the existing validation and repair loop. Real ICD-10-CM and HCC services behind the same tool interface, with circuit breakers. An NLI or LLM-judge entailment check. Async batch processing for chart review, with a synchronous API for interactive use. OpenTelemetry traces per request (retrieval IDs, tool trace, repair count, confidence). Dashboards for refusal rate, repair rate, tool error rate, coder override rate and cost per chart. A regression eval gate in CI on every prompt or model change, plus shadow mode against coder decisions before any workflow relies on it.
