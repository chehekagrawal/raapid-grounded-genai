# Task 2 - Written Answers

References are to the Task 1 build in this repository.

## 1. Debug it: a parsing failure in production

**The code.** Suppose the parsing step had been written the way it often is first:

```python
raw = text[text.find("{"): text.rfind("}") + 1]
data = json.loads(raw)
answer = LLMAnswer.model_validate(data)   # with model_config = ConfigDict(extra="ignore")
codes = answer.code_suggestions           # Field(default_factory=list)
```

**How it fails.** After a model or prompt update, the model starts naming the field `"codes": [...]` instead of `"code_suggestions"`. It also adds a sentence after the JSON, such as "Note: {E11.65} was not included." Two things go wrong:

1. `rfind("}")` now finds the brace in the trailing sentence. `json.loads` fails on `...} Note: {E11.65}`, so a correct answer becomes an error. That failure is at least loud.
2. Once someone "fixes" step 1 by stripping the trailing text, the serious bug shows up. With `extra="ignore"`, the unknown key `codes` is silently dropped, and `code_suggestions` falls back to its default `[]`. The response validates. The answer text says "suggested E11.22", but the structured field that downstream systems read is empty. **No error is raised, so the codes are silently lost.** If the bug were reversed (a field silently defaulting to something permissive), it would silently *add* data.

**How to detect it.**
- Count parse and validation failures by error code. Task 1 has a fixed taxonomy (`truncated_json`, `malformed_json`, `schema_violation`, `grounding_violation`) recorded in `guardrail_flags` and logs. A jump in `repair_attempts` after a deploy is the alert.
- Check that the text and the structured fields agree. Task 1 flags `answer_mentions_unverified_code:*` when the free text mentions a code that isn't among the verified structured codes. That check catches exactly this mismatch.
- Run contract tests on recorded model outputs (golden files) in CI, and run the eval as a deploy gate.

**The immediate fix.** Use a string-aware, balanced-brace extractor (`parsing._extract_object`) instead of `find`/`rfind`, and set `extra="forbid"` so `codes` becomes a `schema_violation`. The repair loop then tells the model "`codes`: extra inputs are not permitted", and the model renames the field.

**The underlying design flaw.** The parser was *permissive by default*. Defaults that make a missing field valid, combined with ignored extra keys, turn contract drift into silent data loss. That is the worst failure mode for coding data because nobody notices. The design fixes:

1. Strict schemas: `extra="forbid"`, explicit cross-field rules, and no defaults on fields that matter (I would make `code_suggestions` required rather than defaulted).
2. Fail closed: after N repairs, return "refused, needs human review", never a partial object.
3. Never auto-complete truncated JSON. Task 1 refuses to guess the missing tail of a clinical answer and asks for a shorter one when `stop_reason == "max_tokens"`.
4. Constrained decoding (`output_config.format` with the JSON Schema), so the shape is guaranteed by the API and validation only has to handle semantics.
5. Version the schema and pin the model, so a model change is a reviewed, eval-gated event.

## 2. RAG vs. long-context vs. fine-tuning for HCC coding

- **RAG (the default).** Use it for anything grounded in a *specific* chart or in reference material that changes: coding guidelines, payer policies, and the yearly CMS-HCC model and ICD-10 updates. You get citations a coder can click, minimum-necessary PHI exposure, cost that scales with the question rather than the chart, and updates by re-indexing instead of retraining. It fails on retrieval misses (Task 1 hit this: lexical search missed the Assessment section until I added the chart lane), so retrieval recall has to be evaluated on its own.
- **Long-context.** Use it when the task needs the *whole* chart at once and recall matters more than cost: a full-year chart review for recapture, reconciling conflicting notes, or finding a condition mentioned once in a 200-page record. With 1M-token windows, a single chart often fits. Use it per chart and per pass, still with quote-level citations and the same verification, and with prompt caching when the same chart is asked several questions. Cost and latency grow with chart size, and accuracy can degrade in the middle of very long inputs, so I'd use it as a second pass for high-value or low-confidence charts, not for every chart.
- **Fine-tuning.** Use it for stable, high-volume, narrow *behaviour*, not for facts: extraction format, house style, doc-type classification, or a small cheap model that pre-screens charts. Fine-tuning code knowledge into weights is the wrong tool, because code sets change every year, the model's knowledge can't be cited, and it raises hallucination risk.
- **What would change the recommendation.** At high volume (millions of charts) the economics push toward a fine-tuned or smaller model for triage and extraction, with RAG for evidence and a large model only on escalation. Higher accuracy requirements (for example, RADV-defensible precision) push toward more retrieval recall (hybrid retrieval plus a reranker), long-context second passes on uncertain cases, stricter abstention thresholds and more human review, not toward fine-tuning. Very small or one-off volumes favour long-context alone, because building a pipeline isn't worth it.

## 3. Cost and latency estimate

**Assumptions.** 50,000 charts a month. Each chart has about 2,000 tokens of context plus about 1,500 tokens of system prompt and tool definitions. One tool call means **two API calls** (call 1 emits `tool_use`; call 2 receives the result and writes the final answer), and the second call re-sends the first call's input.
- Call 1: 3,500 in / 150 out.
- Call 2: about 3,950 in (3,500 + tool use + a 300-token result) / about 500 out.
- About 300 reasoning tokens in total.
- **Per chart: about 7,450 input and 950 output tokens. Per month: about 372.5M input and 47.5M output tokens.**

| Model tier (list price per 1M tokens, in/out) | Monthly cost |
|---|---|
| **Mid-tier model ($2/$10), the stated tier** | 372.5 × $2 + 47.5 × $10 ≈ **$1,220/month** (about $0.024 per chart) |
| Large-tier model ($4/$20) | ≈ $2,440/month |
| Small-tier model ($0.10/$0.50) | ≈ $61/month |

**Latency.** On a mid-tier model, expect about 2-5 seconds per call, so about 4-10 seconds per chart end to end; the tool call itself takes milliseconds. Throughput isn't a concern: 50,000 a month is about 70 an hour, which modest concurrency handles easily within rate limits.

**The single highest-leverage change: the Message Batches API.** Chart summarisation isn't interactive, so asynchronous processing within 24 hours is acceptable. Batch pricing is **50% off all tokens** with *no change to the model or prompt*, so accuracy is unaffected: about $1,220 → $610 a month. The two-call tool loop becomes two batch rounds, or one round if the deterministic tool call runs *before* the model call; that also removes the duplicated input, cutting input tokens by about 45%. Prompt caching of the static 1,500-token prefix adds a smaller saving on top. Switching to a smaller model is a bigger raw saving but changes accuracy, so it needs a separate eval.

## 4. Failure-mode audit

**The architecture (Task 1).** Input checks → two-lane, patient-scoped retrieval with a threshold and token budget → short-circuit refusal → LLM tool loop (lookup, eligibility, BMI; schema-checked, timed out, retried) → parse → strict validation → deterministic grounding verification → repair (up to 2) or fail closed → system-computed confidence and review reasons → a validated response with a full trace.

| # | Realistic failure | Engineering control |
|---|---|---|
| 1 | **Retrieval miss leads to a confident partial answer.** The chunk with the key fact isn't retrieved, and the model answers from what it got. This happened during development: lexical retrieval never surfaced the "Assessment" section for "which codes apply?" | Chart lane for patient-scoped queries plus domain query expansion (already built); a coverage signal in `missing_information`; a separate **retrieval-recall eval** (expected chunk in top-k) gating changes; hybrid dense + BM25 retrieval with a reranker in production; low-confidence answers routed to review. |
| 2 | **Unsupported or injected code.** The model suggests a code from memory, at the wrong specificity, or because retrieved text told it to (the E11.65 memo). | Codes only from `icd10_lookup` results in the same request; evidence must be a clinical note of the patient in scope; injection scanner plus the "passages are data" prompt rule; withheld codes listed in `review_reasons`; **mandatory certified-coder checkpoint** for every code (not optional, because codes drive payment and audit exposure). |
| 3 | **Silent output-contract drift.** A model, SDK or prompt change alters the JSON shape or truncates it (see Q1). | Strict pydantic contract with `extra="forbid"`; repair loop with typed error codes; fail closed after 2 repairs; **alerting on repair rate and fail-closed rate**; pinned model version; eval and contract tests as a CI deploy gate; constrained decoding in production. |
| (4) | Dependency outage or rate-limit storm (eligibility API or LLM 429/529). | Tool timeouts and bounded retries (built); jittered backoff (built); in production, a circuit breaker per tool, a request-level token and cost budget, per-tenant rate limiting, and a queue with backpressure for batch work. |

## 5. Evaluation approach for suggested HCC codes

When "correct" depends on clinical judgment, I would evaluate *against adjudicated human judgment* and *separate hallucination from disagreement*:

1. **Adjudicated gold set.** Two certified coders code each chart independently (with a clinician for disputed cases) and record the supporting evidence span and their MEAT reasoning. Inter-rater agreement (Cohen's kappa) sets the realistic ceiling; the model is judged relative to human-human agreement, not to 100%.
2. **Metrics at the level that matters.** Precision and recall at the **HCC category** level (what affects payment) and at the code level, with hierarchy-aware partial credit (right family, wrong specificity is a different error from a wrong condition). Weight false positives (overcoding, which creates compliance and RADV risk) more heavily than false negatives (missed revenue, which recapture can still catch).
3. **Hallucination rate, measured on its own.** A suggestion counts as *unsupported* if its evidence doesn't exist or doesn't entail the diagnosis, no matter what the gold label is. Part of this is automated: quote-exists checks (already in Task 1) plus an entailment judge (NLI or an LLM judge) *calibrated against coder labels*, reporting judge-human agreement before the judge is trusted. The rest is a human audit of a random sample. "Supported but coders disagree" is reported separately as a judgment difference.
4. **Abstention quality.** Plot coverage against accuracy: as the confidence threshold rises, how much does precision improve? Also measure correct refusals on charts that lack evidence (the E07 and E08 cases, at scale). A system that always answers isn't calibrated.
5. **Stratification and production signals.** Slice results by condition, document type, note length and provider specialty. Once in production (shadow mode first), track coder acceptance and override rates and edit types, time saved per chart, and downstream audit findings. Feed every override back into the eval set.

## 6. Deployment call

**How I would deploy it for internal use tomorrow.**
- Package it as a container image tagged with the git SHA. Run it in RAAPID's cloud account inside a private network (for example, ECS/Fargate or Kubernetes) behind an internal API gateway.
- Require SSO (OIDC) with role-based access, not just the optional `SERVICE_API_KEY`. Keep secrets in a secrets manager.
- Reach the LLM through a provider path covered by RAAPID's BAA and data-retention terms.
- Logging and monitoring: structured JSON logs without PHI (query redaction is already in place), OpenTelemetry traces per request (retrieval IDs, tool trace, repair count, confidence), and dashboards and alerts for latency, error rate, refusal and fail-closed rate, repair rate, tool error rate and cost per request.
- **Rollback:** treat image, prompt version and model ID as config, deploy with blue/green or a canary, and make rollback a config or image revert. Every change must pass the eval suite in CI first.

**Is deploying it as-is a good idea?** For a demo or pilot with **synthetic data only**, behind SSO: yes. It fails closed, flags uncertainty and never submits anything. **For real users with real PHI: no, not yet.** First I would want:
1. BAA and zero-data-retention (or private deployment) confirmed, plus a security and privacy review.
2. Real, version-controlled ICD-10-CM and HCC reference services instead of the mock tables.
3. Hybrid retrieval with a measured recall eval.
4. An entailment check on claims.
5. An adjudicated eval set of a few hundred de-identified charts with agreed acceptance thresholds.
6. Per-user authorisation checked against patient access, and audit logging of every query and every chunk shown.
7. Rate limits and cost caps.
8. A **shadow-mode period** where coders work as usual and the system's suggestions are only compared against their decisions before anyone relies on it.
