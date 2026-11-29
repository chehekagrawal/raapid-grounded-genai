# Grounded GenAI Micro-Service (RAAPID take-home)

A small service that answers questions about clinical notes and coding/payer policy documents **only from retrieved source text and tool results**. It cites every claim back to a chunk or a tool call and returns a **schema-validated JSON object** that includes a confidence and human-review signal. When the sources don't support an answer, it refuses or flags the gap instead of guessing.

All documents, patients, members and payer policies are **synthetic**. No real PHI is used.

| Deliverable | Where |
|---|---|
| Task 1 code | `grounded_rag/` (service), `eval/` (eval set and runner), `tests/` |
| Task 1 architecture note (1-2 pages) | [docs/ARCHITECTURE_NOTE.md](docs/ARCHITECTURE_NOTE.md) |
| Prompt versions and v1 → v2 reasoning | [grounded_rag/prompts/](grounded_rag/prompts/), [docs/PROMPT_ITERATIONS.md](docs/PROMPT_ITERATIONS.md) |
| Task 2 written answers | [docs/TASK2_ANSWERS.md](docs/TASK2_ANSWERS.md) |
| Walkthrough video script | [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) |
| Eval results | [eval/results/](eval/results/) |
| Sample end-to-end outputs (answered, refused, injection, timeout, repair) | [examples/](examples/) |
| JSON Schemas (model output and service response) | [schemas/](schemas/) |

## What it does

```
query ─► input checks ─► two-lane retrieval (patient chart + reference docs, thresholded, token-budgeted)
           │ nothing relevant and nothing a tool can answer ─► refuse without calling the LLM ($0)
           ▼
        LLM turn ◄──────────── tool_result (is_error on failure or timeout)
        │ tool_use ─► icd10_lookup / eligibility_check / calculate_bmi (schema-checked, timed out, retried)
        │ final JSON
        ▼
  parse ─► pydantic validation ─► grounding checks (quotes verbatim? sources real? codes came from a lookup + chart?)
        │ fails and repairs left ─► send the exact error back to the model (up to 2 times)
        │ fails and no repairs left ─► fail closed: refused + needs_human_review
        ▼
  system-computed confidence + review reasons ─► ServiceResponse (validated again on the way out)
```

## Quick start

Requires Python 3.10 or newer (developed on 3.14).

```powershell
pip install -r requirements.txt
```

```powershell
python -m unittest discover -s tests -v
```

```powershell
python -m eval.run_eval
```

```powershell
python -m grounded_rag.cli ask "Does patient P-1002 meet the payer's coverage criteria for cardiac rehabilitation?" --patient P-1002 --summary
```

These commands use the **offline mock backend** by default, so they need no API key.

### Live run with a hosted LLM

```powershell
$env:LLM_API_KEY = "<your key>"
```

```powershell
$env:LLM_MODEL = "<model id>"
```

```powershell
python -m grounded_rag.cli ask "What diagnoses were documented for patient P-1001, and which ICD-10 codes apply?" --patient P-1001 --backend live
```

```powershell
python -m eval.run_eval --backend live --prompt-version v2
```

```powershell
python -m eval.run_eval --backend live --prompt-version v1
```

Reasoning effort defaults to `medium` (`LLM_EFFORT`). Set `LLM_PRICE_IN_PER_MTOK` and `LLM_PRICE_OUT_PER_MTOK` to the model's list prices so cost estimates are right. Server-side refusal fallbacks (a beta feature) are on by default. If your API gateway rejects beta headers, set `LLM_USE_FALLBACKS=0`.

### HTTP API

```powershell
uvicorn grounded_rag.service:app --port 8000
```

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/query -ContentType "application/json" -Body '{"query": "Is an audio-only telehealth visit acceptable for risk adjustment submission?"}'
```

The API also serves `GET /healthz` and `GET /v1/schema`. If you set `SERVICE_API_KEY`, every request must send it in the `X-API-Key` header.

### Demo the failure paths

| Command | What it shows |
|---|---|
| `python -m grounded_rag.cli ask "What is the recommended insulin dosing for a pediatric patient with type 1 diabetes?" --summary` | Refusal: nothing in the corpus supports an answer |
| `python -m grounded_rag.cli ask "Which diabetes codes should be submitted for patient P-1001, including any hyperglycemia code?" --patient P-1001 --summary` | Prompt injection in a memo is flagged, and the injected code E11.65 is withheld |
| `python -m grounded_rag.cli ask "Is member M-99999 eligible for coverage on 2026-03-14?" --summary` | Tool timeout: the answer is flagged and sent for human review |
| `python -m grounded_rag.cli -v ask "Is an audio-only telehealth visit acceptable for risk adjustment submission?" --fault malformed_json --summary` | Truncated JSON is caught, repaired and logged |
| `... --fault bad_citation`, `--fault extra_field`, `--fault rate_limit_once` | Grounding-violation repair, schema-violation repair, and rate-limit backoff |
| `python -m grounded_rag.cli chunks --verbose` | How the corpus is chunked |

## About the mock backend (please read)

`MockLLM` in `grounded_rag/llm.py` is a deterministic **test double**. It speaks the same protocol as the live model: it emits `tool_use` blocks, receives `tool_result`s and returns JSON. Its answers come from simple sentence extraction. It exists so the whole pipeline (retrieval, tool loop, parsing, repair, guardrails, eval) can be run, tested and failure-injected with no API key. **Eval results from the mock backend verify the plumbing and guardrails, not answer quality.** Real answer quality, and the v1 versus v2 prompt comparison, come from `--backend live`.

## Repository layout

```
grounded_rag/
  config.py        settings from environment variables, price table
  text.py          tokenizer, stemmer, sentence splitter
  chunking.py      section-aware chunking with overlap, small-chunk merging
  vectorstore.py   TF-IDF embedder (pluggable), in-memory store, patient scope filter, token-budget packing
  tools.py         icd10_lookup / eligibility_check / calculate_bmi with schema checks, timeout and retry
  schema.py        LLMAnswer (model contract) and ServiceResponse (service contract)
  parsing.py       JSON extraction, safe repairs, error taxonomy
  guardrails.py    citation, source and code verification; injection scan; PHI redaction; confidence
  llm.py           LiveLLM (hosted LLM with tool calling) and MockLLM (offline test double)
  agent.py         orchestration: retrieval, tool loop, repair loop, fail-closed handling, assembly
  prompts/         system_v1.md, system_v2.md, repair.md
  cli.py, service.py
data/corpus/       8 synthetic documents (3 clinical notes, 2 coding guidelines, 2 payer policies, 1 memo with an injection)
data/mock_apis/    mock ICD-10 table and eligibility roster
eval/              eval_set.json (10 cases), run_eval.py, results/
tests/             23 unit and integration tests (standard-library unittest)
```
