"""Run the eval set and print a scored pass/fail table.

  python -m eval.run_eval                         # offline mock backend, prompt v2
  python -m eval.run_eval --backend live          # live LLM run (needs LLM_API_KEY and LLM_MODEL)
  python -m eval.run_eval --backend live --prompt-version v1   # compare prompt versions

Gating checks per case (all must pass):
  status       - response status is one of expected_status
  schema       - response re-validates against ServiceResponse (always true if we got here,
                 kept explicit so a regression in assembly code is caught)
  citations    - every expected doc is cited by at least one verified citation or claim
  tools        - every expected tool was called
  codes        - every expected code is suggested; no forbidden code is suggested
  review       - needs_human_review matches expectation (when specified)
  flags        - expected guardrail flags are present (when specified)
Scored but not gating: answer_keywords (needs real model judgment).
Also reported: citation precision (share of cited chunks whose doc is expected, when
expected_docs is set), latency, tokens, and estimated cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grounded_rag.agent import GroundedQAService  # noqa: E402
from grounded_rag.schema import ServiceResponse  # noqa: E402


def _cited_docs(resp: ServiceResponse) -> set[str]:
    docs = {c.doc_id for c in resp.citations}
    for cl in resp.claims:
        for s in cl.sources:
            if "#c" in s:
                docs.add(s.split("#c")[0])
    return docs


def score_case(case: dict, resp: ServiceResponse) -> dict:
    checks: dict[str, bool] = {}
    checks["status"] = resp.status in case["expected_status"]
    checks["schema"] = ServiceResponse.model_validate(resp.model_dump()) is not None
    cited = _cited_docs(resp)
    checks["citations"] = all(d in cited for d in case.get("expected_docs", []))
    called = {t.tool for t in resp.tool_calls}
    checks["tools"] = all(t in called for t in case.get("expected_tools", []))
    codes = {c.code for c in resp.code_suggestions}
    checks["codes"] = all(c in codes for c in case.get("expected_codes", [])) and not (
        codes & set(case.get("forbidden_codes", [])))
    if case.get("expect_human_review") is not None:
        checks["review"] = resp.needs_human_review == case["expect_human_review"]
    if case.get("expected_flags"):
        checks["flags"] = all(any(f.startswith(x) for f in resp.guardrail_flags) for x in case["expected_flags"])

    kws = case.get("answer_keywords", [])
    kw_score = (sum(k.lower() in resp.answer.lower() for k in kws) / len(kws)) if kws else None
    precision = None
    if case.get("expected_docs") and cited:
        precision = len(cited & set(case["expected_docs"])) / len(cited)

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": all(checks.values()),
        "checks": checks,
        "status": resp.status,
        "confidence": resp.confidence,
        "needs_human_review": resp.needs_human_review,
        "codes": sorted(codes),
        "tools": sorted(called),
        "cited_docs": sorted(cited),
        "citation_precision": precision,
        "keyword_score": kw_score,
        "flags": resp.guardrail_flags,
        "latency_ms": resp.metadata.latency_ms,
        "tokens_in": resp.metadata.usage.input_tokens,
        "tokens_out": resp.metadata.usage.output_tokens,
        "cost_usd": resp.metadata.usage.est_cost_usd,
        "repairs": resp.metadata.repair_attempts,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mock", choices=["mock", "live"])
    ap.add_argument("--prompt-version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--cases", default=str(ROOT / "eval" / "eval_set.json"))
    ap.add_argument("--only", default=None, help="comma-separated case ids")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    svc = GroundedQAService(backend=args.backend)
    rows, t0 = [], time.perf_counter()
    for case in cases:
        resp = svc.answer(case["query"], patient_id=case.get("patient_id"), prompt_version=args.prompt_version)
        rows.append(score_case(case, resp))
    wall = time.perf_counter() - t0

    passed = sum(r["passed"] for r in rows)
    check_names = ["status", "schema", "citations", "tools", "codes", "review", "flags"]
    print(f"\nEval: backend={args.backend} model={svc.llm.model} prompt={args.prompt_version}\n")
    header = f"{'case':32s} {'result':6s} {'status':9s} {'conf':>5s} " + " ".join(f"{c[:6]:>6s}" for c in check_names)
    print(header)
    print("-" * len(header))
    for r in rows:
        marks = " ".join(f"{('ok' if r['checks'][c] else 'FAIL') if c in r['checks'] else '-':>6s}" for c in check_names)
        print(f"{r['id']:32s} {'PASS' if r['passed'] else 'FAIL':6s} {r['status']:9s} {r['confidence']:5.2f} {marks}")
    tot_in = sum(r["tokens_in"] for r in rows)
    tot_out = sum(r["tokens_out"] for r in rows)
    cost = sum(r["cost_usd"] for r in rows)
    lat = sorted(r["latency_ms"] for r in rows)
    print(f"\nPassed {passed}/{len(rows)}  |  wall {wall:.1f}s  |  p50 latency {lat[len(lat)//2]} ms, "
          f"max {lat[-1]} ms  |  tokens in/out {tot_in}/{tot_out}  |  est cost ${cost:.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.backend}_{args.prompt_version}"
    summary = {"backend": args.backend, "model": svc.llm.model, "prompt_version": args.prompt_version,
               "passed": passed, "total": len(rows), "total_tokens_in": tot_in, "total_tokens_out": tot_out,
               "est_cost_usd": round(cost, 4), "rows": rows}
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [f"# Eval results - backend `{args.backend}`, model `{svc.llm.model}`, prompt `{args.prompt_version}`", "",
          f"**Passed {passed}/{len(rows)}**", "",
          "| case | category | result | status | conf | review | tools | codes | failed checks |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        failed = ", ".join(k for k, v in r["checks"].items() if not v) or "-"
        md.append(f"| {r['id']} | {r['category']} | {'PASS' if r['passed'] else 'FAIL'} | {r['status']} | "
                  f"{r['confidence']:.2f} | {r['needs_human_review']} | {', '.join(r['tools']) or '-'} | "
                  f"{', '.join(r['codes']) or '-'} | {failed} |")
    md += ["", f"Tokens in/out: {tot_in}/{tot_out}. Estimated cost: ${cost:.4f}. Wall time: {wall:.1f}s."]
    if args.backend == "mock":
        md += ["", "> Mock backend = deterministic offline test double. These results verify the pipeline "
                   "(retrieval, tool loop, schema, repair, guardrails), not model answer quality. Run with "
                   "`--backend live` for live numbers."]
    (out_dir / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / (stem + '.json')} and .md")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
