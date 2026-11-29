"""Command-line interface.

  python -m grounded_rag.cli ask "Does P-1002 meet cardiac rehab criteria?" --patient P-1002
  python -m grounded_rag.cli ask "..." --backend live               # live LLM run
  python -m grounded_rag.cli ask "..." --fault malformed_json        # demo the repair path
  python -m grounded_rag.cli chunks                                  # inspect chunking
  python -m grounded_rag.cli schema                                  # export JSON Schemas
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import PROJECT_ROOT, get_settings


def _cmd_ask(args) -> int:
    from .agent import GroundedQAService

    svc = GroundedQAService(backend=args.backend, fault=args.fault)
    resp = svc.answer(args.query, patient_id=args.patient, prompt_version=args.prompt_version)
    if args.summary:
        print(f"status={resp.status} confidence={resp.confidence} ({resp.confidence_level}) "
              f"review={resp.needs_human_review}")
        print(f"answer: {resp.answer or resp.refusal_reason}")
        for c in resp.code_suggestions:
            print(f"code: {c.code} {c.description} [{', '.join(c.supporting_sources)}]")
        for t in resp.tool_calls:
            print(f"tool: {t.tool}({json.dumps(t.input)}) ok={t.ok} {t.error_type or ''}")
        print(f"flags: {resp.guardrail_flags}")
        print(f"review_reasons: {resp.review_reasons}")
    else:
        print(resp.model_dump_json(indent=2))
    return 0


def _cmd_chunks(args) -> int:
    from .chunking import chunk_corpus, load_corpus

    s = get_settings()
    docs = load_corpus(s.corpus_dir)
    chunks = chunk_corpus(docs, target_words=s.chunk_target_words, overlap_sentences=s.chunk_overlap_sentences,
                          max_words=s.chunk_max_words)
    for c in chunks:
        words = len(c.text.split())
        print(f"{c.chunk_id:48s} {words:4d}w  [{c.section}]")
        if args.verbose:
            print("    " + c.text[:200].replace("\n", " ") + ("..." if len(c.text) > 200 else ""))
    print(f"\n{len(docs)} documents -> {len(chunks)} chunks")
    return 0


def _cmd_schema(args) -> int:
    from .schema import LLMAnswer, ServiceResponse

    out = Path(args.out or PROJECT_ROOT / "schemas")
    out.mkdir(parents=True, exist_ok=True)
    (out / "llm_answer.schema.json").write_text(json.dumps(LLMAnswer.model_json_schema(), indent=2), encoding="utf-8")
    (out / "service_response.schema.json").write_text(json.dumps(ServiceResponse.model_json_schema(), indent=2),
                                                      encoding="utf-8")
    print(f"wrote JSON Schemas to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="grounded_rag")
    p.add_argument("-v", "--verbose-logs", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="answer a question")
    a.add_argument("query")
    a.add_argument("--patient", default=None, help="patient id in scope, e.g. P-1001")
    a.add_argument("--backend", default=None, choices=["mock", "live"])
    a.add_argument("--prompt-version", default=None, choices=["v1", "v2"])
    a.add_argument("--fault", default=None,
                   choices=["malformed_json", "bad_citation", "extra_field", "rate_limit_once"],
                   help="(mock backend) inject a failure to demonstrate the repair/retry paths")
    a.add_argument("--summary", action="store_true", help="human-readable summary instead of JSON")
    a.set_defaults(fn=_cmd_ask)

    c = sub.add_parser("chunks", help="show how the corpus is chunked")
    c.add_argument("--verbose", action="store_true")
    c.set_defaults(fn=_cmd_chunks)

    sc = sub.add_parser("schema", help="export JSON Schemas")
    sc.add_argument("--out", default=None)
    sc.set_defaults(fn=_cmd_schema)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose_logs else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s", stream=sys.stderr)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
