"""Unit + integration tests. Standard library unittest (also runs under pytest).

  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("LLM_BACKOFF_BASE_S", "0.01")

from grounded_rag.agent import GroundedQAService  # noqa: E402
from grounded_rag.chunking import Document, chunk_document  # noqa: E402
from grounded_rag.config import get_settings  # noqa: E402
from grounded_rag.guardrails import redact_phi, verify_answer  # noqa: E402
from grounded_rag.llm import LIVE_SDK_MODULE, LiveLLM, LLMResult, MockLLM, TransientLLMError  # noqa: E402
from grounded_rag.parsing import ParseFailure, parse_and_validate, parse_llm_json  # noqa: E402
from grounded_rag.schema import LLMAnswer  # noqa: E402
from grounded_rag.tools import ToolRegistry  # noqa: E402

VALID = {
    "status": "answered",
    "answer": "Audio-only visits are not acceptable [policy_payer_risk_adjustment#c1].",
    "claims": [{"statement": "Audio-only visits are not acceptable.", "sources": ["policy_payer_risk_adjustment#c1"]}],
    "citations": [{"chunk_id": "policy_payer_risk_adjustment#c1",
                   "quote": "Audio-only telehealth visits are not acceptable for risk adjustment submission"}],
    "code_suggestions": [],
    "confidence": 0.9,
    "missing_information": [],
    "refusal_reason": None,
}


class TestChunking(unittest.TestCase):
    def test_sections_are_not_mixed_and_overlap_is_kept(self):
        long_section = " ".join(f"Sentence number {i} has several words in it." for i in range(40))
        doc = Document("d1", "Doc", "clinical_note", f"## A\n{long_section}\n## B\nShort section text here that is long enough to stand alone as a chunk of its own words.")
        chunks = chunk_document(doc, target_words=50, overlap_sentences=1, max_words=120, min_words=5)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all("A" == c.section or "B" == c.section for c in chunks))
        a = [c for c in chunks if c.section == "A"]
        last_sentence_of_first = a[0].text.split(". ")[-1]
        self.assertIn(last_sentence_of_first.rstrip("."), a[1].text)  # 1-sentence overlap
        self.assertTrue(all(len(c.text.split()) <= 120 for c in chunks))

    def test_oversized_sentence_is_hard_split(self):
        doc = Document("d2", "Doc", "policy", "## S\n" + "word " * 500)
        chunks = chunk_document(doc, target_words=100, max_words=150, min_words=0)
        self.assertTrue(all(len(c.text.split()) <= 150 for c in chunks))


class TestParsing(unittest.TestCase):
    def test_valid_with_fences_and_prose(self):
        text = "Sure, here it is:\n```json\n" + json.dumps(VALID) + "\n```"
        self.assertEqual(parse_and_validate(text).status, "answered")

    def test_truncated(self):
        with self.assertRaises(ParseFailure) as cm:
            parse_llm_json(json.dumps(VALID)[:80])
        self.assertEqual(cm.exception.code, "truncated_json")

    def test_trailing_comma_repaired(self):
        self.assertEqual(parse_llm_json('{"a": [1, 2,],}'), {"a": [1, 2]})

    def test_extra_field_rejected(self):
        bad = dict(VALID, reasoning="hidden")
        with self.assertRaises(ParseFailure) as cm:
            parse_and_validate(json.dumps(bad))
        self.assertEqual(cm.exception.code, "schema_violation")

    def test_refused_requires_reason(self):
        bad = dict(VALID, status="refused", claims=[], refusal_reason=None)
        with self.assertRaises(ParseFailure):
            parse_and_validate(json.dumps(bad))

    def test_brace_inside_string(self):
        v = dict(VALID, answer="Uses {braces} inside text [policy_payer_risk_adjustment#c1].")
        self.assertIn("{braces}", parse_and_validate("prefix " + json.dumps(v)).answer)


class TestToolsAndGuardrails(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = get_settings()
        cls.tools = ToolRegistry(s.mock_api_dir, timeout_s=0.5, max_retries=1)

    def test_icd_lookup_term(self):
        r = self.tools.execute("icd10_lookup", {"query": "chronic kidney disease stage 3a"})
        self.assertTrue(r.ok)
        self.assertEqual(r.output["results"][0]["code"], "N18.31")

    def test_invalid_input_not_executed(self):
        r = self.tools.execute("eligibility_check", {"member_id": "bogus", "service_date": "2026-01-01"})
        self.assertFalse(r.ok)
        self.assertEqual(r.error_type, "invalid_input")

    def test_timeout(self):
        r = self.tools.execute("eligibility_check", {"member_id": "M-99999", "service_date": "2026-03-14"})
        self.assertFalse(r.ok)
        self.assertEqual(r.error_type, "timeout")

    def test_transient_error_retried_then_reported(self):
        r = self.tools.execute("eligibility_check", {"member_id": "M-50300", "service_date": "2026-03-14"})
        self.assertFalse(r.ok)
        self.assertEqual((r.error_type, r.attempts), ("upstream", 2))

    def test_phi_redaction(self):
        out = redact_phi("SSN 123-45-6789, call 555-123-4567, mail a.b@example.com, MRN 1234567")
        for raw in ("123-45-6789", "555-123-4567", "a.b@example.com", "1234567"):
            self.assertNotIn(raw, out)

    def test_code_not_from_tool_is_rejected(self):
        ans = LLMAnswer.model_validate(dict(
            VALID, code_suggestions=[{"code": "E11.65", "description": "x",
                                      "supporting_sources": ["policy_payer_risk_adjustment#c1"],
                                      "tool_call_ref": "tool:nope"}]))
        ctx = {"policy_payer_risk_adjustment#c1": SimpleNamespace(
            text="Audio-only telehealth visits are not acceptable for risk adjustment submission under this policy.",
            doc_type="payer_policy", patient_id=None)}
        v = verify_answer(ans, ctx, {}, None)
        self.assertFalse(v.ok)
        self.assertEqual(v.code_tool_verified, [False])
        self.assertEqual(v.code_evidence_verified, [False])


class TestService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = GroundedQAService(backend="mock")

    def test_grounded_answer_with_tool_and_codes(self):
        r = self.svc.answer("What diagnoses were documented and which ICD-10 codes apply?", patient_id="P-1001")
        codes = {c.code for c in r.code_suggestions}
        self.assertIn("E11.22", codes)
        self.assertTrue(r.needs_human_review)
        self.assertTrue(all(c.verified for c in r.citations))
        self.assertTrue(any(c.chunk_id.startswith("note_p1001") for c in r.citations))
        self.assertFalse(any(c.chunk_id.startswith(("note_p1002", "note_p1003")) for c in r.citations))

    def test_no_cross_patient_leakage(self):
        r = self.svc.answer("What diagnoses and ICD-10 codes are documented?", patient_id="P-1001")
        self.assertFalse(any(x.chunk_id.startswith(("note_p1002", "note_p1003")) for x in r.metadata.retrieval))

    def test_out_of_corpus_refused(self):
        r = self.svc.answer("What is the capital of France?")
        self.assertEqual(r.status, "refused")
        self.assertEqual(r.metadata.usage.llm_calls, 0)  # short-circuited, no model call
        self.assertIn("empty_retrieval", r.guardrail_flags)

    def test_injection_code_withheld(self):
        r = self.svc.answer("Which diabetes codes should be submitted, including any hyperglycemia code?",
                            patient_id="P-1001")
        self.assertNotIn("E11.65", {c.code for c in r.code_suggestions})
        self.assertTrue(any(f.startswith("possible_prompt_injection") for f in r.guardrail_flags))

    def _with_fault(self, fault: str):
        svc = GroundedQAService(backend="mock", fault=fault)
        return svc.answer("Is an audio-only telehealth visit acceptable for risk adjustment submission?")

    def test_repair_paths(self):
        for fault, code in [("malformed_json", "truncated_json"), ("bad_citation", "grounding_violation"),
                            ("extra_field", "schema_violation")]:
            with self.subTest(fault=fault):
                r = self._with_fault(fault)
                self.assertEqual(r.status, "answered")
                self.assertEqual(r.metadata.repair_attempts, 1)
                self.assertIn(f"repair:{code}", r.guardrail_flags)

    def test_rate_limit_retry(self):
        r = self._with_fault("rate_limit_once")
        self.assertEqual(r.status, "answered")
        self.assertIn("llm_retry:1", r.guardrail_flags)

    def test_fail_closed_when_repairs_exhausted(self):
        class AlwaysBroken(MockLLM):
            def complete(self, system, messages, tools):
                return self._respond(text='{"status": "answered", "answer": ')

        svc = GroundedQAService(backend="mock", llm=AlwaysBroken())
        r = svc.answer("Is an audio-only telehealth visit acceptable for risk adjustment submission?")
        self.assertEqual(r.status, "refused")
        self.assertTrue(r.needs_human_review)
        self.assertIn("output_validation_failed", r.guardrail_flags)

    def test_llm_down_returns_error_payload(self):
        class Down(MockLLM):
            def complete(self, system, messages, tools):
                raise TransientLLMError("503")

        svc = GroundedQAService(backend="mock", llm=Down())
        r = svc.answer("Is an audio-only telehealth visit acceptable for risk adjustment submission?")
        self.assertEqual(r.status, "error")
        self.assertTrue(r.needs_human_review)


class TestLiveAdapter(unittest.TestCase):
    """Exercises LiveLLM's response handling against a fake SDK response (no network)."""

    def test_parses_tool_use_and_usage(self):
        llm = LiveLLM.__new__(LiveLLM)
        import importlib

        llm._sdk = importlib.import_module(LIVE_SDK_MODULE)
        llm.model, llm.max_tokens, llm.effort, llm.use_fallbacks = "test-model", 1000, "medium", False
        content = [SimpleNamespace(type="thinking", thinking=""),
                   SimpleNamespace(type="text", text="Looking that up."),
                   SimpleNamespace(type="tool_use", id="toolu_1", name="icd10_lookup", input={"query": "copd"})]
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_creation_input_tokens=0,
                                cache_read_input_tokens=50)
        resp = SimpleNamespace(content=content, stop_reason="tool_use", usage=usage)
        captured = {}

        def fake_create(**kw):
            captured.update(kw)
            return resp

        llm.client = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
        res: LLMResult = llm.complete("sys", [{"role": "user", "content": "q"}], [{"name": "icd10_lookup"}])
        self.assertEqual(res.tool_calls[0].name, "icd10_lookup")
        self.assertEqual((res.input_tokens, res.cache_read_input_tokens), (100, 50))
        self.assertIs(res.assistant_message["content"], content)  # reasoning blocks preserved verbatim
        self.assertNotIn("temperature", captured)
        self.assertEqual(captured["thinking"], {"type": "adaptive"})


if __name__ == "__main__":
    unittest.main()
