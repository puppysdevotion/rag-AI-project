import json
import unittest
from unittest.mock import Mock

from src.generation.answer_generator import GroundedAnswerGenerator, MarginGate
from src.schemas import DocumentChunk, RetrievedChunk


MODE = "hybrid_rerank"


def evidence(index=1, score=0.8, doc="policy"):
    chunk = DocumentChunk(str(index), doc, f"{doc}.md", "奖励标准", 1, "仅硕士可以申请。")
    return RetrievedChunk(chunk, score, score, MODE)


def answer(text, citations):
    return json.dumps({"can_answer": True, "answer": text, "citations": citations})


class GroundedAnswerTest(unittest.TestCase):
    def test_citations_preserve_locations_for_web_tables_and_pdf_pages(self):
        web = evidence()
        web.chunk.metadata = {
            "locator": "html", "source_url": "https://example.com/policy.htm",
            "article": "第十条", "table_id": 2, "table_row": 3,
        }
        pdf = evidence(2, doc="pdf_policy")
        pdf.chunk.page = 4
        pdf.chunk.metadata = {"locator": "pdf", "source_url": "https://example.com/policy.pdf"}
        llm = Mock()
        llm.chat.return_value = answer("按规定执行[1][2]。", [1, 2])

        response = GroundedAnswerGenerator(llm).generate("如何处理？", MODE, [web, pdf])

        web_citation, pdf_citation = response.to_dict()["citations"]
        self.assertEqual(web_citation["location"], "网页正文 · 第十条 · 表 2 第 3 条数据行")
        self.assertEqual(web_citation["source_url"], "https://example.com/policy.htm")
        self.assertEqual(web_citation["page"], 1)
        self.assertEqual(pdf_citation["location"], "第 4 页")
        prompt = llm.chat.call_args.kwargs["messages"][1]["content"]
        self.assertIn(web_citation["location"], prompt)
        self.assertIn(pdf_citation["location"], prompt)

    def test_inline_citations_must_match_the_json_array(self):
        for content, ids in (
            ("硕士可以申请。", [1]),
            ("硕士可以申请[1][99]。", [1]),
            ("硕士可以申请[1]。", []),
            ("硕士可以申请[1]。", [True]),
            ("硕士可以申请[1]。", [1, 2]),
        ):
            with self.subTest(content=content, ids=ids):
                llm = Mock()
                llm.chat.return_value = answer(content, ids)
                response = GroundedAnswerGenerator(llm, verify_claims=True).generate(
                    "谁可以申请？", MODE, [evidence(), evidence(2)]
                )
                self.assertTrue(response.refused)
                self.assertEqual(response.refusal_reason, "missing_valid_citation")
                self.assertEqual(llm.chat.call_count, 1)

    def test_verifier_receives_only_each_sentences_cited_evidence(self):
        llm = Mock()
        llm.chat.side_effect = [
            answer("第一项[2][1]。第二项。[2]", [1, 2, 2]),
            '{"verdicts":[{"id":2,"supported":true},{"id":1,"supported":true}]}',
        ]
        response = GroundedAnswerGenerator(llm, verify_claims=True).generate(
            "分别说明两项。", MODE, [evidence(), evidence(2, doc="other")]
        )
        self.assertFalse(response.refused)
        self.assertEqual([c.index for c in response.citations], [2, 1])
        payload = json.loads(llm.chat.call_args.kwargs["messages"][1]["content"])
        self.assertEqual([[e["citation"] for e in c["evidence"]] for c in payload], [[2, 1], [2]])

    def test_verification_failure_refuses_without_publishing_the_claim(self):
        for verdict, reason in (
            ('{"verdicts":[{"id":1,"supported":false}]}', "citation_not_supported"),
            ('{"verdicts":[{"id":1,"supported":"false"}]}', "citation_verification_failed"),
            ('{"verdicts":[{"id":2,"supported":true}]}', "citation_verification_failed"),
            (RuntimeError("offline"), "citation_verification_failed"),
        ):
            with self.subTest(verdict=verdict):
                llm = Mock()
                llm.chat.side_effect = [answer("博士都能申请[1]。", [1]), verdict]
                response = GroundedAnswerGenerator(llm, verify_claims=True).generate(
                    "博士能够申请吗？", MODE, [evidence()]
                )
                self.assertTrue(response.refused)
                self.assertEqual(response.refusal_reason, reason)
                self.assertNotIn("博士都能申请", response.answer)
                self.assertEqual(response.citations, [])

    def test_uncited_sentence_is_refused_before_verification(self):
        llm = Mock()
        llm.chat.return_value = answer("硕士可以申请[1]。奖金明天到账。", [1])
        response = GroundedAnswerGenerator(llm, verify_claims=True).generate(
            "资格和时间分别是什么？", MODE, [evidence()]
        )
        self.assertEqual(response.refusal_reason, "missing_valid_citation")
        self.assertEqual(llm.chat.call_count, 1)

    def test_refusal_distinguishes_clarification_from_missing_policy(self):
        for kind, info, expected in (
            ("question_context", "您目前是研几。", "您目前是研几？"),
            ("policy_evidence", "缺少当年的发放通知。", "缺少当年的发放通知。"),
        ):
            with self.subTest(kind=kind):
                llm = Mock()
                llm.chat.return_value = json.dumps({
                    "can_answer": False, "answer": "", "citations": [],
                    "missing_kind": kind, "missing_info": info,
                })
                response = GroundedAnswerGenerator(llm, verify_claims=True).generate(
                    "请帮我确认。", MODE, [evidence()]
                )
                self.assertEqual(response.refusal_reason, "llm_insufficient_evidence")
                self.assertEqual(response.missing_info, expected)
                self.assertEqual(llm.chat.call_count, 1)

    def test_margin_gate_uses_best_competing_document(self):
        llm = Mock()
        generator = GroundedAnswerGenerator(llm, margin_gates={MODE: MarginGate(0.35, 0.06, 0.04)})
        same_doc = evidence(2, 0.32)
        leader = evidence(1, 0.34)
        strong_competitor = evidence(3, 0.31, "other")
        weak_competitor = evidence(3, 0.18, "other")
        self.assertFalse(generator.check_retrieval_gate(MODE, [same_doc, leader])[0])
        self.assertTrue(generator.check_retrieval_gate(MODE, [weak_competitor, same_doc, leader])[0])
        self.assertFalse(generator.check_retrieval_gate(MODE, [strong_competitor, leader])[0])
        self.assertFalse(generator.check_retrieval_gate(MODE, [])[0])
        response = generator.generate("问题", MODE, [])
        self.assertEqual(response.refusal_reason, "retrieval_below_threshold")
        llm.chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
