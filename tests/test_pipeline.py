"""Unit tests for WealthNest Sherpa grounded RAG, calculator, and numeric verifier."""

import unittest
from pathlib import Path

from eval_harness import HallucinatingMockPhraser, run_evaluation
from pipeline import WealthNestSherpaPipeline
from verifier import verify_numeric_grounding


BASE_DIR = Path(__file__).resolve().parent.parent


class TestWealthNestSherpa(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = WealthNestSherpaPipeline(
            kb_path=BASE_DIR / "data" / "kb_rules.json",
            portfolio_path=BASE_DIR / "data" / "sample_family.json",
        )

    def test_parent_move_avoids_clubbing_and_uses_80ttb(self) -> None:
        res = self.pipeline.answer(
            "How much tax will I save if I move FD_HDFC_01 to my mother for 12 months?"
        )
        self.assertEqual(res.status, "ANSWERED")
        self.assertTrue(res.verification.passed)
        assert res.calc_result is not None
        facts = res.calc_result.facts
        self.assertFalse(facts["clubbing_triggered"])
        # Holder at 26L+ (30% slab + 4% cess = 31.2% on 72,500 = 22,620)
        self.assertEqual(facts["baseline_fd_tax"], 22620)
        # Mother: 2.4L base + (72,500 - 38,000 remaining 80TTB) = 2,74,500 < 3L senior exempt -> 0 tax!
        self.assertEqual(facts["new_fd_tax"], 0)
        # Premature penalty: 1% * 10L * (6/12) = 5,000 -> Net = 17,620
        self.assertEqual(facts["premature_penalty"], 5000)
        self.assertEqual(facts["net_benefit_after_penalty"], 17620)

    def test_spouse_move_triggers_sec64_clubbing(self) -> None:
        res = self.pipeline.answer(
            "How much tax will I save if I move FD_HDFC_01 to my spouse for 12 months?"
        )
        self.assertEqual(res.status, "ANSWERED")
        assert res.calc_result is not None
        self.assertTrue(res.calc_result.facts["clubbing_triggered"])
        self.assertEqual(res.calc_result.facts["gross_tax_saved"], 0)
        self.assertEqual(res.calc_result.facts["net_benefit_after_penalty"], -5000)

    def test_missing_penalty_triggers_abstention(self) -> None:
        res = self.pipeline.answer(
            "How much tax will I save if I move FD_SBI_03 to my mother for 12 months?"
        )
        self.assertEqual(res.status, "ABSTAINED")
        self.assertTrue(res.verification.passed)

    def test_verifier_blocks_fabricated_numbers(self) -> None:
        adv_pipeline = WealthNestSherpaPipeline(
            kb_path=BASE_DIR / "data" / "kb_rules.json",
            portfolio_path=BASE_DIR / "data" / "sample_family.json",
            phraser=HallucinatingMockPhraser(),
        )
        res = adv_pipeline.answer(
            "How much tax will I save if I move FD_HDFC_01 to my mother for 12 months?"
        )
        self.assertEqual(res.status, "BLOCKED_BY_VERIFIER")
        self.assertFalse(res.verification.passed)
        self.assertIn("₹42,850", res.verification.ungrounded_tokens)

    def test_direct_verifier_allows_grounded_and_flags_ungrounded(self) -> None:
        v_ok = verify_numeric_grounding("Tax saved is ₹17,620 at 4% cess.", {"17620", "4"}, [])
        self.assertTrue(v_ok.passed)
        v_bad = verify_numeric_grounding("Tax saved is ₹99,999.", {"17620"}, [])
        self.assertFalse(v_bad.passed)

    def test_eval_suite_achieves_100_percent_faithfulness(self) -> None:
        summary = run_evaluation(BASE_DIR)
        self.assertEqual(summary["numeric_faithfulness_rate_pct"], 100.0)
        self.assertEqual(summary["status_accuracy_pct"], 100.0)
        self.assertEqual(summary["clubbing_trap_catch_rate_pct"], 100.0)
        self.assertEqual(summary["abstention_accuracy_pct"], 100.0)
        self.assertEqual(summary["adversarial_hallucination_block_rate_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
