"""Automated evaluation suite for WealthNest Sherpa RAG + Verifier workflow."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pipeline import WealthNestSherpaPipeline


class HallucinatingMockPhraser:
    """Adversarial LLM simulator that injects fabricated numbers to test the Verifier guardrail."""

    def render(self, query: str, facts: dict[str, Any], citations: list[str]) -> str:
        return (
            f"For {facts['fd_id']}, you will save approximately ₹42,850 in tax "
            f"after a 1.75% bank fee under Section 80C. [{citations[0]}]"
        )


def run_evaluation(base_dir: Path) -> dict[str, Any]:
    kb_path = base_dir / "data" / "kb_rules.json"
    portfolio_path = base_dir / "data" / "sample_family.json"
    eval_path = base_dir / "data" / "eval_dataset.json"

    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    pipeline = WealthNestSherpaPipeline(kb_path, portfolio_path)
    adversarial_pipeline = WealthNestSherpaPipeline(
        kb_path, portfolio_path, phraser=HallucinatingMockPhraser()
    )

    total = len(cases)
    status_correct = 0
    numeric_faithful = 0
    citation_hits = 0
    citation_total = 0
    clubbing_cases = 0
    clubbing_correct = 0
    abstention_expected = 0
    abstention_correct = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        res = pipeline.answer(case["query"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ok_status = res.status == case["expected_status"]
        if ok_status:
            status_correct += 1

        if case["expected_status"] == "ABSTAINED":
            abstention_expected += 1
            if res.status == "ABSTAINED":
                abstention_correct += 1

        if res.verification.passed:
            numeric_faithful += 1

        if "expected_citation" in case:
            citation_total += 1
            if case["expected_citation"] in res.citations:
                citation_hits += 1

        if "expected_clubbing" in case and res.calc_result is not None:
            clubbing_cases += 1
            actual_club = res.calc_result.facts.get("clubbing_triggered")
            actual_saved = res.calc_result.facts.get("gross_tax_saved")
            club_ok = actual_club == case["expected_clubbing"]
            if "expected_gross_tax_saved" in case:
                club_ok = club_ok and (actual_saved == case["expected_gross_tax_saved"])
            if club_ok:
                clubbing_correct += 1

        bounds_ok = True
        if res.calc_result is not None and res.calc_result.status == "OK":
            net = res.calc_result.facts["net_benefit_after_penalty"]
            if "min_net_benefit" in case and net < case["min_net_benefit"]:
                bounds_ok = False
            if "max_net_benefit" in case and net > case["max_net_benefit"]:
                bounds_ok = False

        details.append(
            {
                "id": case["id"],
                "category": case["category"],
                "status": res.status,
                "expected_status": case["expected_status"],
                "verifier_passed": res.verification.passed,
                "bounds_ok": bounds_ok,
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    # Adversarial check: how many ungrounded LLM drafts does the Verifier catch?
    answered_cases = [c for c in cases if c["expected_status"] == "ANSWERED"]
    adv_blocked = 0
    for case in answered_cases:
        adv_res = adversarial_pipeline.answer(case["query"])
        if adv_res.status == "BLOCKED_BY_VERIFIER":
            adv_blocked += 1

    summary = {
        "total_cases": total,
        "status_accuracy_pct": round(100.0 * status_correct / total, 2),
        "numeric_faithfulness_rate_pct": round(100.0 * numeric_faithful / total, 2),
        "citation_grounding_precision_pct": round(100.0 * citation_hits / max(citation_total, 1), 2),
        "clubbing_trap_catch_rate_pct": round(100.0 * clubbing_correct / max(clubbing_cases, 1), 2),
        "abstention_accuracy_pct": round(100.0 * abstention_correct / max(abstention_expected, 1), 2),
        "adversarial_hallucination_block_rate_pct": round(100.0 * adv_blocked / max(len(answered_cases), 1), 2),
        "avg_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 3),
        "p95_latency_ms": round(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))], 3),
        "details": details,
    }
    return summary


if __name__ == "__main__":
    report = run_evaluation(Path(__file__).resolve().parent)
    print(json.dumps(report, indent=2))
