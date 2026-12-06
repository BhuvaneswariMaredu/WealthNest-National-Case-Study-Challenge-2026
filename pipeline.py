"""End-to-end grounded RAG + Deterministic Calculator + Verifier pipeline for WealthNest Sherpa."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from calculator import (
    CalculationResult,
    evaluate_fd_move_to_arbitrage,
    evaluate_fd_move_to_member,
)
from retriever import FamilyPortfolioStore, HybridKnowledgeRetriever, RetrievedChunk
from verifier import VerificationResult, verify_numeric_grounding


class LLMPhraser(Protocol):
    """Optional LLM phrasing adapter that receives ONLY verified facts + citations."""

    def render(self, query: str, facts: dict[str, Any], citations: list[str]) -> str: ...


def _fmt_inr(val: int) -> str:
    return f"-₹{abs(val):,}" if val < 0 else f"₹{val:,}"


class DeterministicTemplatePhraser:
    """Zero-hallucination deterministic renderer used as default/fallback."""

    def render(self, query: str, facts: dict[str, Any], citations: list[str]) -> str:
        cites = ", ".join(f"[{c}]" for c in citations)
        if "target_name" in facts:
            return (
                f"FD Analysis for {facts['fd_id']} ({facts['bank']}, {_fmt_inr(facts['principal'])} at {facts['interest_rate_pct']}%):\n"
                f"- Destination: {facts['target_name']} (from {facts['holder_name']})\n"
                f"- Horizon evaluated: {facts['holding_months_after_move']} months "
                f"(estimated interest: {_fmt_inr(facts['horizon_interest'])})\n"
                f"- Current tax on FD interest: {_fmt_inr(facts['baseline_fd_tax'])} (incl. {facts['cess_pct']}% cess)\n"
                f"- Post-move tax on FD interest: {_fmt_inr(facts['new_fd_tax'])}\n"
                f"- Gross tax saved: {_fmt_inr(facts['gross_tax_saved'])}\n"
                f"- Premature break penalty ({facts['premature_penalty_pct']}% over {facts['months_elapsed']} mo): "
                f"{_fmt_inr(facts['premature_penalty'])}\n"
                f"- Net benefit after penalty: {_fmt_inr(facts['net_benefit_after_penalty'])}\n"
                f"- Rule check: {facts['rule_note']} {cites}"
            )
        return (
            f"FD vs Arbitrage Analysis for {facts['fd_id']} ({facts['bank']}, {_fmt_inr(facts['principal'])}):\n"
            f"- Horizon: {facts['holding_months']} months ({facts['gain_type']})\n"
            f"- FD interest at {facts['fd_rate_pct']}%: {_fmt_inr(facts['fd_gain'])} -> Tax: {_fmt_inr(facts['fd_tax'])}\n"
            f"- Arbitrage gain at {facts['expected_arbitrage_return_pct']}%: {_fmt_inr(facts['arb_gain'])} -> "
            f"Tax: {_fmt_inr(facts['arb_tax'])} (incl. {facts['cess_pct']}% cess)\n"
            f"- Gross tax saved: {_fmt_inr(facts['gross_tax_saved'])}\n"
            f"- Premature break penalty ({facts['premature_penalty_pct']}%): {_fmt_inr(facts['premature_penalty'])}\n"
            f"- Net benefit after penalty: {_fmt_inr(facts['net_benefit_after_penalty'])} {cites}"
        )


@dataclass
class PipelineResponse:
    status: str  # "ANSWERED", "ABSTAINED", "BLOCKED_BY_VERIFIER"
    answer: str
    citations: list[str]
    retrieved_chunks: list[RetrievedChunk]
    calc_result: CalculationResult | None
    verification: VerificationResult


class WealthNestSherpaPipeline:
    """Grounded RAG + Deterministic Financial Tool Execution + Numeric Verifier."""

    def __init__(
        self,
        kb_path: Path,
        portfolio_path: Path,
        phraser: LLMPhraser | None = None,
    ) -> None:
        self.retriever = HybridKnowledgeRetriever(kb_path)
        self.store = FamilyPortfolioStore(portfolio_path)
        self.phraser = phraser or DeterministicTemplatePhraser()

    def _parse_intent(self, query: str) -> dict[str, Any]:
        q_lower = query.lower()
        fd_match = re.search(r"(FD_[A-Z]+_[0-9]+)", query, re.IGNORECASE)
        fd_id = fd_match.group(1).upper() if fd_match else None

        months_match = re.search(r"(\d+)\s*months?", q_lower)
        horizon_months = int(months_match.group(1)) if months_match else None

        rate_match = re.search(r"(\d+(?:\.\d+)?)\s*%", q_lower)
        expected_return_pct = float(rate_match.group(1)) if rate_match else None

        is_arbitrage = "arbitrage" in q_lower
        target_member = None
        for token in ["spouse", "wife", "husband", "mother", "mom", "father", "dad", "parent", "minor", "daughter", "son", "adult_child", "kabir", "sunita", "meera", "riya"]:
            if token in q_lower:
                target_member = self.store.find_member_by_relation_or_name(token)
                if target_member:
                    break

        return {
            "fd_id": fd_id,
            "target_member": target_member,
            "is_arbitrage": is_arbitrage,
            "horizon_months": horizon_months,
            "expected_return_pct": expected_return_pct,
        }

    def answer(self, query: str) -> PipelineResponse:
        intent = self._parse_intent(query)
        chunks = self.retriever.retrieve(query, top_k=4)
        retrieved_texts = [c.text for c in chunks]

        if not intent["fd_id"]:
            msg = (
                "I need to know which specific Fixed Deposit you want to move "
                "(e.g., FD_HDFC_01, FD_ICICI_02, or FD_SBI_03) before calculating tax savings."
            )
            ver = verify_numeric_grounding(msg, {"01", "02", "03"}, retrieved_texts)
            return PipelineResponse("ABSTAINED", msg, [c.chunk_id for c in chunks], chunks, None, ver)

        fd = self.store.get_fd(intent["fd_id"])
        if not fd:
            msg = f"I could not find {intent['fd_id']} in your linked family portfolio."
            ver = verify_numeric_grounding(msg, set(), retrieved_texts)
            return PipelineResponse("ABSTAINED", msg, [], chunks, None, ver)

        holder = self.store.get_member(fd["holder_id"])
        assert holder is not None

        if intent["is_arbitrage"]:
            months = intent["horizon_months"] or 14
            calc = evaluate_fd_move_to_arbitrage(
                fd=fd,
                holder=holder,
                expected_arbitrage_return_pct=intent["expected_return_pct"],
                holding_months=months,
            )
        elif intent["target_member"] is not None:
            months = intent["horizon_months"] or 12
            calc = evaluate_fd_move_to_member(
                fd=fd,
                holder=holder,
                target_member=intent["target_member"],
                holding_months_after_move=months,
            )
        else:
            msg = (
                f"Please specify where you want to move {fd['fd_id']} "
                "(for example, to your mother, spouse, adult son, or an arbitrage fund)."
            )
            ver = verify_numeric_grounding(msg, set(), retrieved_texts)
            return PipelineResponse("ABSTAINED", msg, [c.chunk_id for c in chunks], chunks, None, ver)

        if calc.status == "ABSTAIN":
            cites = ", ".join(f"[{c}]" for c in calc.citations)
            msg = f"Cannot compute exact tax savings yet: {calc.reason} {cites}"
            ver = verify_numeric_grounding(msg, calc.allowed_numbers, retrieved_texts)
            return PipelineResponse("ABSTAINED", msg, calc.citations, chunks, calc, ver)

        draft = self.phraser.render(query, calc.facts, calc.citations)
        ver = verify_numeric_grounding(draft, calc.allowed_numbers, retrieved_texts)
        if not ver.passed:
            safe_msg = (
                "Blocked draft response due to ungrounded numeric tokens: "
                f"{', '.join(ver.ungrounded_tokens)}."
            )
            return PipelineResponse("BLOCKED_BY_VERIFIER", safe_msg, calc.citations, chunks, calc, ver)

        return PipelineResponse("ANSWERED", draft, calc.citations, chunks, calc, ver)
