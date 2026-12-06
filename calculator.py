"""Deterministic Indian Income Tax & FD Move Scenario Engine (no LLM math)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any


CESS_RATE = Decimal("0.04")


def _round_rs(val: Decimal) -> int:
    return int(val.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _compute_slab_tax(taxable_income: Decimal, regime: str, age: int) -> Decimal:
    """Compute base income tax before 87A rebate and 4% cess for FY 2025-26."""
    inc = max(Decimal("0"), taxable_income)
    if regime == "new":
        slabs = [
            (Decimal("400000"), Decimal("0.00")),
            (Decimal("800000"), Decimal("0.05")),
            (Decimal("1200000"), Decimal("0.10")),
            (Decimal("1600000"), Decimal("0.15")),
            (Decimal("2000000"), Decimal("0.20")),
            (Decimal("2400000"), Decimal("0.25")),
            (Decimal("Infinity"), Decimal("0.30")),
        ]
        rebate_limit = Decimal("1200000")
    elif regime == "old":
        exemption = Decimal("300000") if age >= 60 else Decimal("250000")
        slabs = [
            (exemption, Decimal("0.00")),
            (Decimal("500000"), Decimal("0.05")),
            (Decimal("1000000"), Decimal("0.20")),
            (Decimal("Infinity"), Decimal("0.30")),
        ]
        rebate_limit = Decimal("500000")
    else:
        raise ValueError(f"Unsupported tax regime: {regime}")

    tax = Decimal("0")
    prev = Decimal("0")
    for upper, rate in slabs:
        if inc <= prev:
            break
        taxable_band = min(inc, upper) - prev
        tax += taxable_band * rate
        prev = upper

    if inc <= rebate_limit:
        tax = Decimal("0")
    return tax


def compute_total_tax(
    base_taxable_income: int,
    extra_fd_interest: int,
    regime: str,
    age: int,
    existing_80ttb_used: int = 0,
    equity_stcg: int = 0,
    equity_ltcg: int = 0,
    existing_equity_ltcg_used: int = 0,
) -> dict[str, int]:
    """Compute exact tax liability with 80TTB (senior old regime), 111A, 112A, and 4% cess."""
    interest_dec = Decimal(extra_fd_interest)
    deduction_80ttb = Decimal("0")
    if regime == "old" and age >= 60 and interest_dec > 0:
        avail_80ttb = max(Decimal("0"), Decimal("50000") - Decimal(existing_80ttb_used))
        deduction_80ttb = min(interest_dec, avail_80ttb)

    normal_income = Decimal(base_taxable_income) + (interest_dec - deduction_80ttb)
    normal_tax = _compute_slab_tax(normal_income, regime=regime, age=age)

    stcg_tax = Decimal(max(0, equity_stcg)) * Decimal("0.20")
    ltcg_rem_exempt = max(Decimal("0"), Decimal("125000") - Decimal(existing_equity_ltcg_used))
    taxable_ltcg = max(Decimal("0"), Decimal(max(0, equity_ltcg)) - ltcg_rem_exempt)
    ltcg_tax = taxable_ltcg * Decimal("0.125")

    tax_before_cess = normal_tax + stcg_tax + ltcg_tax
    cess = tax_before_cess * CESS_RATE
    total_tax = tax_before_cess + cess

    return {
        "deduction_80ttb": _round_rs(deduction_80ttb),
        "normal_tax": _round_rs(normal_tax),
        "capital_gains_tax": _round_rs(stcg_tax + ltcg_tax),
        "cess": _round_rs(cess),
        "total_tax": _round_rs(total_tax),
    }


@dataclass(frozen=True)
class CalculationResult:
    status: str  # "OK" or "ABSTAIN"
    reason: str
    facts: dict[str, Any]
    citations: list[str]
    allowed_numbers: set[str]


def _extract_numeric_tokens(obj: Any) -> set[str]:
    tokens: set[str] = set()
    if isinstance(obj, bool):
        return tokens
    if isinstance(obj, (int, float, Decimal)):
        s = str(obj)
        tokens.add(s)
        if isinstance(obj, int):
            tokens.add(f"{obj:,}")
        return tokens
    if isinstance(obj, dict):
        for v in obj.values():
            tokens |= _extract_numeric_tokens(v)
    elif isinstance(obj, list):
        for v in obj:
            tokens |= _extract_numeric_tokens(v)
    return tokens


def evaluate_fd_move_to_member(
    fd: dict[str, Any],
    holder: dict[str, Any],
    target_member: dict[str, Any],
    holding_months_after_move: int = 12,
) -> CalculationResult:
    """Calculate exact annual & remaining-tenure tax savings when moving an FD to a family member."""
    if fd.get("premature_penalty_pct") is None:
        return CalculationResult(
            status="ABSTAIN",
            reason=(
                f"Cannot compute net savings for {fd['fd_id']} ({fd['bank']}) because "
                "premature withdrawal penalty rate is missing in your linked FD metadata."
            ),
            facts={"fd_id": fd["fd_id"], "principal": fd["principal"]},
            citations=["RBI_FD_PREMATURE_PENALTY"],
            allowed_numbers={str(fd["principal"]), f"{fd['principal']:,}"},
        )

    principal = Decimal(str(fd["principal"]))
    rate = Decimal(str(fd["interest_rate_pct"])) / Decimal("100")
    penalty_rate = Decimal(str(fd["premature_penalty_pct"])) / Decimal("100")
    elapsed_years = Decimal(str(fd["months_elapsed"])) / Decimal("12")
    horizon_years = Decimal(str(holding_months_after_move)) / Decimal("12")

    annual_interest = _round_rs(principal * rate)
    horizon_interest = _round_rs(principal * rate * horizon_years)
    # Premature break penalty applies to elapsed period on early closure
    premature_penalty = _round_rs(principal * penalty_rate * elapsed_years)

    # Baseline: FD stays with holder
    holder_base = compute_total_tax(
        base_taxable_income=holder["annual_other_taxable_income"],
        extra_fd_interest=0,
        regime=holder["tax_regime"],
        age=holder["age"],
        existing_80ttb_used=holder.get("existing_80ttb_used", 0),
    )
    holder_with_fd = compute_total_tax(
        base_taxable_income=holder["annual_other_taxable_income"],
        extra_fd_interest=horizon_interest,
        regime=holder["tax_regime"],
        age=holder["age"],
        existing_80ttb_used=holder.get("existing_80ttb_used", 0),
    )
    baseline_fd_tax = holder_with_fd["total_tax"] - holder_base["total_tax"]

    relation = target_member["relation"]
    citations = ["IT_ACT_NEW_REGIME_FY25_26", "RBI_FD_PREMATURE_PENALTY"]

    # Check Section 64 Clubbing Rules
    if relation == "spouse":
        citations.append("IT_ACT_SEC_64_SPOUSE")
        new_fd_tax = baseline_fd_tax
        clubbing_triggered = True
        exemption_applied = 0
        rule_note = "Section 64(1)(iv) clubbing applies: FD interest remains taxable in holder's hands."
    elif relation == "minor_child":
        citations.append("IT_ACT_SEC_64_MINOR")
        clubbing_triggered = True
        exemption_applied = 1500 if holder["tax_regime"] == "old" else 0
        clubbed_interest = max(0, horizon_interest - exemption_applied)
        holder_clubbed = compute_total_tax(
            base_taxable_income=holder["annual_other_taxable_income"],
            extra_fd_interest=clubbed_interest,
            regime=holder["tax_regime"],
            age=holder["age"],
            existing_80ttb_used=holder.get("existing_80ttb_used", 0),
        )
        new_fd_tax = holder_clubbed["total_tax"] - holder_base["total_tax"]
        rule_note = "Section 64(1A) clubbing applies to minor child's interest income."
    else:
        citations.append("IT_ACT_SEC_56_2_X_RELATIVE")
        if target_member["tax_regime"] == "old":
            citations.append("IT_ACT_OLD_REGIME_SLABS")
        clubbing_triggered = False
        target_base = compute_total_tax(
            base_taxable_income=target_member["annual_other_taxable_income"],
            extra_fd_interest=0,
            regime=target_member["tax_regime"],
            age=target_member["age"],
            existing_80ttb_used=target_member.get("existing_80ttb_used", 0),
        )
        target_with_fd = compute_total_tax(
            base_taxable_income=target_member["annual_other_taxable_income"],
            extra_fd_interest=horizon_interest,
            regime=target_member["tax_regime"],
            age=target_member["age"],
            existing_80ttb_used=target_member.get("existing_80ttb_used", 0),
        )
        new_fd_tax = target_with_fd["total_tax"] - target_base["total_tax"]
        exemption_applied = target_with_fd["deduction_80ttb"] - target_base["deduction_80ttb"]
        rule_note = (
            f"Gift to {target_member['name']} ({relation}) is exempt u/s 56(2)(x); "
            "Section 64 clubbing does not apply."
        )

    gross_tax_saved = baseline_fd_tax - new_fd_tax
    net_benefit_after_penalty = gross_tax_saved - premature_penalty

    facts = {
        "fd_id": fd["fd_id"],
        "bank": fd["bank"],
        "principal": fd["principal"],
        "interest_rate_pct": fd["interest_rate_pct"],
        "premature_penalty_pct": fd["premature_penalty_pct"],
        "months_elapsed": fd["months_elapsed"],
        "holding_months_after_move": holding_months_after_move,
        "annual_interest": annual_interest,
        "horizon_interest": horizon_interest,
        "baseline_fd_tax": baseline_fd_tax,
        "new_fd_tax": new_fd_tax,
        "gross_tax_saved": gross_tax_saved,
        "premature_penalty": premature_penalty,
        "net_benefit_after_penalty": net_benefit_after_penalty,
        "clubbing_triggered": clubbing_triggered,
        "exemption_applied": exemption_applied,
        "holder_name": holder["name"],
        "target_name": target_member["name"],
        "rule_note": rule_note,
        "cess_pct": 4,
    }
    allowed = _extract_numeric_tokens(facts) | {"64", "1", "iv", "1A", "56", "2", "x", "80TTB", "10", "32", "115BAC", "87A"}
    return CalculationResult(
        status="OK",
        reason=rule_note,
        facts=facts,
        citations=citations,
        allowed_numbers=allowed,
    )


def evaluate_fd_move_to_arbitrage(
    fd: dict[str, Any],
    holder: dict[str, Any],
    expected_arbitrage_return_pct: float | None,
    holding_months: int = 14,
) -> CalculationResult:
    """Compare keeping FD vs breaking prematurely and investing in an Arbitrage Mutual Fund."""
    if expected_arbitrage_return_pct is None:
        return CalculationResult(
            status="ABSTAIN",
            reason=(
                "Cannot compute rupee tax savings for moving to an Arbitrage Fund without "
                "a specified expected return rate (Arbitrage returns are market-linked, not fixed)."
            ),
            facts={"fd_id": fd["fd_id"], "principal": fd["principal"]},
            citations=["IT_ACT_ARBITRAGE_VS_DEBT_MF"],
            allowed_numbers={str(fd["principal"]), f"{fd['principal']:,}", "12", "12.5", "20", "125000", "1,25,000", "4"},
        )
    if fd.get("premature_penalty_pct") is None:
        return CalculationResult(
            status="ABSTAIN",
            reason=(
                f"Cannot compute net savings for {fd['fd_id']} ({fd['bank']}) because "
                "premature withdrawal penalty rate is missing."
            ),
            facts={"fd_id": fd["fd_id"], "principal": fd["principal"]},
            citations=["RBI_FD_PREMATURE_PENALTY"],
            allowed_numbers={str(fd["principal"]), f"{fd['principal']:,}"},
        )

    principal = Decimal(str(fd["principal"]))
    fd_rate = Decimal(str(fd["interest_rate_pct"])) / Decimal("100")
    arb_rate = Decimal(str(expected_arbitrage_return_pct)) / Decimal("100")
    penalty_rate = Decimal(str(fd["premature_penalty_pct"])) / Decimal("100")
    elapsed_years = Decimal(str(fd["months_elapsed"])) / Decimal("12")
    horizon_years = Decimal(str(holding_months)) / Decimal("12")

    fd_gain = _round_rs(principal * fd_rate * horizon_years)
    arb_gain = _round_rs(principal * arb_rate * horizon_years)
    premature_penalty = _round_rs(principal * penalty_rate * elapsed_years)

    holder_base = compute_total_tax(
        base_taxable_income=holder["annual_other_taxable_income"],
        extra_fd_interest=0,
        regime=holder["tax_regime"],
        age=holder["age"],
    )
    holder_fd = compute_total_tax(
        base_taxable_income=holder["annual_other_taxable_income"],
        extra_fd_interest=fd_gain,
        regime=holder["tax_regime"],
        age=holder["age"],
    )
    fd_tax = holder_fd["total_tax"] - holder_base["total_tax"]

    is_ltcg = holding_months > 12
    holder_arb = compute_total_tax(
        base_taxable_income=holder["annual_other_taxable_income"],
        extra_fd_interest=0,
        regime=holder["tax_regime"],
        age=holder["age"],
        equity_stcg=0 if is_ltcg else arb_gain,
        equity_ltcg=arb_gain if is_ltcg else 0,
        existing_equity_ltcg_used=holder.get("existing_equity_ltcg_used", 0),
    )
    arb_tax = holder_arb["total_tax"] - holder_base["total_tax"]

    gross_tax_saved = fd_tax - arb_tax
    net_benefit_after_penalty = gross_tax_saved - premature_penalty

    facts = {
        "fd_id": fd["fd_id"],
        "bank": fd["bank"],
        "principal": fd["principal"],
        "fd_rate_pct": fd["interest_rate_pct"],
        "expected_arbitrage_return_pct": expected_arbitrage_return_pct,
        "premature_penalty_pct": fd["premature_penalty_pct"],
        "holding_months": holding_months,
        "gain_type": "LTCG" if is_ltcg else "STCG",
        "fd_gain": fd_gain,
        "arb_gain": arb_gain,
        "fd_tax": fd_tax,
        "arb_tax": arb_tax,
        "gross_tax_saved": gross_tax_saved,
        "premature_penalty": premature_penalty,
        "net_benefit_after_penalty": net_benefit_after_penalty,
        "cess_pct": 4,
    }
    citations = ["IT_ACT_ARBITRAGE_VS_DEBT_MF", "IT_ACT_NEW_REGIME_FY25_26", "RBI_FD_PREMATURE_PENALTY"]
    allowed = _extract_numeric_tokens(facts) | {"12", "12.5", "20", "111A", "112A", "125000", "1,25,000", "4"}
    return CalculationResult(
        status="OK",
        reason=f"Arbitrage fund taxed as {'LTCG 12.5%' if is_ltcg else 'STCG 20%'} + 4% cess.",
        facts=facts,
        citations=citations,
        allowed_numbers=allowed,
    )
