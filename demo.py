"""Interactive & preset CLI demo for WealthNest Sherpa Grounded AI PoC."""

from pathlib import Path
from pipeline import WealthNestSherpaPipeline


PRESET_QUERIES = [
    "How much tax will I save if I move FD_HDFC_01 to my mother for 12 months?",
    "How much tax will I save if I move FD_HDFC_01 to my spouse for 12 months?",
    "How much tax will I save if I move FD_HDFC_01 to an arbitrage fund at 7.2% for 14 months?",
    "How much tax will I save if I move FD_SBI_03 to my mother for 12 months?",
    "How much tax will I save if I move this FD?",
]


def main() -> None:
    base = Path(__file__).resolve().parent
    pipeline = WealthNestSherpaPipeline(
        kb_path=base / "data" / "kb_rules.json",
        portfolio_path=base / "data" / "sample_family.json",
    )
    print("=== WealthNest Sherpa: Grounded Tax & FD Move Engine ===\n")
    for idx, q in enumerate(PRESET_QUERIES, 1):
        res = pipeline.answer(q)
        print(f"[{idx}] Q: {q}")
        print(f"    Status: {res.status} | Verifier Passed: {res.verification.passed} "
              f"(checked {res.verification.checked_token_count} numeric tokens)")
        print(f"    {res.answer}\n")


if __name__ == "__main__":
    main()
