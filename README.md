# WealthNest Sherpa — Grounded RAG + Deterministic Financial Engine & Eval PoC

A reference implementation for the **WealthNest National Case Study Challenge 2026 (Tech: AI Track)** solving:
> *"Design a RAG and evaluation workflow so AI ChatBot answers questions like 'How much tax will I save if I move this FD?' without making up numbers."*

## Why Standard RAG Fails on Family Tax Queries
1. **Arithmetic & Slab Hallucinations:** LLMs approximate Indian tax slabs, Section 87A rebates, and 4% Health & Education Cess instead of computing exact rupee figures.
2. **Family Clubbing Traps:** Moving an FD to a spouse or minor child triggers **Section 64(1)(iv) / 64(1A)** clubbing — yielding **₹0 tax saved** despite a lower-slab recipient.
3. **Unverifiable Numbers:** Without token-level provenance, chatbots mix outdated FY rules with guessed FD interest rates or omit premature withdrawal penalties.

## Architecture
1. **Intent & Parameter Gate (`pipeline.py`)**: Extracts target FD, destination (family member or alternative asset), and checks required slots (regime, member income, FD penalty). Abstains cleanly if critical inputs are missing.
2. **Hybrid Grounded Retriever (`retriever.py`)**: BM25 + metadata-filtered retrieval over versioned Indian Tax/RBI rules (`kb_rules.json`) and anonymized family portfolio holdings (`sample_family.json`).
3. **Deterministic Tax & Scenario Engine (`calculator.py`)**: Exact `Decimal`-precision engine for Old/New Regime slabs (FY 2025-26), 80TTA/80TTB, Sec 64 clubbing, premature FD break penalty, and Arbitrage/Debt MF comparison.
4. **Numeric Provenance Verifier (`verifier.py`)**: Extracts every currency/percentage/section token in the draft response and verifies 100% lineage to retrieved chunks or calculator trace before output.
5. **Automated Evaluation Suite (`eval_harness.py`)**: 20-case golden benchmark measuring Numeric Faithfulness Rate (NFR), Clubbing Trap Catch Rate, Abstention Accuracy, and Citation Precision.

## Quickstart
```bash
# Run unit tests
python -m unittest discover -s tests -v

# Run interactive / preset demo queries
python demo.py

# Run 20-case evaluation benchmark
python eval_harness.py
```

Zero third-party dependencies required (pure Python 3.10+ standard library). An adapter interface (`LLMPhaser`) is included in `pipeline.py` to plug in Gemini / OpenAI for natural-language phrasing on top of verified numeric facts.
