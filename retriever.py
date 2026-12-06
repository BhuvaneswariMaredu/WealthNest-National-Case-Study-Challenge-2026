"""Hybrid BM25 + metadata-filtered retriever over versioned tax rules and family holdings."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    title: str
    effective_fy: str
    category: str
    text: str
    score: float


class HybridKnowledgeRetriever:
    """BM25 retriever with category/FY metadata filtering over tax rules."""

    def __init__(self, kb_path: Path, k1: float = 1.5, b: float = 0.75) -> None:
        self.rules: list[dict[str, Any]] = json.loads(kb_path.read_text(encoding="utf-8"))
        self.k1 = k1
        self.b = b
        self._docs: list[list[str]] = []
        for r in self.rules:
            combined = f"{r['title']} {' '.join(r.get('keywords', []))} {r['text']}"
            self._docs.append(tokenize(combined))
        self._avg_len = sum(len(d) for d in self._docs) / max(len(self._docs), 1)
        self._df: Counter[str] = Counter()
        for doc in self._docs:
            for term in set(doc):
                self._df[term] += 1

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        effective_fy: str = "FY 2025-26",
        required_categories: set[str] | None = None,
    ) -> list[RetrievedChunk]:
        q_terms = tokenize(query)
        n_docs = len(self.rules)
        scored: list[RetrievedChunk] = []

        for idx, rule in enumerate(self.rules):
            if rule.get("effective_fy") != effective_fy:
                continue
            if required_categories and rule.get("category") not in required_categories:
                # Still score, but apply category boost when matching
                cat_boost = 0.0
            else:
                cat_boost = 1.25 if required_categories else 0.0

            doc = self._docs[idx]
            tf = Counter(doc)
            dl = len(doc)
            bm25 = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                df = self._df[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf[term] + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avg_len, 1.0)))
                bm25 += idf * ((tf[term] * (self.k1 + 1.0)) / max(denom, 1e-9))

            score = bm25 + cat_boost
            if score > 0:
                scored.append(
                    RetrievedChunk(
                        chunk_id=rule["chunk_id"],
                        title=rule["title"],
                        effective_fy=rule["effective_fy"],
                        category=rule["category"],
                        text=rule["text"],
                        score=round(score, 4),
                    )
                )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


class FamilyPortfolioStore:
    """Read-only lookup store for structured family member and FD facts."""

    def __init__(self, portfolio_path: Path) -> None:
        self.data: dict[str, Any] = json.loads(portfolio_path.read_text(encoding="utf-8"))
        self.members_by_id = {m["member_id"]: m for m in self.data["members"]}
        self.fds_by_id = {f["fd_id"]: f for f in self.data["fixed_deposits"]}

    def get_member(self, member_id: str) -> dict[str, Any] | None:
        return self.members_by_id.get(member_id)

    def get_fd(self, fd_id: str) -> dict[str, Any] | None:
        return self.fds_by_id.get(fd_id)

    def find_member_by_relation_or_name(self, token: str) -> dict[str, Any] | None:
        needle = token.lower().strip()
        for m in self.data["members"]:
            if needle in m["name"].lower() or needle == m["relation"].lower():
                return m
        alias_map = {
            "wife": "spouse",
            "husband": "spouse",
            "mother": "parent",
            "mom": "parent",
            "father": "parent",
            "dad": "parent",
            "son": "adult_child",
            "daughter": "minor_child",
            "minor": "minor_child",
        }
        mapped = alias_map.get(needle)
        if mapped:
            for m in self.data["members"]:
                if m["relation"] == mapped:
                    return m
        return None
