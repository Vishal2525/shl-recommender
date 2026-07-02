"""
Retrieval over the SHL catalog.

Design choice: BM25 (via rank_bm25) rather than embeddings.
- The catalog is small-to-medium (~370 items) and mostly short technical
  names/descriptions ("Java 8", "SQL", "OPQ32r") -- exactly the regime where
  lexical/keyword matching is strong and embeddings add latency + an extra
  paid API dependency for little recall gain.
- BM25 is deterministic, fast (<10ms for this corpus size), and needs no
  network call -- important given the 30s per-call timeout budget, most of
  which we want to spend on the LLM call, not on retrieval infra.
- We layer a light rule-based boost for test-type keywords (e.g. "personality"
  -> boost P-type items) since single-letter codes like "P" or "K" carry no
  lexical signal BM25 can use directly.
"""
import re

from rank_bm25 import BM25Okapi

from app.catalog import Assessment

_TOKEN_RE = re.compile(r"[a-z0-9+.#]+")

TEST_TYPE_KEYWORDS = {
    "A": ["ability", "aptitude", "cognitive", "reasoning", "numerical", "verbal", "inductive", "deductive"],
    "B": ["situational", "judgement", "judgment", "biodata", "sjt"],
    "C": ["competency", "competencies", "competence"],
    "D": ["development", "360", "feedback"],
    "E": ["exercise", "assessment center", "in-basket", "inbasket"],
    "K": ["knowledge", "skill", "skills", "technical", "coding", "programming", "language"],
    "P": ["personality", "behavior", "behaviour", "opq", "trait", "style"],
    "S": ["simulation", "simulator", "job simulation"],
}


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class CatalogIndex:
    def __init__(self, assessments: list[Assessment]):
        self.assessments = assessments
        self._corpus_tokens = [tokenize(a.as_text()) for a in assessments]
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None

    def _test_type_boost(self, query_lower: str, assessment: Assessment) -> float:
        boost = 0.0
        for code, keywords in TEST_TYPE_KEYWORDS.items():
            if code not in assessment.test_type:
                continue
            if any(kw in query_lower for kw in keywords):
                boost += 1.5
        return boost

    def search(self, query: str, top_k: int = 15) -> list[Assessment]:
        if not self._bm25 or not query.strip():
            return []
        query_lower = query.lower()
        tokens = tokenize(query)
        scores = self._bm25.get_scores(tokens)
        scored = []
        for assessment, score in zip(self.assessments, scores):
            total = score + self._test_type_boost(query_lower, assessment)
            if total > 0:
                scored.append((total, assessment))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [a for _, a in scored[:top_k]]

    def find_by_name(self, name: str) -> Assessment | None:
        name_lower = name.lower().strip()
        for a in self.assessments:
            if a.name.lower() == name_lower:
                return a
        # loose contains-match fallback for things like "OPQ" -> "OPQ32r"
        for a in self.assessments:
            if name_lower in a.name.lower() or a.name.lower() in name_lower:
                return a
        return None
