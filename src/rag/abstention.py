"""
Abstention & Low-Evidence Guardrails Module for Financial RAG (Stage 5)
======================================================================
Detects ungrounded questions, zero-evidence retrievals, company mismatches,
or weak semantic overlap to prevent LLM hallucinations.

Enforces:
  "I couldn't find sufficient evidence in the indexed documents to answer this reliably."
"""

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any

try:
    from rag.evidence import EvidencePack
    from rag.query_processor import ParsedQuery
    from rag.metadata_catalog import CorpusMetadataCatalog
except ImportError:
    from src.rag.evidence import EvidencePack
    from src.rag.query_processor import ParsedQuery
    from src.rag.metadata_catalog import CorpusMetadataCatalog

STANDARD_ABSTENTION_MESSAGE = "I couldn't find sufficient evidence in the indexed documents to answer this reliably."


@dataclass
class AbstentionDecision:
    """Structured decision detailing whether and why retrieval should abstain."""
    should_abstain: bool
    reason: Optional[str]
    evidence_count: int
    max_relevance_score: Optional[float]
    filters_applied: Dict[str, Any]
    fallback_used: bool
    message: str = STANDARD_ABSTENTION_MESSAGE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AbstentionGuard:
    """
    Evaluates an EvidencePack and ParsedQuery to determine if the QA engine
    should safely abstain before or after generation.
    """

    def __init__(self, min_rerank_score: float = -4.0, catalog: Optional[CorpusMetadataCatalog] = None):
        self.min_rerank_score = min_rerank_score
        self.catalog = catalog or CorpusMetadataCatalog.get_instance()

    def check(self, pack: EvidencePack, parsed_query: Optional[ParsedQuery] = None) -> AbstentionDecision:
        """
        Assesses evidence adequacy.
        """
        filters_dict = pack.filters or {}
        fallback_used = pack.fallback_used

        # 0. Unknown / Unindexed Company Guard
        if parsed_query and parsed_query.unknown_company:
            return AbstentionDecision(
                should_abstain=True,
                reason=f"Company '{parsed_query.unknown_company}' is not in the indexed SEC Form 10-K corpus (covers 11 companies).",
                evidence_count=pack.evidence_count,
                max_relevance_score=pack.max_rerank_score,
                filters_applied=filters_dict,
                fallback_used=fallback_used
            )

        # 0b. Dynamic Year Guard (Verifies against dynamically indexed corpus years)
        target_co = parsed_query.company if parsed_query else None
        if parsed_query and parsed_query.years:
            for yr in parsed_query.years:
                if not self.catalog.is_year_represented(yr, company=target_co):
                    min_y, max_y = self.catalog.get_valid_year_range(company=target_co)
                    range_str = f"({min_y}–{max_y})" if min_y and max_y else ""
                    return AbstentionDecision(
                        should_abstain=True,
                        reason=f"Requested year {yr} is not represented in the indexed SEC Form 10-K corpus {range_str}.",
                        evidence_count=pack.evidence_count,
                        max_relevance_score=pack.max_rerank_score,
                        filters_applied=filters_dict,
                        fallback_used=fallback_used
                    )
        elif parsed_query and parsed_query.financial_year:
            yr = parsed_query.financial_year
            if not self.catalog.is_year_represented(yr, company=target_co):
                min_y, max_y = self.catalog.get_valid_year_range(company=target_co)
                range_str = f"({min_y}–{max_y})" if min_y and max_y else ""
                return AbstentionDecision(
                    should_abstain=True,
                    reason=f"Requested fiscal year {yr} is not represented in the indexed SEC Form 10-K corpus {range_str}.",
                    evidence_count=pack.evidence_count,
                    max_relevance_score=pack.max_rerank_score,
                    filters_applied=filters_dict,
                    fallback_used=fallback_used
                )

        # 1. Zero evidence chunks
        if not pack.has_evidence or pack.evidence_count == 0:
            return AbstentionDecision(
                should_abstain=True,
                reason="No evidence chunks were retrieved from the corpus matching query constraints.",
                evidence_count=0,
                max_relevance_score=None,
                filters_applied=filters_dict,
                fallback_used=fallback_used
            )

        # 2. Target Company Mismatch Guard
        # If user explicitly requested Company X, at least one top evidence chunk must be Company X
        target_company = None
        if parsed_query and parsed_query.company:
            target_company = parsed_query.company
        elif pack.parsed_query and pack.parsed_query.get("company"):
            target_company = pack.parsed_query["company"]

        if target_company:
            matching_company_chunks = [
                e for e in pack.evidence
                if e.company.lower() == target_company.lower()
            ]
            if not matching_company_chunks:
                return AbstentionDecision(
                    should_abstain=True,
                    reason=f"Retrieved evidence does not contain disclosures for requested company '{target_company}'.",
                    evidence_count=pack.evidence_count,
                    max_relevance_score=pack.max_rerank_score,
                    filters_applied=filters_dict,
                    fallback_used=fallback_used
                )

        # 3. Severe score degradation (Cross-Encoder score below rejection threshold)
        if pack.max_rerank_score is not None and pack.max_rerank_score < self.min_rerank_score:
            return AbstentionDecision(
                should_abstain=True,
                reason=f"Top candidate relevance score ({pack.max_rerank_score}) falls below reliability threshold ({self.min_rerank_score}).",
                evidence_count=pack.evidence_count,
                max_relevance_score=pack.max_rerank_score,
                filters_applied=filters_dict,
                fallback_used=fallback_used
            )

        return AbstentionDecision(
            should_abstain=False,
            reason=None,
            evidence_count=pack.evidence_count,
            max_relevance_score=pack.max_rerank_score,
            filters_applied=filters_dict,
            fallback_used=fallback_used,
            message=""
        )
