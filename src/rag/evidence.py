"""
EvidencePack Module for Financial RAG (Stage 5)
===============================================
Encapsulates all retrieved evidence, applied metadata filters, and query analysis
into a self-contained, structured schema before LLM invocation.

Can be inspected, verified, and tested independently of any LLM.
"""

import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

try:
    from rag.query_processor import ParsedQuery
    from rag.metadata_filter import RetrievalFilters
except ImportError:
    from src.rag.query_processor import ParsedQuery
    from src.rag.metadata_filter import RetrievalFilters


@dataclass
class EvidenceItem:
    """A single retrieved evidence chunk with complete source provenance."""
    chunk_id: str
    company: str
    document_year: int
    financial_year: Optional[int]
    section: str
    pages: List[int]
    text: str
    rerank_score: Optional[float] = None
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    source_file: Optional[str] = None
    rank: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidencePack:
    """
    Self-contained bundle of retrieved evidence and search metadata.
    Completely decoupled from LLM inference.
    """
    query: str
    parsed_query: Dict[str, Any]
    filters: Dict[str, Any]
    evidence: List[EvidenceItem] = field(default_factory=list)
    evidence_count: int = 0
    has_evidence: bool = False
    max_rerank_score: Optional[float] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None

    def format_context_for_prompt(self, max_tokens_estimate: int = 3500) -> str:
        """
        Formats evidence items into a clean, numbered context block for LLM prompting.
        Each chunk is clearly demarcated with source metadata for accurate citation.
        """
        if not self.evidence:
            return "NO EVIDENCE AVAILABLE IN INDEXED DOCUMENTS."

        blocks = []
        for idx, item in enumerate(self.evidence, start=1):
            pages_str = ", ".join(str(p) for p in item.pages) if item.pages else "N/A"
            fin_yr_str = str(item.financial_year) if item.financial_year else str(item.document_year)
            header = (
                f"[Evidence {idx}] | Company: {item.company} | Form 10-K Document Year: {item.document_year} "
                f"| Financial Year: {fin_yr_str} | Section: {item.section} | Page(s): {pages_str} | Chunk: {item.chunk_id}"
            )
            blocks.append(f"{header}\n{item.text.strip()}\n")

        return "\n" + ("=" * 70) + "\n" + "\n".join(blocks) + ("=" * 70)

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["evidence"] = [e.to_dict() for e in self.evidence]
        return res

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class EvidencePackBuilder:
    """
    Constructs an EvidencePack from retrieved candidates and active filters.
    """

    @staticmethod
    def build(
        query: str,
        parsed_query: ParsedQuery,
        filters: RetrievalFilters,
        raw_candidates: List[Dict[str, Any]]
    ) -> EvidencePack:
        items: List[EvidenceItem] = []
        max_score = None

        for rank, cand in enumerate(raw_candidates, start=1):
            # Parse page numbers safely
            pages: List[int] = []
            if cand.get("source_pages"):
                pages = [int(p) for p in cand["source_pages"]]
            elif cand.get("page_number") is not None:
                pages = [int(cand["page_number"])]

            score = cand.get("rerank_score")
            if score is None:
                score = cand.get("score")
            if score is not None:
                score_flt = round(float(score), 4)
                if max_score is None or score_flt > max_score:
                    max_score = score_flt
            else:
                score_flt = None

            item = EvidenceItem(
                chunk_id=cand.get("chunk_id", ""),
                company=cand.get("company", ""),
                document_year=int(cand.get("document_year", 0)),
                financial_year=int(cand["financial_year"]) if cand.get("financial_year") else None,
                section=cand.get("section_header", "Unknown"),
                pages=pages,
                text=cand.get("text", "").strip(),
                rerank_score=score_flt,
                dense_score=round(float(cand["dense_score"]), 4) if cand.get("dense_score") is not None else None,
                bm25_score=round(float(cand["bm25_score"]), 4) if cand.get("bm25_score") is not None else None,
                rrf_score=round(float(cand["rrf_score"]), 6) if cand.get("rrf_score") is not None else None,
                source_file=cand.get("source_file"),
                rank=rank
            )
            items.append(item)

        return EvidencePack(
            query=query,
            parsed_query=parsed_query.to_dict(),
            filters=filters.to_dict(),
            evidence=items,
            evidence_count=len(items),
            has_evidence=len(items) > 0,
            max_rerank_score=max_score,
            fallback_used=filters.fallback_used,
            fallback_reason=filters.fallback_reason
        )
