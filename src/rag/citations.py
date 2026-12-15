"""
Citation & Source Provenance Module for Financial RAG (Stage 5)
===============================================================
Extracts, formats, and programmatically verifies citations for generated answers.

Rules:
  - All citation fields (company, filing year, section, pages, chunk_id) are derived
    EXCLUSIVELY from retrieved chunk metadata.
  - Never trusts LLM-invented page numbers or section titles.
  - Maps inline [Evidence N] tags to verified structured Citation objects.
"""

import re
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

try:
    from rag.evidence import EvidencePack, EvidenceItem
except ImportError:
    from src.rag.evidence import EvidencePack, EvidenceItem


@dataclass
class Citation:
    """A verified, programmatically resolved citation linking an answer claim to source evidence."""
    evidence_index: int
    company: str
    document_year: int
    financial_year: Optional[int]
    document_type: str
    pages: List[int]
    section: str
    chunk_id: str
    source_file: Optional[str]
    formatted_citation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CitationResolver:
    """
    Resolves evidence references in generated text to structured, metadata-grounded citations.
    """

    @staticmethod
    def format_single_citation(item: EvidenceItem, index: int) -> str:
        """
        Creates standard financial citation string:
        e.g. [Apple, 2023 Form 10-K, p. 23, Section: Item 7. MD&A]
        """
        pages_str = ", ".join(f"p. {p}" for p in item.pages) if item.pages else "p. N/A"
        return f"[{item.company}, {item.document_year} Form 10-K, {pages_str}, Section: {item.section}]"

    @classmethod
    def resolve_citations(
        cls,
        answer: str,
        evidence_pack: EvidencePack
    ) -> tuple[str, List[Citation]]:
        """
        Inspects generated answer for evidence references, builds verified citation objects,
        and optionally standardizes the formatted answer text.

        Returns:
            Tuple of:
              - updated_answer: answer text with standardized citation markers
              - citations: list of structured Citation objects
        """
        if not evidence_pack.has_evidence:
            return answer, []

        # Find all [Evidence N] or [Evidence #N] markers in the answer
        referenced_indices = set()
        matches = re.findall(r"\[Evidence\s*#?(\d+)\]", answer, re.IGNORECASE)
        for m in matches:
            idx = int(m)
            if 1 <= idx <= len(evidence_pack.evidence):
                referenced_indices.add(idx)

        # If LLM didn't emit [Evidence N] but generated an answer, default to citing the top evidence chunk(s)
        if not referenced_indices and "couldn't find sufficient evidence" not in answer.lower():
            # Cite rank 1 by default
            referenced_indices.add(1)

        resolved_citations: List[Citation] = []
        for idx in sorted(list(referenced_indices)):
            item = evidence_pack.evidence[idx - 1]
            formatted = cls.format_single_citation(item, idx)
            cit = Citation(
                evidence_index=idx,
                company=item.company,
                document_year=item.document_year,
                financial_year=item.financial_year,
                document_type="Form 10-K",
                pages=list(item.pages),
                section=item.section,
                chunk_id=item.chunk_id,
                source_file=item.source_file,
                formatted_citation=formatted
            )
            resolved_citations.append(cit)

        return answer, resolved_citations
