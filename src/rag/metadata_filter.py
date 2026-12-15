"""
Metadata Filtering & Safe Fallback Module for Financial RAG (Stage 5)
=====================================================================
Transforms parsed user queries into rigorous metadata filters for Stage 4
retrieval, enforcing:
  1. Company isolation (prevents cross-company leakage)
  2. Financial-year vs Document-year awareness (allows comparative tables)
  3. Multi-year comparison support (does not choke on single year filter)
  4. Controlled fallback with provenance tracking if strict filtering yields empty results
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Callable

try:
    from rag.query_processor import ParsedQuery
except ImportError:
    from src.rag.query_processor import ParsedQuery


@dataclass
class RetrievalFilters:
    """Active filters applied during hybrid retrieval and provenance."""
    company_filter: Optional[str] = None
    year_filter: Optional[int] = None
    years_filter: List[int] = field(default_factory=list)
    section_filter: Optional[str] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MetadataFilterManager:
    """
    Constructs retrieval filters from ParsedQuery and handles controlled fallback.
    """

    @staticmethod
    def build_filters(parsed_query: ParsedQuery) -> RetrievalFilters:
        """
        Build initial metadata filters adhering to financial RAG rules.
        """
        company_filter = parsed_query.company

        # Section filter: only apply if explicitly specified
        section_filter = parsed_query.section

        # Year filtering logic
        year_filter: Optional[int] = None
        years_filter: List[int] = []

        if parsed_query.is_comparison or len(parsed_query.years) > 1:
            # Multi-year query: do not lock to a single year_filter
            # Leave year_filter None to allow retrieval across comparative years
            years_filter = list(parsed_query.years)
            year_filter = None
        elif parsed_query.financial_year is not None:
            # Single year query: target the financial year
            year_filter = parsed_query.financial_year
            years_filter = [parsed_query.financial_year]
        elif parsed_query.document_year is not None:
            year_filter = parsed_query.document_year
            years_filter = [parsed_query.document_year]

        return RetrievalFilters(
            company_filter=company_filter,
            year_filter=year_filter,
            years_filter=years_filter,
            section_filter=section_filter,
            fallback_used=False,
            fallback_reason=None
        )

    @staticmethod
    def execute_with_fallback(
        retrieval_fn: Callable[..., List[Dict[str, Any]]],
        query: str,
        initial_filters: RetrievalFilters,
        min_results: int = 1,
        **retrieval_kwargs
    ) -> tuple[List[Dict[str, Any]], RetrievalFilters]:
        """
        Executes retrieval using the supplied retrieval function and filters.
        If strict filters produce fewer than `min_results`, applies controlled
        fallback (relaxing section first, then year), but NEVER relaxes
        an explicitly detected company filter.
        """
        active_filters = RetrievalFilters(
            company_filter=initial_filters.company_filter,
            year_filter=initial_filters.year_filter,
            years_filter=list(initial_filters.years_filter),
            section_filter=initial_filters.section_filter,
            fallback_used=False,
            fallback_reason=None
        )

        # 1. Primary Attempt with full filters
        results = retrieval_fn(
            query=query,
            filter_company=active_filters.company_filter,
            filter_year=active_filters.year_filter,
            filter_section=active_filters.section_filter,
            **retrieval_kwargs
        )

        if len(results) >= min_results:
            return results, active_filters

        # 2. Fallback Step 1: Relax section filter if present
        if active_filters.section_filter is not None:
            active_filters.section_filter = None
            active_filters.fallback_used = True
            active_filters.fallback_reason = "Relaxed section filter due to insufficient candidates"
            results = retrieval_fn(
                query=query,
                filter_company=active_filters.company_filter,
                filter_year=active_filters.year_filter,
                filter_section=None,
                **retrieval_kwargs
            )
            if len(results) >= min_results:
                return results, active_filters

        # 3. Fallback Step 2: Relax year filter to capture comparative tables from subsequent filings
        if active_filters.year_filter is not None:
            prev_year = active_filters.year_filter
            active_filters.year_filter = None
            active_filters.fallback_used = True
            reason = f"Relaxed year filter ({prev_year}) to retrieve multi-year comparative disclosures"
            active_filters.fallback_reason = (
                f"{active_filters.fallback_reason}; {reason}"
                if active_filters.fallback_reason
                else reason
            )
            results = retrieval_fn(
                query=query,
                filter_company=active_filters.company_filter,
                filter_year=None,
                filter_section=None,
                **retrieval_kwargs
            )
            if len(results) >= min_results:
                return results, active_filters

        # Return whatever was found (even if empty); NEVER relax company filter
        return results, active_filters
