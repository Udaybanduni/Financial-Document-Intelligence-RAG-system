"""
Corpus Metadata Catalog & Dynamic Year Registry for Financial RAG
=================================================================
Dynamically inspects the indexed corpus (e.g. data/chunks/all_chunks.jsonl)
to discover available companies, document_years, and financial_years.

Removes any hardcoded year boundaries (e.g. 2018-2026).
Supports SEC Form 10-K 3-year comparative disclosures (lookback up to 2 years
prior to earliest filing's fiscal year).
"""

import os
import json
import logging
from dataclasses import dataclass, field
from typing import Set, Dict, Optional, List, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CorpusMetadataCatalog:
    """
    Catalog of dynamically derived metadata boundaries from the indexed SEC Form 10-K corpus.
    """
    companies: Set[str] = field(default_factory=set)
    document_years: Set[int] = field(default_factory=set)
    financial_years: Set[int] = field(default_factory=set)
    company_document_years: Dict[str, Set[int]] = field(default_factory=dict)
    company_financial_years: Dict[str, Set[int]] = field(default_factory=dict)
    comparative_lookback_years: int = 2

    _cached_instance: Optional["CorpusMetadataCatalog"] = None

    @classmethod
    def get_instance(cls, corpus_path: str = "data/chunks/all_chunks.jsonl") -> "CorpusMetadataCatalog":
        """Singleton accessor providing cached catalog instance."""
        if cls._cached_instance is None:
            cls._cached_instance = cls.load_from_corpus(corpus_path)
        return cls._cached_instance

    @classmethod
    def load_from_corpus(
        cls,
        corpus_path: str = "data/chunks/all_chunks.jsonl",
        comparative_lookback_years: int = 2
    ) -> "CorpusMetadataCatalog":
        """
        Dynamically scans corpus JSONL to extract exact companies, document years, and financial years.
        """
        companies: Set[str] = set()
        doc_years: Set[int] = set()
        fin_years: Set[int] = set()
        co_doc: Dict[str, Set[int]] = {}
        co_fin: Dict[str, Set[int]] = {}

        if not os.path.exists(corpus_path):
            logger.warning(f"Corpus path {corpus_path} not found; returning empty catalog.")
            return cls(
                companies=companies,
                document_years=doc_years,
                financial_years=fin_years,
                company_document_years=co_doc,
                company_financial_years=co_fin,
                comparative_lookback_years=comparative_lookback_years
            )

        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    c = json.loads(line)
                    co = c.get("company")
                    dy = c.get("document_year")
                    fy = c.get("financial_year")

                    if co:
                        companies.add(co)
                        if co not in co_doc:
                            co_doc[co] = set()
                        if co not in co_fin:
                            co_fin[co] = set()

                    if dy is not None:
                        dy_int = int(dy)
                        doc_years.add(dy_int)
                        if co:
                            co_doc[co].add(dy_int)

                    if fy is not None:
                        fy_int = int(fy)
                        fin_years.add(fy_int)
                        if co:
                            co_fin[co].add(fy_int)
                except Exception:
                    continue

        return cls(
            companies=companies,
            document_years=doc_years,
            financial_years=fin_years,
            company_document_years=co_doc,
            company_financial_years=co_fin,
            comparative_lookback_years=comparative_lookback_years
        )

    def is_year_represented(self, year: int, company: Optional[str] = None) -> bool:
        """
        Checks if a requested financial year is represented in the corpus.
        Considers direct financial_years, document_years, and comparative disclosures
        (up to comparative_lookback_years prior to earliest fiscal year).
        """
        if company and company in self.company_financial_years:
            fin_set = self.company_financial_years[company]
            doc_set = self.company_document_years.get(company, set())
            if year in fin_set or year in doc_set:
                return True
            if fin_set:
                min_yr = min(fin_set) - self.comparative_lookback_years
                max_yr = max(max(fin_set), max(doc_set) if doc_set else 0)
                return min_yr <= year <= max_yr
            return False

        # Global corpus check if no company is specified
        if year in self.financial_years or year in self.document_years:
            return True
        if self.financial_years:
            min_yr = min(self.financial_years) - self.comparative_lookback_years
            max_yr = max(max(self.financial_years), max(self.document_years) if self.document_years else 0)
            return min_yr <= year <= max_yr
        return False

    def get_valid_year_range(self, company: Optional[str] = None) -> Tuple[Optional[int], Optional[int]]:
        """Returns (min_year, max_year) available dynamically."""
        if company and company in self.company_financial_years and self.company_financial_years[company]:
            fin_set = self.company_financial_years[company]
            doc_set = self.company_document_years.get(company, set())
            min_y = min(fin_set) - self.comparative_lookback_years
            max_y = max(max(fin_set), max(doc_set) if doc_set else 0)
            return min_y, max_y

        if self.financial_years:
            min_y = min(self.financial_years) - self.comparative_lookback_years
            max_y = max(max(self.financial_years), max(self.document_years) if self.document_years else 0)
            return min_y, max_y

        return None, None
