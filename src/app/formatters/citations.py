"""
Citation & Provenance Formatters (Stage 10)
===========================================
Formats SEC chunk citations, section tags, page anchors, and evidence cards.
"""

from typing import Dict, Any, List, Optional
import pandas as pd


class CitationFormatter:
    """
    Renders structured provenance citations into clean UI badges, table views, and markdown cards.
    """

    @staticmethod
    def format_citation_string(citation: Dict[str, Any]) -> str:
        """
        Builds a single-line provenance tag:
        [Apple | FY2023 | Note 3 - Earnings Per Share | Page 38 | Chunk: apple_2023_p38_c088]
        """
        comp = citation.get("company", "Unknown")
        year = citation.get("financial_year") or citation.get("document_year") or "N/A"
        sec = citation.get("section") or "Item 8"
        pages = citation.get("pages", [])
        page_str = f"Page {pages[0]}" if pages else "Page N/A"
        cid = citation.get("chunk_id", "N/A")

        return f"[{comp} | FY{year} | {sec} | {page_str} | Chunk: {cid}]"

    @staticmethod
    def render_evidence_markdown(item: Dict[str, Any], index: int = 1) -> str:
        """
        Renders an evidence chunk into an expandable markdown card with metadata badges.
        """
        comp = item.get("company", "Unknown")
        fin_yr = item.get("financial_year", "N/A")
        doc_yr = item.get("document_year", fin_yr)
        sec = item.get("section", "Item 8")
        pages = item.get("pages", [])
        page_str = ", ".join(str(p) for p in pages) if pages else "N/A"
        cid = item.get("chunk_id", "N/A")
        src_file = item.get("source_file", "N/A")
        rerank_score = item.get("rerank_score")
        score_str = f" | Rerank Score: `{rerank_score:.3f}`" if rerank_score is not None else ""
        text = item.get("text", item.get("snippet", "")).strip()

        header = (
            f"**Evidence #{index}**: `{comp}` (FY{fin_yr} / Doc {doc_yr}) • "
            f"**File**: `{src_file}` • **Section**: `{sec}` • **Page**: `{page_str}` • **ID**: `{cid}`{score_str}"
        )

        return f"{header}\n\n> {text}\n"

    @staticmethod
    def citations_to_dataframe(citations: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Converts list of citation dicts into a structured DataFrame for table rendering.
        """
        rows = []
        for idx, c in enumerate(citations, start=1):
            pages = c.get("pages", [])
            page_str = ", ".join(str(p) for p in pages) if pages else "N/A"
            rows.append({
                "#": idx,
                "Company": c.get("company", "N/A"),
                "Financial Year": c.get("financial_year", "N/A"),
                "Document Year": c.get("document_year", "N/A"),
                "Section": c.get("section", "Item 8"),
                "Page(s)": page_str,
                "Chunk ID": c.get("chunk_id", "N/A"),
                "Source Document": c.get("source_file", "N/A")
            })
        return pd.DataFrame(rows)
