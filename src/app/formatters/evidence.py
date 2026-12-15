"""
Evidence & Provenance Formatters (Stage 10 - Phase 6)
======================================================
Institutional dark presentation formatters for SEC audit evidence cards,
source anchors, calculation lineages, and retrieval telemetry.

Guarantees:
  - Preserves exact 12+ field audit metadata without fabrication.
  - Formats SOURCE, EVIDENCE, FINANCIAL VALUE, CALCULATION, and RETRIEVAL sections.
  - Fallback to "Not available" strictly when fields are genuinely absent.
"""

from typing import Dict, Any, List, Optional
import pandas as pd

try:
    from app.formatters.financial import FinancialFormatter
except ImportError:
    from src.app.formatters.financial import FinancialFormatter


class EvidenceFormatter:
    """
    Standardized presentation formatter rendering audit evidence items into
    expandable cards and overview summary tables.
    """

    @staticmethod
    def render_evidence_card_html(item: Dict[str, Any], index: int = 1) -> str:
        """
        Builds the 5-block institutional dark audit card specified in Stage 10 Phase 6.3:
          1. SOURCE metadata
          2. EVIDENCE snippet
          3. FINANCIAL VALUE
          4. CALCULATION lineage
          5. RETRIEVAL telemetry
        """
        comp = item.get("company") or "Not available"
        fin_yr = item.get("financial_year")
        doc_yr = item.get("document_year")
        fin_str = str(fin_yr) if fin_yr is not None else "Not available"
        doc_str = str(doc_yr) if doc_yr is not None else "Not available"
        sec = item.get("section") or "Not available"

        pages = item.get("pages", [])
        if isinstance(pages, list) and pages:
            page_str = ", ".join(str(p) for p in pages)
        elif pages is not None and str(pages).strip():
            page_str = str(pages)
        else:
            page_str = "Not available"

        cid = item.get("chunk_id") or "Not available"
        src_file = item.get("source_file") or "Not available"
        engine = item.get("source_engine") or "Corpus"

        # Evidence text
        text = item.get("text", "").strip()
        evidence_body = text if text else "Not available"

        # Financial values
        raw_token = item.get("raw_token") or "Not available"
        raw_val = item.get("raw_value")
        raw_val_str = f"{raw_val:,.2f}" if raw_val is not None else "Not available"
        unit = item.get("unit") or "Not available"
        norm_usd = item.get("normalized_usd")
        norm_str = f"${norm_usd:,.0f}" if norm_usd is not None else "Not available"
        metric_name = (item.get("metric") or "Not available").replace("_", " ").title()

        # Calculation records
        calc_recs = item.get("calculation_records", [])
        calc_blocks = []
        if calc_recs:
            for c in calc_recs:
                formula = c.get("formula") or "Not available"
                res_val = c.get("result_value")
                res_unit = c.get("result_unit", "")
                res_str = f"{res_val} {res_unit}".strip() if res_val is not None else "Not available"
                exp = c.get("formatted_explanation")
                calc_line = f"Formula: {formula} &nbsp;|&nbsp; Result: {res_str}"
                if exp:
                    calc_line += f"<br><span style='color: #64748B;'>Explanation: {exp}</span>"
                calc_blocks.append(calc_line)
        calc_html = "<br>".join(calc_blocks) if calc_blocks else "Not available"

        # Retrieval telemetry
        rank = item.get("rank")
        rerank = item.get("rerank_score")
        dense = item.get("dense_score")
        bm25 = item.get("bm25_score")

        retrieval_parts = []
        if rank is not None:
            retrieval_parts.append(f"Rank: <b>#{rank}</b>")
        if rerank is not None:
            retrieval_parts.append(f"Rerank Score: <b>{rerank:.4f}</b>")
        if dense is not None:
            retrieval_parts.append(f"Dense Score: <b>{dense:.4f}</b>")
        if bm25 is not None:
            retrieval_parts.append(f"BM25 Score: <b>{bm25:.2f}</b>")
        retrieval_html = " &nbsp;•&nbsp; ".join(retrieval_parts) if retrieval_parts else "Not available"

        html = f"""
<div style="background-color: #0F172A; border: 1px solid #1E293B; border-radius: 8px; padding: 1.2rem; margin-bottom: 1rem;">
  <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #1E293B; padding-bottom: 0.6rem; margin-bottom: 0.8rem;">
    <div style="font-weight: 700; color: #38BDF8; font-size: 0.95rem;">
      🔍 EVIDENCE RECORD #{index} <span style="font-size: 0.75rem; color: #94A3B8; font-weight: 400; margin-left: 0.5rem;">[{engine}]</span>
    </div>
    <div style="font-size: 0.75rem; color: #64748B; font-family: monospace;">
      ID: {cid}
    </div>
  </div>

  <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 0.8rem;">
    <!-- SOURCE BLOCK -->
    <div style="background: rgba(30, 41, 59, 0.4); padding: 0.8rem; border-radius: 6px; border-left: 3px solid #0284C7;">
      <div style="color: #94A3B8; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; margin-bottom: 0.4rem; letter-spacing: 0.05em;">Source Metadata</div>
      <div style="font-size: 0.82rem; line-height: 1.4; color: #E2E8F0;">
        <b>Company:</b> {comp}<br>
        <b>Financial Year:</b> FY{fin_str} &nbsp;|&nbsp; <b>Document Year:</b> {doc_str}<br>
        <b>Section:</b> {sec}<br>
        <b>Page:</b> {page_str}<br>
        <b>Source File:</b> <span style="font-family: monospace; color: #38BDF8;">{src_file}</span>
      </div>
    </div>

    <!-- FINANCIAL VALUE BLOCK -->
    <div style="background: rgba(30, 41, 59, 0.4); padding: 0.8rem; border-radius: 6px; border-left: 3px solid #10B981;">
      <div style="color: #94A3B8; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; margin-bottom: 0.4rem; letter-spacing: 0.05em;">Financial Values & Metric</div>
      <div style="font-size: 0.82rem; line-height: 1.4; color: #E2E8F0;">
        <b>Metric:</b> {metric_name}<br>
        <b>Raw Token:</b> <span style="font-family: monospace; color: #F59E0B;">{raw_token}</span><br>
        <b>Raw Value:</b> {raw_val_str} {unit}<br>
        <b>Normalized Value:</b> {norm_str}
      </div>
    </div>
  </div>

  <!-- EVIDENCE SNIPPET BLOCK -->
  <div style="background: rgba(15, 23, 42, 0.8); border: 1px solid #1E293B; border-radius: 6px; padding: 0.8rem; margin-bottom: 0.8rem;">
    <div style="color: #94A3B8; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; margin-bottom: 0.4rem; letter-spacing: 0.05em;">Verbatim SEC Disclosure Snippet</div>
    <div style="font-size: 0.82rem; color: #CBD5E1; line-height: 1.5; font-style: italic; border-left: 2px solid #64748B; padding-left: 0.8rem;">
      "{evidence_body}"
    </div>
  </div>

  <!-- CALCULATION & RETRIEVAL BLOCKS -->
  <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
    <div style="background: rgba(30, 41, 59, 0.3); padding: 0.6rem 0.8rem; border-radius: 6px; font-size: 0.78rem; color: #94A3B8;">
      <b style="color: #CBD5E1;">Calculation Lineage:</b><br>
      {calc_html}
    </div>
    <div style="background: rgba(30, 41, 59, 0.3); padding: 0.6rem 0.8rem; border-radius: 6px; font-size: 0.78rem; color: #94A3B8;">
      <b style="color: #CBD5E1;">Retrieval & Telemetry:</b><br>
      {retrieval_html}
    </div>
  </div>
</div>
"""
        return html

    @classmethod
    def format_evidence_overview_table(cls, items: List[Dict[str, Any]]) -> pd.DataFrame:
        """Formats summary table of evidence records for high-density terminal view."""
        cols = [
            "Company", "Financial Year", "Section", "Page",
            "Metric", "Raw Token", "Raw Value", "Unit",
            "Normalized USD", "Chunk ID", "Source File"
        ]
        if not items:
            return pd.DataFrame(columns=cols)

        rows = []
        for it in items:
            pages = it.get("pages", [])
            page_str = ", ".join(str(p) for p in pages) if isinstance(pages, list) else str(pages or "N/A")
            raw_v = it.get("raw_value")
            raw_str = f"{raw_v:,.2f}" if raw_v is not None else "N/A"
            norm_v = it.get("normalized_usd")
            norm_str = f"${norm_v:,.0f}" if norm_v is not None else "N/A"

            rows.append({
                "Company": it.get("company", "Unknown"),
                "Financial Year": it.get("financial_year", "N/A"),
                "Section": it.get("section", "N/A"),
                "Page": page_str or "N/A",
                "Metric": (it.get("metric") or "N/A").replace("_", " ").title(),
                "Raw Token": it.get("raw_token", "N/A"),
                "Raw Value": raw_str,
                "Unit": it.get("unit", "N/A"),
                "Normalized USD": norm_str,
                "Chunk ID": it.get("chunk_id", "N/A"),
                "Source File": it.get("source_file", "N/A")
            })

        return pd.DataFrame(rows)


# Backward compatibility alias
EvidenceFormatter.items_to_overview_table = EvidenceFormatter.format_evidence_overview_table

