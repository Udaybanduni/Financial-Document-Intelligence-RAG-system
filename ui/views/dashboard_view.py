"""
Dashboard View (Stage 10 - Redesigned)
=======================================
Enterprise landing dashboard rendering dynamic corpus telemetry, company coverage,
interactive charts, and verified technical capabilities.
"""

import sys
import os

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if _repo_root not in sys.path:
    sys.path.insert(1, _repo_root)

from typing import Dict, Any, List
try:
    import streamlit as st
except ImportError:
    st = None

from src.app.services.dashboard_service import DashboardService
from ui.components.header import render_header
from ui.components.kpi_cards import render_kpi_grid
from ui.components.tables import render_styled_table
from ui.components.charts import render_company_chunks_bar_chart
from ui.components.badges import render_badge, render_severity_pill


def render_dashboard() -> None:
    """Renders the redesigned enterprise landing dashboard."""
    if st is None:
        return

    # Header with Eyebrow and Subtitle
    render_header(
        title="Dashboard",
        subtitle="Audited financial intelligence & multi-company SEC 10-K corpus overview.",
        eyebrow="FINANCIAL DOCUMENT INTELLIGENCE",
        tag="Stage 1–9 Frozen Core"
    )

    # 1. Top KPI Row (4 primary metrics requested)
    overview = DashboardService.get_corpus_overview()

    kpi_cards = [
        {
            "label": "Companies",
            "value": f"{overview.total_companies}",
            "subtext": "S&P 500 & Tech Leaders",
            "icon": "🏢"
        },
        {
            "label": "10-K Filings",
            "value": f"{overview.total_documents}",
            "subtext": "Audited Annual Reports",
            "icon": "📄"
        },
        {
            "label": "Pages Processed",
            "value": f"{overview.total_pages:,}",
            "subtext": "Structure-Aware Extraction",
            "icon": "📑"
        },
        {
            "label": "Indexed Chunks",
            "value": f"{overview.total_chunks:,}",
            "subtext": "Dual Dense + BM25 Indices",
            "icon": "🧩"
        }
    ]
    render_kpi_grid(kpi_cards)

    # 2. Main Analytics & Visuals (2 Columns: Coverage Summary vs Distribution Chart)
    coverage_df = DashboardService.get_coverage_dataframe()

    col_left, col_right = st.columns([1.1, 1.4])

    with col_left:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-card-header">
                    <div class="panel-card-title">🏢 Company Filing Overview</div>
                    <span class="badge-pill badge-neutral">11 Enterprises</span>
                </div>
                <div style="font-size: 0.82rem; color: #94A3B8; margin-bottom: 0.8rem;">
                    Full annual 10-K statements indexed across 2021–2024 reporting periods.
                </div>
                <div style="display: flex; flex-direction: column; gap: 0.5rem; font-size: 0.8rem;">
                    <div style="display: flex; justify-content: space-between; border-bottom: 1px solid rgba(51,65,85,0.4); padding-bottom: 0.35rem;">
                        <span style="color: #CBD5E1;">Tech Cohort</span>
                        <strong style="color: #F8FAFC;">Apple, Microsoft, Alphabet, Amazon, Meta, Nvidia</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; border-bottom: 1px solid rgba(51,65,85,0.4); padding-bottom: 0.35rem;">
                        <span style="color: #CBD5E1;">Industrial & Consumer</span>
                        <strong style="color: #F8FAFC;">Tesla, Walmart, CocaCola, Berkshire</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; padding-bottom: 0.2rem;">
                        <span style="color: #CBD5E1;">Financial Services</span>
                        <strong style="color: #F8FAFC;">JPMorgan Chase</strong>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_right:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-card-header">
                    <div class="panel-card-title">📊 Corpus Chunk Distribution</div>
                    <span class="badge-pill badge-cyan">13,390 Vectors</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        render_company_chunks_bar_chart(coverage_df)

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

    # 3. System Capabilities (6 cards)
    st.markdown(
        """
        <div style="margin: 0.8rem 0 0.6rem 0;">
            <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38BDF8;">
                PLATFORM ARCHITECTURE
            </div>
            <h3 style="font-size: 1.25rem; font-weight: 700; color: #F8FAFC; margin: 0.2rem 0 0.8rem 0;">
                Verified Core Capabilities
            </h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="capability-grid">
            <div class="capability-card">
                <div class="capability-card-title">🔎 Evidence-Grounded Q&A</div>
                <div class="capability-card-text">
                    Dense + sparse hybrid search with cross-encoder reranking, provenance verification, and strict abstention safeguards.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-card-title">📊 Deterministic Analytics</div>
                <div class="capability-card-text">
                    Authoritative financial calculations for YoY growth, margins, and CAGR executed strictly by frozen Stage 6 engines.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-card-title">⚖️ Multi-Company Comparison</div>
                <div class="capability-card-text">
                    Head-to-head enterprise evaluation with strict company evidence isolation and variance calculations.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-card-title">📈 Multi-Year Intelligence</div>
                <div class="capability-card-text">
                    Deterministic trajectory slope, turning point detection, and consistent trend classification across fiscal cycles.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-card-title">⚠️ Risk & Trend Detection</div>
                <div class="capability-card-text">
                    Atomic, elevated, and compound multi-factor risk signals classified using neutral, non-speculative disclosure telemetry.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-card-title">📚 Full SEC Provenance</div>
                <div class="capability-card-text">
                    Unbroken 14-field audit trail from source PDF pages, sections, chunk IDs, and raw text tokens to final outputs.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 4. Corpus Coverage Table (Clean table with Company | Filings | Pages | Years)
    st.markdown(
        """
        <div class="panel-card" style="margin-top: 1rem;">
            <div class="panel-card-header">
                <div class="panel-card-title">📋 Detailed Enterprise Coverage Matrix</div>
                <span class="badge-pill badge-green">36 Audited Reports</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    clean_table_df = coverage_df[[
        "Company", "SEC 10-K Filings", "Total Pages", "Indexed Chunks", "Financial Years Covered"
    ]].rename(columns={
        "SEC 10-K Filings": "10-K Filings",
        "Total Pages": "Pages",
        "Indexed Chunks": "Chunks",
        "Financial Years Covered": "Fiscal Years"
    })

    render_styled_table(clean_table_df, height=360)


if __name__ == "__main__":
    render_dashboard()
