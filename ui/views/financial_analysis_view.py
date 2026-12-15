"""
Financial Analysis View (Stage 10 - Redesigned)
================================================
Enterprise interface for deterministic multi-year financial analytics connecting directly
to the frozen Stage 6 FinancialAnalyticsEngine (100% presentation-only: zero UI arithmetic).
"""

import sys
import os
from typing import Dict, Any, List, Optional
import pandas as pd

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if _repo_root not in sys.path:
    sys.path.insert(1, _repo_root)

try:
    import streamlit as st
except ImportError:
    st = None

from src.app.config import SUPPORTED_COMPANIES, SUPPORTED_METRICS
from src.app.services.analytics_service import AnalyticsService
from src.app.formatters.financial import FinancialFormatter
from src.app.state.session_state import AppState, SessionStateManager
from ui.components.header import render_header
from ui.components.tables import render_styled_table
from ui.components.kpi_cards import render_kpi_card, render_featured_kpi
from ui.components.charts import render_metric_trend_chart
from ui.components.empty_state import render_empty_state
from ui.components.status_card import render_status_card

# Curated company list including real corpus companies and dedicated safeguard fixtures
COMPANY_OPTIONS = [
    "Apple",
    "Microsoft",
    "Alphabet",
    "Tesla",
    "Nvidia",
    "Amazon",
    "Meta",
    "Berkshire",
    "CocaCola",
    "Walmart",
    "jpMorgan",
    "--- Safeguard & Refusal Fixtures ---",
    "Apple (Zero-Base Demo)",
    "Apple (Zero-Revenue Margin Demo)",
    "Apple (Non-Positive CAGR Demo)",
    "Apple (Unresolved Unit Demo)",
    "Apple (Ambiguous Evidence Demo)"
]

ANALYSIS_TYPE_OPTIONS = [
    "Year-over-Year Growth",
    "Absolute Change",
    "Multi-Year Trend",
    "Gross Margin",
    "Operating Margin",
    "Net Margin",
    "CAGR"
]

YEAR_OPTIONS = [2021, 2022, 2023, 2024, 2025, 2026, 2011, 2012]

_analytics_service = AnalyticsService()


def render_financial_analysis() -> None:
    """Renders the redesigned enterprise financial analytics interface."""
    if st is None:
        return

    # Header with Eyebrow and Subtitle
    render_header(
        title="Financial Analysis",
        subtitle="Deterministic financial calculations grounded in SEC 10-K evidence.",
        eyebrow="FINANCIAL DOCUMENT INTELLIGENCE",
        tag="Stage 6 Active"
    )

    SessionStateManager.init()

    current_company = SessionStateManager.get_selected_company()
    current_metric = SessionStateManager.get_selected_metric()
    current_analysis = SessionStateManager.get_selected_analysis()
    current_years = SessionStateManager.get_selected_analysis_years()

    # Analysis Configuration Card
    with st.container():
        st.markdown(
            """
            <div class="panel-card" style="margin-bottom: 0.8rem;">
                <div class="panel-card-header">
                    <div class="panel-card-title">⚙️ Analysis Configuration</div>
                    <span class="badge-pill badge-cyan">Deterministic Formulas</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            comp_idx = COMPANY_OPTIONS.index(current_company) if current_company in COMPANY_OPTIONS else 0
            selected_company = st.selectbox("Company", options=COMPANY_OPTIONS, index=comp_idx)

        with c2:
            m_idx = SUPPORTED_METRICS.index(current_metric) if current_metric in SUPPORTED_METRICS else 0
            selected_metric = st.selectbox("Financial Metric", options=SUPPORTED_METRICS, index=m_idx)

        with c3:
            a_idx = ANALYSIS_TYPE_OPTIONS.index(current_analysis) if current_analysis in ANALYSIS_TYPE_OPTIONS else 0
            selected_analysis = st.selectbox("Analysis Type", options=ANALYSIS_TYPE_OPTIONS, index=a_idx)

        default_years = [y for y in current_years if y in YEAR_OPTIONS] or [2023, 2024]
        selected_years = st.multiselect(
            "Reporting Fiscal Years",
            options=YEAR_OPTIONS,
            default=default_years,
            help="Select fiscal years to analyze (include 2011/2012 to test missing evidence safeguards)."
        )

        col_btn, _ = st.columns([1.5, 3])
        with col_btn:
            calc_btn = st.button("Calculate Analysis", type="primary", use_container_width=True)

    if calc_btn:
        if selected_company.startswith("---"):
            st.warning("Please select a valid enterprise or a test fixture.")
            return

        if not selected_years:
            st.warning("Please select at least one fiscal year.")
            return

        SessionStateManager.set_selected_company(selected_company)
        SessionStateManager.set_selected_metric(selected_metric)
        SessionStateManager.set_selected_analysis(selected_analysis)
        SessionStateManager.set_selected_analysis_years(selected_years)

        with st.spinner("Computing Stage 6 deterministic analytics..."):
            response = _analytics_service.analyze_parameters(
                company=selected_company,
                metric=selected_metric,
                analysis_type=selected_analysis,
                years=selected_years
            )
            SessionStateManager.set_last_analysis_result(response)

    # Render Result or Empty State
    active_result = SessionStateManager.get_last_analysis_result()
    if active_result is not None:
        _render_analysis_result_redesigned(active_result, selected_company, selected_metric)
    else:
        render_empty_state(
            icon="📈",
            title="No analysis yet",
            message="Select a company, metric and period above, then click 'Calculate Analysis'."
        )


def _render_analysis_result_redesigned(res: Dict[str, Any], company: str, metric: str) -> None:
    """Renders the calculation result, trend chart, calculation breakdown, and provenance."""
    status = res.get("status", "error")
    narrative = res.get("narrative_summary", "")
    calc_records = res.get("calculation_records", [])
    extracted_vals = res.get("extracted_values", [])
    missing_state = res.get("missing_evidence_state")
    ambiguous_state = res.get("ambiguous_extraction_state")

    # 1. Missing Evidence Refusal
    if status == "missing" or missing_state:
        render_status_card(
            title="Insufficient Financial Evidence",
            message=f"{missing_state.get('details', narrative) if missing_state else narrative} (Stage 6 Refusal Enforced)",
            status_type="warning"
        )
        return

    # 2. Ambiguous Evidence Refusal
    if status == "ambiguous" or ambiguous_state:
        render_status_card(
            title="Ambiguous Financial Evidence",
            message=f"{ambiguous_state.get('details', narrative) if ambiguous_state else narrative} (Stage 6 Refusal Enforced)",
            status_type="warning"
        )
        if extracted_vals:
            st.markdown("#### Conflicting Candidate Disclosures")
            df_cand = FinancialFormatter.format_historical_table(extracted_vals)
            render_styled_table(df_cand)
        return

    # 3. Calculation Safeguard Refusal
    if status == "error":
        render_status_card(
            title="Financial Calculation Safeguard Enforced",
            message=f"{narrative} (Deterministic guardrail aborted invalid calculation)",
            status_type="error"
        )
        return

    # 4. Successful Outcome
    st.markdown(
        """
        <div style="margin: 1.5rem 0 0.5rem 0;">
            <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38BDF8;">
                DETERMINISTIC RESULT
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 4.1 Featured KPI Card
    if calc_records:
        rec = calc_records[0]
        fmt = FinancialFormatter.format_calculation_record(rec)
        res_val = rec.get("result_value", 0.0)
        is_pos = res_val >= 0
        st.markdown(
            render_featured_kpi(
                label=f"{fmt['display_title']} ({company})",
                value=fmt["formatted_result"],
                detail=f"Formula: {fmt['formula']}",
                is_positive=is_pos
            ),
            unsafe_allow_html=True
        )
    elif extracted_vals:
        latest = extracted_vals[-1]
        val_str = FinancialFormatter.format_value_with_unit(latest.get("raw_value"), latest.get("unit"))
        st.markdown(
            render_featured_kpi(
                label=f"{metric} (FY{latest.get('financial_year', 'N/A')})",
                value=val_str,
                detail=f"Direct extraction from {latest.get('section', 'Item 8')}",
                is_positive=True
            ),
            unsafe_allow_html=True
        )

    # 4.2 Financial Trend Chart
    if extracted_vals and len(extracted_vals) >= 2:
        st.markdown(
            """
            <div class="panel-card" style="margin-top: 1rem;">
                <div class="panel-card-header">
                    <div class="panel-card-title">📈 Multi-Year Financial Trend</div>
                    <span class="badge-pill badge-cyan">Audited 10-K Data</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        years_list = [int(v.get("financial_year", 0)) for v in extracted_vals if v.get("financial_year")]
        vals_list = [float(v.get("raw_value", 0.0)) for v in extracted_vals if v.get("raw_value") is not None]
        render_metric_trend_chart(years=years_list, values=vals_list, metric_name=metric, company=company)

    # 4.3 Calculation Breakdown
    if calc_records:
        st.markdown(
            """
            <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #818CF8; margin: 1.2rem 0 0.5rem 0;">
                CALCULATION BREAKDOWN
            </div>
            """,
            unsafe_allow_html=True
        )
        rec = calc_records[0]
        operands = rec.get("operands", {})
        formula = rec.get("formula", "")
        ops_str = " | ".join([f"<strong>{k}</strong>: {v}" for k, v in operands.items()])

        st.markdown(
            f"""
            <div style="background: #182235; border: 1px solid #334155; border-radius: 8px; padding: 1.2rem 1.4rem; margin-bottom: 1rem;">
                <div style="font-size: 0.78rem; text-transform: uppercase; color: #94A3B8; font-weight: 700;">Formula Executed</div>
                <div style="font-family: var(--font-mono); color: #38BDF8; font-size: 1.05rem; margin: 0.3rem 0 0.6rem 0;">{formula}</div>
                <div style="font-size: 0.82rem; color: #CBD5E1;">{ops_str}</div>
                <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 0.5rem; font-style: italic;">{rec.get('explanation', '')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 4.4 Source Evidence (Input -> Formula -> Result -> Evidence)
    st.markdown(
        """
        <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38BDF8; margin: 1.2rem 0 0.5rem 0;">
            SOURCE EVIDENCE & PROVENANCE
        </div>
        """,
        unsafe_allow_html=True
    )

    if extracted_vals:
        with st.expander("🔎 View Grounded SEC Disclosures (Line Items)", expanded=True):
            df_hist = FinancialFormatter.format_historical_table(extracted_vals)
            render_styled_table(df_hist)

    provenance = res.get("citations", [])
    if provenance:
        with st.expander(f"📑 View SEC Citation Matrix ({len(provenance)} records)", expanded=False):
            df_prov = FinancialFormatter.format_provenance_table(provenance)
            render_styled_table(df_prov)


if __name__ == "__main__":
    render_financial_analysis()
