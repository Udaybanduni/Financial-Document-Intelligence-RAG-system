"""
Company Comparison View (Stage 10 - Redesigned)
================================================
Enterprise interface for deterministic multi-company financial comparisons connecting
directly to the frozen Stage 6 MultiCompanyComparator. Strict evidence isolation guaranteed.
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
from src.app.services.comparison_service import ComparisonService
from src.app.formatters.comparison import ComparisonFormatter
from src.app.state.session_state import SessionStateManager
from ui.components.header import render_header
from ui.components.tables import render_styled_table
from ui.components.charts import render_comparison_bar_chart
from ui.components.empty_state import render_empty_state
from ui.components.status_card import render_status_card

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
    "Apple (Unresolved Unit Demo)",
    "Apple (Incompatible Units Demo)",
    "Apple (Ambiguous Evidence Demo)"
]

COMPARISON_TYPE_OPTIONS = [
    "Absolute Value",
    "Growth",
    "Multi-Year Trend"
]

YEAR_OPTIONS = [2021, 2022, 2023, 2024, 2025, 2026, 2011, 2012]

_comparison_service = ComparisonService()


def render_company_comparison() -> None:
    """Renders the redesigned symmetrical multi-company comparison interface."""
    if st is None:
        return

    # Header with Eyebrow and Subtitle
    render_header(
        title="Company Comparison",
        subtitle="Side-by-side financial metric benchmarking with strict company provenance isolation.",
        eyebrow="FINANCIAL DOCUMENT INTELLIGENCE",
        tag="Stage 6 Active"
    )

    SessionStateManager.init()

    current_a = SessionStateManager.get_comparison_company_a()
    current_b = SessionStateManager.get_comparison_company_b()
    current_metric = SessionStateManager.get_comparison_metric()
    current_years = SessionStateManager.get_comparison_years()
    current_type = SessionStateManager.get_comparison_type()

    # Comparison Configuration Card
    with st.container():
        st.markdown(
            """
            <div class="panel-card" style="margin-bottom: 0.8rem;">
                <div class="panel-card-header">
                    <div class="panel-card-title">⚖️ Comparison Setup</div>
                    <span class="badge-pill badge-cyan">Isolated Provenance</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Symmetrical Company Selection Row
        col_comp_a, col_vs, col_comp_b = st.columns([1.2, 0.3, 1.2])

        with col_comp_a:
            idx_a = COMPANY_OPTIONS.index(current_a) if current_a in COMPANY_OPTIONS else 0
            selected_a = st.selectbox("Company A", options=COMPANY_OPTIONS, index=idx_a)

        with col_vs:
            st.markdown(
                """
                <div style="text-align: center; padding-top: 1.8rem; font-weight: 800; color: #38BDF8; font-size: 1.1rem;">
                    VS
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_comp_b:
            idx_b = COMPANY_OPTIONS.index(current_b) if current_b in COMPANY_OPTIONS else 1
            selected_b = st.selectbox("Company B", options=COMPANY_OPTIONS, index=idx_b)

        # Metric, Type, and Years Controls
        c_m, c_t, c_y = st.columns([1, 1, 1.2])
        with c_m:
            idx_m = SUPPORTED_METRICS.index(current_metric) if current_metric in SUPPORTED_METRICS else 0
            selected_metric = st.selectbox("Metric", options=SUPPORTED_METRICS, index=idx_m)

        with c_t:
            idx_t = COMPARISON_TYPE_OPTIONS.index(current_type) if current_type in COMPARISON_TYPE_OPTIONS else 0
            selected_type = st.selectbox("Comparison Mode", options=COMPARISON_TYPE_OPTIONS, index=idx_t)

        with c_y:
            default_years = [y for y in current_years if y in YEAR_OPTIONS] or [2023, 2024]
            selected_years = st.multiselect("Fiscal Years", options=YEAR_OPTIONS, default=default_years)

        col_btn, _ = st.columns([1.5, 3])
        with col_btn:
            compare_btn = st.button("Compare Companies", type="primary", use_container_width=True)

    if compare_btn:
        if selected_a.startswith("---") or selected_b.startswith("---"):
            st.warning("Please select valid corporate entities.")
            return

        if not selected_years:
            st.warning("Please select at least one financial year.")
            return

        SessionStateManager.set_comparison_company_a(selected_a)
        SessionStateManager.set_comparison_company_b(selected_b)
        SessionStateManager.set_comparison_metric(selected_metric)
        SessionStateManager.set_comparison_type(selected_type)
        SessionStateManager.set_comparison_years(selected_years)

        with st.spinner(f"Comparing {selected_a} vs {selected_b} via Stage 6 comparator..."):
            response = _comparison_service.compare(
                company_a=selected_a,
                company_b=selected_b,
                metric=selected_metric,
                years=selected_years,
                comparison_type=selected_type
            )
            SessionStateManager.set_last_comparison_result(response)

    # Render Result or Empty State
    active_result = SessionStateManager.get_last_comparison_result()
    if active_result is not None:
        _render_comparison_result_redesigned(active_result, selected_a, selected_b, selected_metric)
    else:
        render_empty_state(
            icon="⚖️",
            title="No comparison computed yet",
            message="Select Company A and Company B above, choose a financial metric, and click 'Compare Companies'."
        )


def _render_comparison_result_redesigned(
    res: Dict[str, Any],
    comp_a: str,
    comp_b: str,
    metric: str
) -> None:
    """Renders symmetrical KPI results, comparative charts, and multi-year tables."""
    status = res.get("status", "error")
    narrative = res.get("narrative_summary", "")
    calc_records = res.get("calculation_records", [])
    extracted_vals = res.get("extracted_values", [])
    comp_table = res.get("comparison_table", [])
    growth_table = res.get("growth_comparison_table", [])
    provenance = res.get("citations", [])

    # 1. Input Safeguard Refusal (e.g. Apple vs Apple)
    if status == "invalid_input":
        render_status_card(
            title="Invalid Comparison Setup",
            message=narrative or "A company cannot be compared against itself. Select two distinct corporations.",
            status_type="warning"
        )
        return

    # 2. Missing Evidence Refusal
    if status == "missing" or res.get("missing_evidence_state"):
        m_state = res.get("missing_evidence_state", {})
        render_status_card(
            title="Insufficient Comparative Evidence",
            message=f"{m_state.get('details', narrative) if isinstance(m_state, dict) else narrative} (Stage 6 Refusal Enforced)",
            status_type="warning"
        )
        return

    # 3. Calculation / Incompatible Unit Refusal
    if status in ["error", "incompatible_units", "unresolved_units"]:
        render_status_card(
            title="Unit Incompatibility Safeguard",
            message=narrative or "Comparing metrics with differing or unresolvable units was refused by Stage 6.",
            status_type="error"
        )
        return

    # 4. Success State — Render Results
    st.markdown(
        """
        <div style="margin: 1.5rem 0 0.5rem 0;">
            <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38BDF8;">
                COMPARATIVE OUTCOME
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 4.1 Symmetrical Side-by-Side KPI Cards
    if comp_table:
        latest_row = comp_table[-1]
        val_a = latest_row.get(comp_a)
        val_b = latest_row.get(comp_b)
        diff = latest_row.get("difference")
        ratio = latest_row.get("ratio")
        unit = latest_row.get("unit", "$M")
        yr = latest_row.get("financial_year", 2024)

        col_a_card, col_vs_card, col_b_card = st.columns([1.2, 1, 1.2])

        with col_a_card:
            str_a = f"{val_a:,.2f} {unit}" if val_a is not None else "N/A"
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 3px solid #38BDF8;">
                    <div class="kpi-label">{comp_a} (FY{yr})</div>
                    <div class="kpi-value" style="color: #38BDF8;">{str_a}</div>
                    <div class="kpi-subtext">{metric} Direct Disclosure</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_vs_card:
            if diff is not None:
                adv_lead = comp_a if diff >= 0 else comp_b
                diff_str = f"{abs(diff):+,.2f} {unit}"
                ratio_str = f"Ratio: {ratio:.2f}x" if ratio is not None else ""
                st.markdown(
                    f"""
                    <div class="kpi-card" style="text-align: center; border-color: #818CF8;">
                        <div class="kpi-label">Variance Delta</div>
                        <div class="kpi-value" style="font-size: 1.45rem; color: #818CF8;">{diff_str}</div>
                        <div class="kpi-subtext"><strong>{adv_lead}</strong> advantage | {ratio_str}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with col_b_card:
            str_b = f"{val_b:,.2f} {unit}" if val_b is not None else "N/A"
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 3px solid #818CF8;">
                    <div class="kpi-label">{comp_b} (FY{yr})</div>
                    <div class="kpi-value" style="color: #818CF8;">{str_b}</div>
                    <div class="kpi-subtext">{metric} Direct Disclosure</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # 4.2 Grouped Comparison Chart
    if comp_table:
        st.markdown(
            """
            <div class="panel-card" style="margin-top: 1rem;">
                <div class="panel-card-header">
                    <div class="panel-card-title">📊 Multi-Year Comparison Chart</div>
                    <span class="badge-pill badge-cyan">Visual Benchmark</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        render_comparison_bar_chart(comp_table, comp_a, comp_b, metric)

    # 4.3 Multi-Year Comparison Table
    if comp_table:
        st.markdown(
            """
            <div class="panel-card" style="margin-top: 1rem;">
                <div class="panel-card-header">
                    <div class="panel-card-title">📋 Multi-Year Head-to-Head Table</div>
                    <span class="badge-pill badge-neutral">Stage 6 Verified</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        df_comp = ComparisonFormatter.format_comparison_table(comp_table, comp_a, comp_b)
        render_styled_table(df_comp)

    # 4.4 Growth Comparison Table (if available)
    if growth_table:
        with st.expander("📈 View Year-over-Year Growth Comparison", expanded=False):
            df_growth = ComparisonFormatter.format_growth_table(growth_table, comp_a, comp_b)
            render_styled_table(df_growth)

    # 4.5 SEC Provenance Matrix
    if provenance:
        with st.expander("📑 View Grounded SEC Provenance (Isolated Evidence)", expanded=False):
            df_prov = ComparisonFormatter.format_provenance_table(provenance)
            render_styled_table(df_prov)


if __name__ == "__main__":
    render_company_comparison()
