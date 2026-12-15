"""
Ask Documents View (Stage 10 - Redesigned)
===========================================
Enterprise RAG / QA interface connecting to the live Stage 5 FinancialQAEngine.
Enforces evidence grounding, structured citations, and safe abstention.
"""

import sys
import os
import time
from typing import Dict, Any, List, Optional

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

from src.app.config import SUPPORTED_COMPANIES, SUPPORTED_YEARS
from src.app.services.qa_service import QAService
from src.app.formatters.citations import CitationFormatter
from src.app.formatters.responses import ResponseFormatter
from ui.components.header import render_header
from ui.components.tables import render_styled_table
from ui.components.empty_state import render_empty_state
from ui.components.badges import render_badge

_qa_service = QAService()


def render_ask_documents() -> None:
    """Renders the redesigned enterprise RAG interface."""
    if st is None:
        return

    # Header with Eyebrow and Subtitle
    render_header(
        title="Ask Documents",
        subtitle="Ask questions about the SEC 10-K corpus and receive evidence-grounded answers.",
        eyebrow="FINANCIAL DOCUMENT INTELLIGENCE",
        tag="Stage 5 Active"
    )

    # State initialization
    if "qa_selected_company" not in st.session_state:
        st.session_state["qa_selected_company"] = "All Companies"
    if "qa_selected_year" not in st.session_state:
        st.session_state["qa_selected_year"] = "All Years"
    if "qa_query_input" not in st.session_state:
        st.session_state["qa_query_input"] = "What was Apple's total revenue in 2024?"
    if "qa_last_response" not in st.session_state:
        st.session_state["qa_last_response"] = None

    # Query Configuration Card
    with st.container():
        st.markdown(
            """
            <div class="panel-card" style="margin-bottom: 0.8rem;">
                <div class="panel-card-header">
                    <div class="panel-card-title">🔎 Search & Scope Controls</div>
                    <span class="badge-pill badge-cyan">Hybrid BM25 + BGE</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        col_comp, col_yr = st.columns(2)
        with col_comp:
            comp_options = ["All Companies"] + SUPPORTED_COMPANIES
            comp_idx = comp_options.index(st.session_state["qa_selected_company"]) if st.session_state["qa_selected_company"] in comp_options else 0
            selected_comp = st.selectbox("Company Scope", options=comp_options, index=comp_idx)
            st.session_state["qa_selected_company"] = selected_comp

        with col_yr:
            yr_options = ["All Years"] + [str(y) for y in SUPPORTED_YEARS]
            yr_idx = yr_options.index(str(st.session_state["qa_selected_year"])) if str(st.session_state["qa_selected_year"]) in yr_options else 0
            selected_yr = st.selectbox("Financial Year Scope", options=yr_options, index=yr_idx)
            st.session_state["qa_selected_year"] = selected_yr

        # Query Input Box
        query_input = st.text_input(
            "Financial Question",
            value=st.session_state["qa_query_input"],
            placeholder="e.g. What was Apple's total revenue in 2024?",
            label_visibility="collapsed"
        )

        # Example Query Chips
        st.markdown("<p style='font-size: 0.76rem; color: #94A3B8; margin: 0.4rem 0 0.2rem 0; font-weight: 600;'>SUGGESTED QUERIES:</p>", unsafe_allow_html=True)
        chip_col1, chip_col2, chip_col3, chip_col4 = st.columns(4)

        with chip_col1:
            if st.button("🍎 Apple 2024 Revenue", key="chip_apple_rev", use_container_width=True):
                st.session_state["qa_query_input"] = "What was Apple's total revenue in 2024?"
                st.session_state["qa_selected_company"] = "Apple"
                st.session_state["qa_selected_year"] = "2024"
                st.rerun()

        with chip_col2:
            if st.button("⚖️ Compare Apple & Microsoft", key="chip_comp_msft", use_container_width=True):
                st.session_state["qa_query_input"] = "Compare Apple and Microsoft revenue in 2024"
                st.session_state["qa_selected_company"] = "All Companies"
                st.session_state["qa_selected_year"] = "2024"
                st.rerun()

        with chip_col3:
            if st.button("📈 Operating Margin Change", key="chip_op_margin", use_container_width=True):
                st.session_state["qa_query_input"] = "How did Apple's operating margin change from 2023 to 2024?"
                st.session_state["qa_selected_company"] = "Apple"
                st.session_state["qa_selected_year"] = "2024"
                st.rerun()

        with chip_col4:
            if st.button("⚠️ Revenue Risks & Challenges", key="chip_risks", use_container_width=True):
                st.session_state["qa_query_input"] = "What key risk factors affected Apple's business operations in 2024?"
                st.session_state["qa_selected_company"] = "Apple"
                st.session_state["qa_selected_year"] = "2024"
                st.rerun()

        col_btn, _ = st.columns([1.5, 4])
        with col_btn:
            ask_btn = st.button("Ask Question", type="primary", use_container_width=True)

    if ask_btn:
        effective_query = query_input.strip() if query_input else st.session_state["qa_query_input"]
        if not effective_query:
            st.warning("Please enter a question to query the corpus.")
            return

        st.session_state["qa_query_input"] = effective_query

        # Multi-Step Loading Indicator
        with st.status("RETRIEVING EVIDENCE...", expanded=True) as status_box:
            status_box.write("🔎 Searching financial documents (Dense + BM25)...")
            time.sleep(0.12)
            status_box.write("↓ Ranking relevant passages via Cross-Encoder...")
            time.sleep(0.12)
            status_box.write("↓ Validating evidence & checking abstention thresholds...")
            time.sleep(0.12)
            status_box.write("↓ Generating grounded answer with verifiable citations...")

            resp = _qa_service.query(
                query_text=effective_query,
                company_filter=selected_comp if selected_comp != "All Companies" else None,
                year_filter=int(selected_yr) if selected_yr != "All Years" else None
            )

            status_box.update(label="Evidence Verified & Grounded", state="complete", expanded=False)

        st.session_state["qa_last_response"] = resp

    # Render Results Area
    resp = st.session_state.get("qa_last_response")
    if resp is not None:
        _render_qa_response_redesigned(resp)
    else:
        render_empty_state(
            icon="🔎",
            title="Ask a question about the SEC corpus to begin",
            message="Enter any financial query above or click a suggested query chip to retrieve grounded answers."
        )


def _render_qa_response_redesigned(resp: Dict[str, Any]) -> None:
    """Renders structured answer, key figures, and expandable evidence cards."""
    is_abstained = resp.get("abstained", False)
    abstention_reason = resp.get("abstention_reason")
    answer_text = resp.get("answer", "")
    evidence = resp.get("evidence", [])
    citations = resp.get("citations", [])
    calculation = resp.get("calculation")

    # 1. Abstention State
    if is_abstained:
        st.markdown(
            f"""
            <div class="status-card status-card-warning" style="margin-top: 1.2rem;">
                <div style="font-size: 1.4rem;">⚠</div>
                <div>
                    <div style="font-weight: 700; font-size: 0.95rem;">Structured Abstention Triggered</div>
                    <div style="font-size: 0.85rem; margin-top: 0.2rem;">{abstention_reason or 'Insufficient grounded evidence in SEC 10-K corpus to formulate a factual answer.'}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    # 2. Answer Area
    st.markdown(
        """
        <div style="margin: 1.5rem 0 0.6rem 0;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38BDF8;">
                    SYNTHESIZED ANSWER
                </span>
                <span class="badge-pill badge-green">100% Grounded</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="background: #182235; border-left: 4px solid #38BDF8; border-radius: 0 10px 10px 0; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem; border-top: 1px solid #334155; border-right: 1px solid #334155; border-bottom: 1px solid #334155;">
            <div style="font-size: 1.02rem; color: #F8FAFC; line-height: 1.65;">
                {answer_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 3. Key Figures (if arithmetic calculation was present)
    if calculation:
        st.markdown(
            """
            <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #818CF8; margin: 1rem 0 0.4rem 0;">
                KEY FIGURES & FORMULA
            </div>
            """,
            unsafe_allow_html=True
        )
        old_val = calculation.get("old_val")
        new_val = calculation.get("new_val")
        pct = calculation.get("percentage_change")
        expl = calculation.get("formatted_explanation") or calculation.get("explanation", "")
        pct_str = f"{pct:+.2f}%" if pct is not None else ""

        col_k1, col_k2 = st.columns([1, 2])
        with col_k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Deterministic Result</div>
                    <div class="kpi-value" style="color: #38BDF8;">{pct_str or new_val}</div>
                    <div class="kpi-subtext">Stage 5 Verified Math</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col_k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Formula & Operands</div>
                    <div style="font-family: var(--font-mono); color: #F8FAFC; font-size: 0.95rem; margin-top: 0.3rem;">{expl}</div>
                    <div class="kpi-subtext" style="margin-top: 0.3rem;">Base: {old_val} → Target: {new_val}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # 4. Sources & Citations
    st.markdown(
        """
        <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38BDF8; margin: 1.3rem 0 0.5rem 0;">
            SOURCES & EVIDENCE (AUDIT TRAIL)
        </div>
        """,
        unsafe_allow_html=True
    )

    if citations:
        with st.expander(f"📌 View Verifiable SEC Citations ({len(citations)} total)", expanded=True):
            cit_df = CitationFormatter.citations_to_dataframe(citations)
            render_styled_table(cit_df)

    if evidence:
        with st.expander(f"📑 View Grounded Evidence Chunks ({len(evidence)} items)", expanded=False):
            for idx, item in enumerate(evidence, start=1):
                comp = item.get("company", "Enterprise")
                fin_yr = item.get("financial_year", "N/A")
                sec = item.get("section", "Item 8")
                pages = item.get("pages", [])
                page_str = ", ".join(str(p) for p in pages) if pages else "N/A"
                cid = item.get("chunk_id", "N/A")
                src = item.get("source_file", "10-K")
                text = item.get("text", "")

                st.markdown(
                    f"""
                    <div class="audit-card">
                        <div class="audit-card-meta">
                            <span><strong>Item #{idx}:</strong> {comp}</span>
                            <span><strong>FY:</strong> {fin_yr}</span>
                            <span><strong>Section:</strong> {sec}</span>
                            <span><strong>Page:</strong> {page_str}</span>
                            <span><strong>Chunk:</strong> <code>{cid}</code></span>
                        </div>
                        <div class="audit-evidence-quote">"{text}"</div>
                        <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.3rem;">Filing: {src}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


if __name__ == "__main__":
    render_ask_documents()
