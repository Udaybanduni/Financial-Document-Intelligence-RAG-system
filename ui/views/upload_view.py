"""
Upload Document View (Stage 10 - User Document Support)
=======================================================
Enterprise interface allowing users to upload external financial PDF documents,
validate them, execute single-pass isolated indexing, and interrogate them
using the evidence-grounded RAG pipeline with zero corpus leakage.
"""

import os
import sys
import time
from typing import Dict, Any, Optional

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

from src.app.services.upload_service import UploadService
from src.app.state.session_state import AppState
from src.app.formatters.citations import CitationFormatter
from src.app.formatters.responses import ResponseFormatter
from ui.components.header import render_header
from ui.components.empty_state import render_empty_state
from ui.components.badges import render_badge


def _format_size(size_bytes: int) -> str:
    """Format bytes to human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


def render_upload_view() -> None:
    """Renders the end-to-end user document upload and interrogation interface."""
    if st is None:
        return

    upload_service = UploadService.get_instance()
    session_id = AppState.get_upload_session_id()

    # Header with institutional styling
    render_header(
        title="Upload & Query Document",
        subtitle="Ingest and interrogate your own financial PDF report with isolated, evidence-grounded RAG.",
        eyebrow="USER DOCUMENT INTELLIGENCE",
        tag="Session-Isolated RAG"
    )

    # State variables
    active_doc = AppState.get_uploaded_doc_info()
    if active_doc is None:
        restored_meta = upload_service.load_existing_session(session_id)
        if not restored_meta:
            restored_meta = upload_service.get_most_recent_session()
            if restored_meta:
                session_id = restored_meta.upload_session_id
                AppState.set_upload_session_id(session_id)
        if restored_meta:
            active_doc = restored_meta.to_dict()
            AppState.set_uploaded_doc_info(active_doc)

    # Layout: Top Split (Upload / Status Card)
    if active_doc is None:
        _render_upload_box(upload_service, session_id)
    else:
        _render_active_doc_card(upload_service, session_id, active_doc)

    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

    # Interrogation Section (only available when a document is actively indexed)
    if active_doc is not None:
        _render_query_section(upload_service, session_id, active_doc)
    else:
        render_empty_state(
            icon="📤",
            title="No Document Currently Indexed",
            message="Upload a financial PDF document above and click 'Process Document' to enable grounded RAG questioning."
        )


def _render_upload_box(upload_service: UploadService, session_id: str) -> None:
    """Renders file upload widget, validation checks, and process action."""
    st.markdown(
        """
        <div class="panel-card" style="margin-bottom: 0.8rem;">
            <div class="panel-card-header">
                <div class="panel-card-title">📁 Select Financial PDF Document</div>
                <span class="badge-pill badge-cyan">PDF Only (Max 50MB)</span>
            </div>
            <p style="font-size: 0.82rem; color: #94A3B8; margin-top: 0.4rem; line-height: 1.5;">
                Upload an SEC Form 10-K, annual report, quarterly financial statements, or investor disclosures.
                Your document will be processed into an isolated, temporary session index. 
                Existing corpus data is completely protected with zero cross-contamination.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        accept_multiple_files=False,
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_size_formatted = _format_size(len(file_bytes))

        st.markdown(
            f"""
            <div style="background: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 0.8rem 1rem; margin: 0.8rem 0; display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <div style="font-weight: 600; color: #F8FAFC; font-size: 0.9rem;">📄 {uploaded_file.name}</div>
                    <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 0.2rem;">File size: {file_size_formatted} | Format: PDF</div>
                </div>
                <span class="badge-pill badge-indigo">Ready to Process</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Immediate preliminary validation
        val_res = upload_service.validate_file(file_bytes, uploaded_file.name)
        if not val_res.is_valid:
            st.markdown(
                f"""
                <div class="status-card status-card-warning" style="margin: 0.8rem 0;">
                    <div style="font-size: 1.3rem;">⚠️</div>
                    <div>
                        <div style="font-weight: 700; font-size: 0.9rem;">Validation Issue Detected</div>
                        <div style="font-size: 0.82rem; margin-top: 0.2rem;">{val_res.error_message}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            return

        if val_res.page_count and val_res.page_count > 50:
            st.info(
                f"ℹ️ **Large Document ({val_res.page_count} pages)**: "
                f"Extracting and generating neural embeddings for {val_res.page_count} pages on CPU "
                "takes ~1–2 minutes. Live progress will be displayed below."
            )

        col_proc, _ = st.columns([1.8, 4])
        with col_proc:
            if st.button("🚀 Process Document", type="primary", use_container_width=True):
                progress_bar = st.progress(0.0, text="Initializing document ingestion...")
                status_caption = st.empty()

                def on_progress(pct: float, msg: str) -> None:
                    pct_clamped = max(0.0, min(1.0, float(pct)))
                    progress_bar.progress(pct_clamped, text=msg)
                    status_caption.markdown(
                        f"<span style='font-size: 0.82rem; color: #38BDF8;'>⚙️ {msg}</span>",
                        unsafe_allow_html=True
                    )

                # Run processing pipeline with real-time feedback
                proc_result = upload_service.process_uploaded_file(
                    file_input=file_bytes,
                    filename=uploaded_file.name,
                    session_id=session_id,
                    progress_callback=on_progress
                )

                if proc_result.success:
                    progress_bar.progress(1.0, text="Complete!")
                    status_caption.empty()
                    AppState.set_uploaded_doc_info(proc_result.metadata.to_dict())
                    st.success("Document indexed successfully! You can now ask questions below.")
                    st.rerun()
                else:
                    progress_bar.empty()
                    status_caption.empty()
                    st.error(f"Processing Failed: {proc_result.error or proc_result.message}")


def _render_active_doc_card(
    upload_service: UploadService,
    session_id: str,
    active_doc: Dict[str, Any]
) -> None:
    """Renders active document status card, telemetry, and reset control."""
    doc_name = active_doc.get("document_name", "Uploaded Document")
    pages = active_doc.get("page_count", 0)
    chunks = active_doc.get("chunk_count", 0)
    company = active_doc.get("company") or "Generic / Undetected"
    doc_year = active_doc.get("document_year") or "Undetected"
    doc_type = active_doc.get("document_type", "FinancialDocument")
    file_size_fmt = _format_size(active_doc.get("file_size_bytes", 0))

    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-card-header">
                <div class="panel-card-title">📑 Active Document: {doc_name}</div>
                <span class="badge-pill badge-green">🟢 Ready for Querying</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.8rem; margin: 1rem 0;">
                <div style="background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 0.7rem;">
                    <div style="font-size: 0.72rem; text-transform: uppercase; color: #64748B; font-weight: 700;">Pages</div>
                    <div style="font-size: 1.25rem; font-weight: 700; color: #38BDF8; margin-top: 0.2rem;">{pages}</div>
                </div>
                <div style="background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 0.7rem;">
                    <div style="font-size: 0.72rem; text-transform: uppercase; color: #64748B; font-weight: 700;">Indexed Chunks</div>
                    <div style="font-size: 1.25rem; font-weight: 700; color: #818CF8; margin-top: 0.2rem;">{chunks}</div>
                </div>
                <div style="background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 0.7rem;">
                    <div style="font-size: 0.72rem; text-transform: uppercase; color: #64748B; font-weight: 700;">Entity</div>
                    <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-top: 0.3rem;">{company}</div>
                </div>
                <div style="background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 0.7rem;">
                    <div style="font-size: 0.72rem; text-transform: uppercase; color: #64748B; font-weight: 700;">Filing Year</div>
                    <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-top: 0.3rem;">{doc_year}</div>
                </div>
                <div style="background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 0.7rem;">
                    <div style="font-size: 0.72rem; text-transform: uppercase; color: #64748B; font-weight: 700;">Isolation Mode</div>
                    <div style="font-size: 0.85rem; font-weight: 600; color: #22C55E; margin-top: 0.3rem;">🔒 100% Isolated</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_rst, _ = st.columns([1.8, 4])
    with col_rst:
        if st.button("🗑️ Reset / Clear Document", use_container_width=True):
            upload_service.clear_uploaded_document(session_id)
            AppState.clear_uploaded_document()
            st.info("Uploaded document session cleared.")
            st.rerun()


def _render_query_section(
    upload_service: UploadService,
    session_id: str,
    active_doc: Dict[str, Any]
) -> None:
    """Renders the question input, sample query chips, and grounded answer presentation."""
    st.markdown(
        """
        <div class="panel-card" style="margin-bottom: 0.8rem;">
            <div class="panel-card-header">
                <div class="panel-card-title">🔍 Ask About This Document</div>
                <span class="badge-pill badge-cyan">Hybrid BM25 + BGE Dense + Cross-Encoder</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if "upload_query_input" not in st.session_state:
        st.session_state["upload_query_input"] = "What was the total revenue or net sales?"

    query_input = st.text_input(
        "Financial Question",
        value=st.session_state["upload_query_input"],
        placeholder="e.g. What was total revenue in the most recent fiscal year?",
        label_visibility="collapsed"
    )

    # Example Query Chips
    st.markdown("<p style='font-size: 0.76rem; color: #94A3B8; margin: 0.4rem 0 0.2rem 0; font-weight: 600;'>SUGGESTED QUERIES:</p>", unsafe_allow_html=True)
    chip_col1, chip_col2, chip_col3, chip_col4 = st.columns(4)

    with chip_col1:
        if st.button("💰 Total Revenue", key="chip_u_rev", use_container_width=True):
            st.session_state["upload_query_input"] = "What was the total revenue or net sales reported?"
            st.rerun()

    with chip_col2:
        if st.button("📈 Operating Income", key="chip_u_opinc", use_container_width=True):
            st.session_state["upload_query_input"] = "What was the operating income and operating expenses?"
            st.rerun()

    with chip_col3:
        if st.button("⚠️ Key Risk Factors", key="chip_u_risks", use_container_width=True):
            st.session_state["upload_query_input"] = "What are the primary business and operational risk factors?"
            st.rerun()

    with chip_col4:
        if st.button("⚖️ YoY Growth Rate", key="chip_u_growth", use_container_width=True):
            st.session_state["upload_query_input"] = "What was the revenue growth or percentage change?"
            st.rerun()

    col_ask, _ = st.columns([1.5, 4])
    with col_ask:
        ask_btn = st.button("Ask Document", type="primary", use_container_width=True)

    if ask_btn:
        eff_query = query_input.strip() if query_input else st.session_state["upload_query_input"]
        if not eff_query:
            st.warning("Please enter a question to query your document.")
            return

        st.session_state["upload_query_input"] = eff_query

        with st.status("SEARCHING DOCUMENT EVIDENCE...", expanded=True) as status_box:
            status_box.write("🔎 Performing hybrid retrieval on isolated index...")
            time.sleep(0.1)
            status_box.write("↓ Scoring passages via Cross-Encoder reranker...")
            time.sleep(0.1)
            status_box.write("↓ Compiling evidence pack & validating abstention guardrails...")
            time.sleep(0.1)
            status_box.write("↓ Synthesizing grounded answer with citations...")

            resp = upload_service.query_uploaded_document(eff_query, session_id=session_id)
            status_box.update(label="Evidence Verified & Grounded", state="complete", expanded=False)

        AppState.set_uploaded_doc_response(resp)

    # Render Answer Section
    resp = AppState.get_uploaded_doc_response()
    if resp is not None:
        _render_upload_qa_response(resp)


def _render_upload_qa_response(resp: Dict[str, Any]) -> None:
    """Renders structured answer, citations, evidence passages, and calculation metrics."""
    is_abstained = resp.get("abstained", False)
    abstention_reason = resp.get("abstention_reason")
    answer_text = resp.get("answer", "")
    evidence = resp.get("evidence", [])
    citations = resp.get("citations", [])
    calculation = resp.get("calculation")

    if is_abstained:
        st.markdown(
            f"""
            <div class="status-card status-card-warning" style="margin-top: 1.2rem;">
                <div style="font-size: 1.4rem;">⚠️</div>
                <div>
                    <div style="font-weight: 700; font-size: 0.95rem;">Structured Abstention Triggered</div>
                    <div style="font-size: 0.85rem; margin-top: 0.2rem;">
                        {abstention_reason or 'Insufficient evidence in the uploaded document to answer this query reliably.'}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    # Answer Box
    st.markdown(
        """
        <div style="margin: 1.5rem 0 0.6rem 0; display: flex; justify-content: space-between; align-items: center;">
            <div style="font-size: 1.05rem; font-weight: 700; color: #F8FAFC;">💡 Grounded Answer</div>
            <span class="badge-pill badge-green">Verified Grounded</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="panel-card" style="border-left: 4px solid #38BDF8; font-size: 0.92rem; line-height: 1.6; color: #E2E8F0;">
            {answer_text}
        </div>
        """,
        unsafe_allow_html=True
    )

    # Deterministic Calculation Card (if present)
    if calculation:
        calc_op = calculation.get("operation", "Financial Calculation")
        calc_val = calculation.get("value")
        calc_exp = calculation.get("formatted_explanation", "")

        st.markdown(
            f"""
            <div style="background: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 0.9rem; margin: 1rem 0;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div style="font-size: 0.75rem; text-transform: uppercase; color: #38BDF8; font-weight: 700;">Deterministic Calculation ({calc_op})</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #22C55E;">{calc_val if calc_val is not None else ''}</div>
                </div>
                <div style="font-size: 0.82rem; color: #94A3B8; margin-top: 0.3rem; font-family: 'JetBrains Mono', monospace;">
                    {calc_exp}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Citations Card
    if citations:
        st.markdown(
            """
            <div style="margin: 1.2rem 0 0.5rem 0; font-size: 0.95rem; font-weight: 700; color: #F8FAFC;">
                📑 Programmatic Citations
            </div>
            """,
            unsafe_allow_html=True
        )
        for cit in citations:
            p_str = ", ".join(str(p) for p in cit.get("pages", [])) if cit.get("pages") else "N/A"
            st.markdown(
                f"""
                <div style="background: #111827; border: 1px solid #334155; border-radius: 6px; padding: 0.6rem 0.9rem; margin-bottom: 0.4rem; display: flex; justify-content: space-between; align-items: center;">
                    <div style="font-size: 0.84rem; color: #F8FAFC;">
                        <strong>[Evidence #{cit.get('evidence_index', 1)}]</strong> Page {p_str} | Section: <em>{cit.get('section', 'General')}</em>
                    </div>
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #64748B;">{cit.get('chunk_id', '')}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

    # Retrieved Evidence Passages
    if evidence:
        with st.expander(f"📚 Retrieved Evidence Passages ({len(evidence)} Chunks)", expanded=False):
            for idx, item in enumerate(evidence, start=1):
                p_nums = item.get("pages") or ([item.get("page_number")] if item.get("page_number") else [])
                p_disp = ", ".join(str(p) for p in p_nums) if p_nums else "N/A"
                score = item.get("rerank_score") or item.get("score")
                score_str = f"Score: {score:.3f}" if score is not None else ""

                st.markdown(
                    f"""
                    <div style="background: #182235; border: 1px solid #334155; border-radius: 6px; padding: 0.8rem; margin-bottom: 0.8rem;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                            <span style="font-weight: 700; font-size: 0.82rem; color: #38BDF8;">Evidence #{idx} (Page {p_disp})</span>
                            <span style="font-size: 0.75rem; color: #818CF8;">{score_str} | Section: {item.get('section', 'General')}</span>
                        </div>
                        <div style="font-size: 0.82rem; color: #CBD5E1; line-height: 1.5; white-space: pre-wrap;">{item.get('text', '')}</div>
                        <div style="margin-top: 0.4rem; font-size: 0.7rem; color: #64748B; font-family: 'JetBrains Mono', monospace;">
                            ID: {item.get('chunk_id', '')}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
