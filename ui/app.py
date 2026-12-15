"""
Financial Document Intelligence & Analysis System
=================================================
Main Streamlit Application Entrypoint (Stage 10 - Redesigned UI/UX)
Enterprise Financial Terminal Aesthetic
"""

import os
import sys
from pathlib import Path

# Add project root and src/ to Python path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
_ui_dir = os.path.abspath(os.path.dirname(__file__))

# Remove ui directory from sys.path so 'app' always resolves to src/app package (never ui/app.py)
sys.path = [p for p in sys.path if os.path.abspath(p) != _ui_dir]

if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if _repo_root not in sys.path:
    sys.path.insert(1, _repo_root)

import streamlit as st
import importlib

try:
    import app.config
    # Reload config in case Streamlit kept a stale cached version in memory
    if not hasattr(app.config, "PAGES") or "UPLOAD_DOCUMENT" not in app.config.PAGES:
        app.config = importlib.reload(app.config)
       # pyrefly: ignore [missing-import]
    from app.config import PAGES, PAGE_ICONS
    # pyrefly: ignore [missing-import]
    from app.state.session_state import AppState
except ImportError:
    import src.app.config
    if not hasattr(src.app.config, "PAGES") or "UPLOAD_DOCUMENT" not in src.app.config.PAGES:
        src.app.config = importlib.reload(src.app.config)
    from src.app.config import PAGES, PAGE_ICONS
    from src.app.state.session_state import AppState

# Bulletproof guarantee: Ensure upload page entries exist in dictionaries even if stale
PAGES.setdefault("UPLOAD_DOCUMENT", "Upload Document")
PAGE_ICONS.setdefault("Upload Document", "📤")

from ui.styles.theme import inject_custom_styles
from ui.views.dashboard_view import render_dashboard
from ui.views.ask_documents_view import render_ask_documents
from ui.views.upload_view import render_upload_view
from ui.views.financial_analysis_view import render_financial_analysis
from ui.views.company_comparison_view import render_company_comparison
from ui.views.risk_trends_view import render_risk_trends
from ui.views.evidence_sources_view import render_evidence_sources


def setup_page_config() -> None:
    """Configures high-level Streamlit settings."""
    st.set_page_config(
        page_title="FinDoc Intel | SEC 10-K Financial Terminal",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def render_sidebar() -> str:
    """Renders the institutional sidebar with navigation and corpus telemetry."""
    with st.sidebar:
        # Top Branding Box
        st.markdown(
            """
            <div class="sidebar-header-box">
                <div class="sidebar-logo-title">
                    <span style="color: #38BDF8;">📈</span> FIN DOC INTEL
                </div>
                <div class="sidebar-logo-subtitle">Financial Document Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown('<div class="sidebar-section-label">NAVIGATION</div>', unsafe_allow_html=True)

        nav_options = [
            f"📊 {PAGES.get('DASHBOARD', 'Dashboard')}",
            f"🔎 {PAGES.get('ASK_DOCUMENTS', 'Ask Documents')}",
            f"📤 {PAGES.get('UPLOAD_DOCUMENT', 'Upload Document')}",
            f"📈 {PAGES.get('FINANCIAL_ANALYSIS', 'Financial Analysis')}",
            f"⚖️ {PAGES.get('COMPANY_COMPARISON', 'Company Comparison')}",
            f"⚠️ {PAGES.get('RISK_TRENDS', 'Risk & Trends')}",
            f"📚 {PAGES.get('EVIDENCE_SOURCES', 'Evidence & Sources')}"
        ]

        curr_page = AppState.get_current_page()
        default_idx = 0
        for i, opt in enumerate(nav_options):
            if curr_page in opt:
                default_idx = i
                break

        selected_nav = st.radio(
            "Select View",
            options=nav_options,
            index=default_idx,
            label_visibility="collapsed"
        )

        st.markdown('<div class="sidebar-section-label" style="margin-top: 1.2rem;">CORPUS</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="sidebar-corpus-box">
                <div class="sidebar-corpus-item"><span>Companies</span> <strong>11</strong></div>
                <div class="sidebar-corpus-item"><span>SEC 10-K Filings</span> <strong>36</strong></div>
                <div class="sidebar-corpus-item"><span>Processed Pages</span> <strong>5,676</strong></div>
                <div class="sidebar-corpus-item"><span>Indexed Chunks</span> <strong>13,390</strong></div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Active Uploaded Document Telemetry in Sidebar if present
        active_upload = AppState.get_uploaded_doc_info()
        if active_upload:
            u_name = active_upload.get("document_name", "Uploaded PDF")
            u_chunks = active_upload.get("chunk_count", 0)
            st.markdown('<div class="sidebar-section-label" style="margin-top: 1.2rem;">UPLOADED DOC</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div style="background: #182235; border: 1px solid #334155; border-radius: 6px; padding: 0.6rem 0.8rem; margin-bottom: 0.8rem;">
                    <div style="font-size: 0.76rem; font-weight: 600; color: #F8FAFC; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">📄 {u_name}</div>
                    <div style="font-size: 0.72rem; color: #38BDF8; margin-top: 0.2rem;">{u_chunks} Chunks | Isolated</div>
                    <div style="display: flex; align-items: center; gap: 0.3rem; font-size: 0.7rem; color: #22C55E; margin-top: 0.3rem;">
                        <span class="pulse-dot"></span> Active in Session
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Bottom System Online Indicator
        st.markdown(
            """
            <div class="sidebar-status-box">
                <div style="display: flex; align-items: center; gap: 0.4rem; font-size: 0.76rem; font-weight: 700; color: #22C55E;">
                    <span class="pulse-dot"></span> SYSTEM ONLINE
                </div>
                <div style="font-size: 0.72rem; color: #94A3B8; margin-top: 0.2rem;">Model / Retrieval Ready</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Strip icon to return canonical page name
        page_name = selected_nav.split(" ", 1)[1] if " " in selected_nav else selected_nav
        return page_name


def main() -> None:
    """Main Streamlit execution router."""
    setup_page_config()
    inject_custom_styles()
    AppState.init()

    # Sidebar Navigation
    current_page = render_sidebar()
    AppState.set_current_page(current_page)

    # Top App Shell Bar
    st.markdown(
        """
        <div class="app-top-bar">
            <div class="app-top-bar-brand">
                <span style="color: #38BDF8;">📈</span> <span>FinDoc Intel</span>
                <span style="font-size: 0.74rem; color: #64748B; font-weight: 500; margin-left: 0.5rem; border-left: 1px solid #334155; padding-left: 0.6rem;">Enterprise SEC 10-K Terminal</span>
            </div>
            <div class="app-top-bar-meta">
                <span>Corpus: <strong>36 filings</strong></span>
                <span class="live-indicator"><span class="pulse-dot"></span> LIVE</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Page Dispatcher
    if current_page == PAGES.get("DASHBOARD", "Dashboard"):
        render_dashboard()
    elif current_page == PAGES.get("ASK_DOCUMENTS", "Ask Documents"):
        render_ask_documents()
    elif current_page == PAGES.get("UPLOAD_DOCUMENT", "Upload Document"):
        render_upload_view()
    elif current_page == PAGES.get("FINANCIAL_ANALYSIS", "Financial Analysis"):
        render_financial_analysis()
    elif current_page == PAGES.get("COMPANY_COMPARISON", "Company Comparison"):
        render_company_comparison()
    elif current_page == PAGES.get("RISK_TRENDS", "Risk & Trends"):
        render_risk_trends()
    elif current_page == PAGES.get("EVIDENCE_SOURCES", "Evidence & Sources"):
        render_evidence_sources()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
