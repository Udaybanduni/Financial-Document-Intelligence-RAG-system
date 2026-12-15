"""
Header Component (Stage 10)
===========================
Renders the standard institutional header across dashboard views with clear visual hierarchy.
"""

try:
    import streamlit as st
except ImportError:
    st = None


def render_header(
    title: str = "Dashboard",
    subtitle: str = "Evidence-grounded analysis of SEC 10-K filings across 11 major corporations.",
    eyebrow: str = "FINANCIAL DOCUMENT INTELLIGENCE",
    tag: str = "Stage 1–9 Frozen Core"
) -> None:
    """Renders the top branding header banner with structured visual hierarchy."""
    if st is None:
        return
    st.markdown(
        f"""
        <div class="page-header-container">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;">
                <div>
                    <div class="page-eyebrow">
                        <span>●</span> {eyebrow}
                    </div>
                    <h1 class="page-title">{title}</h1>
                    <p class="page-subtitle">{subtitle}</p>
                </div>
                <div style="padding-top: 0.4rem;">
                    <span class="badge-pill badge-cyan">{tag}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
