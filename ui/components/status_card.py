"""
Status Card Component (Stage 10)
================================
Renders clean alert cards for success, warning, and error states without exposing raw exceptions.
"""

try:
    import streamlit as st
except ImportError:
    st = None


def render_status_card(
    title: str,
    message: str,
    status_type: str = "success"
) -> None:
    """
    Renders an institutional status card.
    status_type: 'success', 'warning', 'error'
    """
    if st is None:
        return
    icons = {
        "success": "✓",
        "warning": "⚠",
        "error": "✕"
    }
    icon = icons.get(status_type, "ℹ")
    card_class = f"status-card status-card-{status_type}"
    st.markdown(
        f"""
        <div class="{card_class}">
            <div style="font-size: 1.2rem; font-weight: 800; line-height: 1;">{icon}</div>
            <div>
                <div style="font-weight: 700; font-size: 0.88rem; margin-bottom: 0.2rem;">{title}</div>
                <div style="font-size: 0.82rem; opacity: 0.9; line-height: 1.4;">{message}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
