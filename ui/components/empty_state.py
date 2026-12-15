"""
Empty State Component (Stage 10)
================================
Renders structured, informative empty states with helpful instructions.
"""

try:
    import streamlit as st
except ImportError:
    st = None


def render_empty_state(
    icon: str = "🔍",
    title: str = "No Data Available",
    message: str = "Select parameters above and run the query to view analysis."
) -> None:
    """Renders a styled dashed-border empty state container."""
    if st is None:
        return
    st.markdown(
        f"""
        <div class="empty-state-box">
            <div class="empty-state-icon">{icon}</div>
            <div class="empty-state-title">{title}</div>
            <div class="empty-state-text">{message}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
