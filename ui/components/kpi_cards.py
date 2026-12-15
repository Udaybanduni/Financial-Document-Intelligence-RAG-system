"""
KPI Metric Cards Component (Stage 10)
=====================================
Renders responsive grids of financial and corpus KPI cards with clean enterprise aesthetics.
"""

from typing import List, Dict, Any
try:
    import streamlit as st
except ImportError:
    st = None


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    icon: str = ""
) -> str:
    """Returns HTML for a single KPI card with top highlight border."""
    icon_html = f"<span class='kpi-icon'>{icon}</span>" if icon else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-card-header">
            <span class="kpi-label">{label}</span>
            {icon_html}
        </div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-subtext">{subtext}</div>
    </div>
    """


def render_featured_kpi(
    label: str,
    value: str,
    detail: str = "",
    is_positive: bool = True
) -> str:
    """Returns HTML for a large primary KPI highlight (e.g. YoY Growth or Advantage)."""
    color = "var(--positive)" if is_positive else "var(--negative)"
    return f"""
    <div class="featured-kpi-card">
        <div class="featured-kpi-label">{label}</div>
        <div class="featured-kpi-value" style="color: {color};">{value}</div>
        {f'<div class="featured-kpi-detail">{detail}</div>' if detail else ''}
    </div>
    """


def render_kpi_grid(cards: List[Dict[str, Any]]) -> None:
    """Renders a collection of KPI cards in a responsive grid layout."""
    if st is None or not cards:
        return
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            st.markdown(
                render_kpi_card(
                    label=card.get("label", ""),
                    value=card.get("value", ""),
                    subtext=card.get("subtext", ""),
                    icon=card.get("icon", "")
                ),
                unsafe_allow_html=True
            )
