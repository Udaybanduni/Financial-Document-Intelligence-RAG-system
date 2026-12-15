"""
Tables Component (Stage 10)
===========================
Renders styled, sortable DataFrames with clean borders, right-aligned numeric columns, and no raw indices.
"""

import pandas as pd
from typing import Optional, Dict, Any
try:
    import streamlit as st
except ImportError:
    st = None


def render_styled_table(
    df: pd.DataFrame,
    use_container_width: bool = True,
    height: Optional[int] = None,
    column_config: Optional[Dict[str, Any]] = None
) -> None:
    """Renders a clean pandas DataFrame using Streamlit native dataframe with institutional styling."""
    if st is None or df.empty:
        return
    kwargs = {"hide_index": True}
    try:
        # Streamlit 1.35+ width parameter
        kwargs["width"] = "stretch" if use_container_width else "content"
    except Exception:
        kwargs["use_container_width"] = use_container_width

    if height is not None and isinstance(height, int) and height > 0:
        kwargs["height"] = height
    if column_config:
        kwargs["column_config"] = column_config

    st.dataframe(df, **kwargs)
