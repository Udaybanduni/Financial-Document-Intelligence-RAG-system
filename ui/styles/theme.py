"""
Theme and Styling Injection (Stage 10)
======================================
Loads and injects custom CSS for modern institutional financial dashboard aesthetics.
"""

import os
from pathlib import Path
try:
    import streamlit as st
except ImportError:
    st = None

CSS_PATH = Path(__file__).parent / "custom.css"


def inject_custom_styles() -> None:
    """Injects custom institutional CSS into the current Streamlit app page."""
    if st is None:
        return
    if os.path.exists(CSS_PATH):
        with open(CSS_PATH, "r", encoding="utf-8") as f:
            css = f.read()
            st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
