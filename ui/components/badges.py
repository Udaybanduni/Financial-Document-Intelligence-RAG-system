"""
Badges and Indicators Component (Stage 10)
==========================================
Renders styled status chips, severity pills, and verification tags.
"""

try:
    import streamlit as st
except ImportError:
    st = None


def render_badge(text: str, badge_type: str = "cyan") -> str:
    """
    badge_type: 'cyan', 'indigo', 'green', 'amber', 'red', 'neutral'
    """
    type_map = {
        "blue": "cyan",
        "cyan": "cyan",
        "indigo": "indigo",
        "green": "green",
        "amber": "amber",
        "coral": "red",
        "red": "red",
        "neutral": "neutral"
    }
    b_class = type_map.get(badge_type.lower(), "cyan")
    return f'<span class="badge-pill badge-{b_class}">{text}</span>'


def render_severity_pill(tier_text: str) -> str:
    """Renders neutral risk severity tiers."""
    lower = tier_text.lower()
    if "tier 1" in lower or "atomic" in lower or "monitored" in lower:
        return render_badge(tier_text, "cyan")
    elif "tier 2" in lower or "elevated" in lower or "moderate" in lower:
        return render_badge(tier_text, "amber")
    elif "tier 3" in lower or "compound" in lower or "critical" in lower or "high" in lower:
        return render_badge(tier_text, "red")
    elif "positive" in lower or "growth" in lower or "verified" in lower:
        return render_badge(tier_text, "green")
    return render_badge(tier_text, "neutral")
