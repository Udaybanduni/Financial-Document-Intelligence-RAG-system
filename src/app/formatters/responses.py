"""
Response & Status Formatters (Stage 10)
=======================================
Formats system responses, abstentions, warnings, and badges.
"""

from typing import Dict, Any, Optional


class ResponseFormatter:
    """
    Renders structured RAG, analytics, and intelligence responses for UI display.
    """

    @staticmethod
    def get_status_badge(status: str) -> str:
        """Returns colored status indicators."""
        clean = status.lower().strip()
        if clean in ["success", "grounded", "pass"]:
            return "🟢 GROUNDED"
        elif clean in ["abstain", "insufficient_evidence", "abstained"]:
            return "🟡 INSUFFICIENT EVIDENCE (ABSTAINED)"
        elif clean in ["ambiguous", "ambiguous_evidence"]:
            return "🟠 AMBIGUOUS EVIDENCE"
        elif clean in ["refusal", "error"]:
            return "🔴 REFUSAL"
        return f"⚪ {status.upper()}"

    @staticmethod
    def render_abstention_box(reason: Optional[str] = None) -> str:
        """
        Renders the explicit institutional abstention alert box required by Stage 5/10.
        """
        reason_text = f"<p style='color: #CBD5E1; font-size: 0.85rem; margin-top: 0.5rem;'><strong>Diagnostic Reason:</strong> {reason}</p>" if reason else ""
        return f"""
        <div style="background: rgba(255, 183, 3, 0.08); border: 1px solid rgba(255, 183, 3, 0.35); border-radius: 8px; padding: 1.2rem; margin: 1rem 0;">
            <div style="font-weight: 700; color: #FFB703; font-size: 1.05rem; display: flex; align-items: center; gap: 0.5rem;">
                ⚠️ Insufficient Evidence
            </div>
            <p style="color: #94A3B8; font-size: 0.9rem; margin: 0.4rem 0 0 0;">
                The requested information could not be verified from the available financial documents.
                No unsupported answer was generated.
            </p>
            {reason_text}
        </div>
        """

    @staticmethod
    def render_ambiguity_box(details: Optional[str] = None) -> str:
        """
        Renders the explicit institutional ambiguity alert box.
        """
        detail_text = f"<p style='color: #CBD5E1; font-size: 0.85rem; margin-top: 0.5rem;'><strong>Details:</strong> {details}</p>" if details else ""
        return f"""
        <div style="background: rgba(239, 71, 111, 0.08); border: 1px solid rgba(239, 71, 111, 0.35); border-radius: 8px; padding: 1.2rem; margin: 1rem 0;">
            <div style="font-weight: 700; color: #EF476F; font-size: 1.05rem; display: flex; align-items: center; gap: 0.5rem;">
                ⚠️ Ambiguous Evidence
            </div>
            <p style="color: #94A3B8; font-size: 0.9rem; margin: 0.4rem 0 0 0;">
                Multiple conflicting evidence candidates were found.
                The system did not select an unsupported value.
            </p>
            {detail_text}
        </div>
        """
