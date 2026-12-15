"""
UI Views Package (Stage 10)
"""

from ui.views.dashboard_view import render_dashboard
from ui.views.ask_documents_view import render_ask_documents
from ui.views.upload_view import render_upload_view
from ui.views.financial_analysis_view import render_financial_analysis
from ui.views.company_comparison_view import render_company_comparison
from ui.views.risk_trends_view import render_risk_trends
from ui.views.evidence_sources_view import render_evidence_sources

__all__ = [
    "render_dashboard",
    "render_ask_documents",
    "render_upload_view",
    "render_financial_analysis",
    "render_company_comparison",
    "render_risk_trends",
    "render_evidence_sources"
]