"""
Risk & Trends Formatters (Stage 10 - Phase 5)
==============================================
Standardized presentation formatting for Stage 7 Financial Intelligence and
Stage 8 Risk Intelligence results.

Guarantees:
  - 100% presentation-only: zero financial, trend, or risk arithmetic.
  - Neutral signal-aggregation categories (Tier 1, Tier 2, Tier 3).
  - Zero evaluative distress or bankruptcy terminology.
  - Complete preservation of SEC audit provenance.
"""

from typing import Dict, Any, List, Optional
import pandas as pd

try:
    from app.formatters.financial import FinancialFormatter
except ImportError:
    from src.app.formatters.financial import FinancialFormatter


class RiskTrendsFormatter:
    """
    Presentation formatters for multi-year trends, turning points,
    atomic risk signals, persistence dynamics, and composite patterns.
    """

    @staticmethod
    def get_trend_badge(classification: str) -> str:
        """Returns styled HTML badge for Stage 7 trend classification."""
        clean = (classification or "insufficient_data").lower().strip()
        color_map = {
            "sustained_growth": ("#06D6A0", "rgba(6, 214, 160, 0.15)"),
            "growth_slowdown": ("#FFB703", "rgba(255, 183, 3, 0.15)"),
            "stable_plateau": ("#00B4D8", "rgba(0, 180, 216, 0.15)"),
            "turnaround_recovery": ("#06D6A0", "rgba(6, 214, 160, 0.15)"),
            "downturn_reversal": ("#EF476F", "rgba(239, 71, 111, 0.15)"),
            "sustained_decline": ("#EF476F", "rgba(239, 71, 111, 0.15)"),
            "cyclical_mixed": ("#94A3B8", "rgba(148, 163, 184, 0.15)"),
            "insufficient_data": ("#64748B", "rgba(100, 116, 139, 0.15)")
        }
        color, bg = color_map.get(clean, ("#94A3B8", "rgba(148, 163, 184, 0.15)"))
        display_text = clean.replace("_", " ").upper()
        return (
            f"<span style='background: {bg}; color: {color}; border: 1px solid {color}; "
            f"padding: 0.2rem 0.6rem; border-radius: 4px; font-size: 0.75rem; font-weight: 700;'>"
            f"{display_text}</span>"
        )

    @staticmethod
    def get_persistence_badge(persistence_type: str) -> str:
        """Returns styled HTML badge for Stage 8 risk persistence state."""
        clean = (persistence_type or "insufficient_history").lower().strip()
        color_map = {
            "emerging": ("#FFB703", "rgba(255, 183, 3, 0.15)"),
            "persistent": ("#EF476F", "rgba(239, 71, 111, 0.15)"),
            "accelerating_deterioration": ("#EF476F", "rgba(239, 71, 111, 0.25)"),
            "moderating_deterioration": ("#FFB703", "rgba(255, 183, 3, 0.15)"),
            "resolved_to_recovery": ("#06D6A0", "rgba(6, 214, 160, 0.15)"),
            "resolved": ("#06D6A0", "rgba(6, 214, 160, 0.15)"),
            "insufficient_history": ("#64748B", "rgba(100, 116, 139, 0.15)")
        }
        color, bg = color_map.get(clean, ("#94A3B8", "rgba(148, 163, 184, 0.15)"))
        display_text = clean.replace("_", " ").upper()
        return (
            f"<span style='background: {bg}; color: {color}; border: 1px solid {color}; "
            f"padding: 0.2rem 0.6rem; border-radius: 4px; font-size: 0.75rem; font-weight: 700;'>"
            f"{display_text}</span>"
        )

    @staticmethod
    def get_severity_badge(tier: Optional[str]) -> str:
        """Returns neutral, non-alarmist signal-aggregation category badge."""
        clean = (tier or "none").lower().strip()
        color_map = {
            "tier_1_atomic": ("#00B4D8", "rgba(0, 180, 216, 0.15)", "TIER 1 (ATOMIC)"),
            "tier_1": ("#00B4D8", "rgba(0, 180, 216, 0.15)", "TIER 1 (ATOMIC)"),
            "tier_2_elevated": ("#FFB703", "rgba(255, 183, 3, 0.15)", "TIER 2 (ELEVATED)"),
            "tier_2_compound": ("#FFB703", "rgba(255, 183, 3, 0.15)", "TIER 2 (COMPOUND)"),
            "tier_2": ("#FFB703", "rgba(255, 183, 3, 0.15)", "TIER 2 (COMPOUND)"),
            "tier_3_compound": ("#EF476F", "rgba(239, 71, 111, 0.15)", "TIER 3 (COMPOUND)"),
            "tier_3": ("#EF476F", "rgba(239, 71, 111, 0.15)", "TIER 3 (COMPOUND)"),
            "none": ("#06D6A0", "rgba(6, 214, 160, 0.15)", "NO ACTIVE SIGNALS")
        }
        color, bg, label = color_map.get(clean, ("#94A3B8", "rgba(148, 163, 184, 0.15)", clean.upper()))
        return (
            f"<span style='background: {bg}; color: {color}; border: 1px solid {color}; "
            f"padding: 0.2rem 0.6rem; border-radius: 4px; font-size: 0.75rem; font-weight: 700;'>"
            f"{label}</span>"
        )

    @classmethod
    def format_trend_kpis(cls, trend_res: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extracts KPI summary cards from a Stage 7 TrendResult dictionary."""
        cards = []
        classification = trend_res.get("classification", "insufficient_data")
        cagr = trend_res.get("cagr")
        aagr = trend_res.get("aagr")
        is_accel = trend_res.get("is_accelerating", False)
        unit = trend_res.get("unit", "")
        metric = (trend_res.get("metric") or "Metric").replace("_", " ").title()

        # 1. Trajectory Classification
        cards.append({
            "label": f"{metric} Trajectory",
            "value": classification.replace("_", " ").title(),
            "subtext": f"Stage 7 classification: {classification}",
            "icon": "📈"
        })

        # 2. Multi-Year CAGR
        cards.append({
            "label": "Compound Annual Growth (CAGR)",
            "value": FinancialFormatter.format_percentage(cagr, include_sign=True) if cagr is not None else "N/A",
            "subtext": "Multi-year period compound rate",
            "icon": "🔢"
        })

        # 3. Average Annual Growth (AAGR)
        cards.append({
            "label": "Average Annual Growth (AAGR)",
            "value": FinancialFormatter.format_percentage(aagr, include_sign=True) if aagr is not None else "N/A",
            "subtext": "Consecutive interval arithmetic mean",
            "icon": "📊"
        })

        # 4. Momentum / Acceleration
        accel_text = "Accelerating" if is_accel else "Decelerating / Stable"
        cards.append({
            "label": "Momentum State",
            "value": accel_text,
            "subtext": "Rate of growth change over time",
            "icon": "⚡"
        })

        return cards

    @classmethod
    def format_trajectory_table(cls, trend_res: Dict[str, Any]) -> pd.DataFrame:
        """Formats the multi-year yearly trajectory values and growth rates."""
        vals_by_year = trend_res.get("values_by_year", {})
        growth_rates = trend_res.get("annual_growth_rates", {})
        accel_rates = trend_res.get("acceleration_by_year", {})
        unit = trend_res.get("unit", "")

        rows = []
        for yr in sorted(vals_by_year.keys()):
            val = vals_by_year[yr]
            growth = growth_rates.get(yr) or growth_rates.get(str(yr))
            accel = accel_rates.get(yr) or accel_rates.get(str(yr))

            rows.append({
                "Financial Year": int(yr),
                "Value": FinancialFormatter.format_value_with_unit(val, unit),
                "Unit": unit,
                "YoY Growth": FinancialFormatter.format_percentage(growth, include_sign=True) if growth is not None else "Base Period",
                "Acceleration (Delta YoY)": FinancialFormatter.format_percentage(accel, include_sign=True) if accel is not None else "N/A"
            })

        return pd.DataFrame(rows)

    @classmethod
    def format_trend_chart_data(cls, trend_res: Dict[str, Any]) -> pd.DataFrame:
        """Generates DataFrame for Streamlit line/bar charts."""
        vals_by_year = trend_res.get("values_by_year", {})
        metric = (trend_res.get("metric") or "Value").replace("_", " ").title()

        if not vals_by_year:
            return pd.DataFrame()

        rows = [{"Financial Year": int(yr), metric: val} for yr, val in sorted(vals_by_year.items())]
        df = pd.DataFrame(rows)
        return df.set_index("Financial Year")

    @classmethod
    def format_turning_points_table(cls, turning_points: List[Dict[str, Any]]) -> pd.DataFrame:
        """Formats turning points and inflection moments."""
        cols = ["Financial Year", "Inflection Type", "Prior Value", "Current Value", "Prior YoY", "Current YoY", "Description"]
        if not turning_points:
            return pd.DataFrame(columns=cols)

        rows = []
        for tp in turning_points:
            rows.append({
                "Financial Year": int(tp.get("financial_year", 0)),
                "Inflection Type": tp.get("inflection_type", "").replace("_", " ").title(),
                "Prior Value": f"{tp.get('prior_value', 0):,.1f}",
                "Current Value": f"{tp.get('current_value', 0):,.1f}",
                "Prior YoY": FinancialFormatter.format_percentage(tp.get("prior_growth_rate"), include_sign=True),
                "Current YoY": FinancialFormatter.format_percentage(tp.get("current_growth_rate"), include_sign=True),
                "Description": tp.get("description", "")
            })
        return pd.DataFrame(rows)

    @classmethod
    def format_cross_metric_patterns_table(cls, patterns: List[Dict[str, Any]]) -> pd.DataFrame:
        """Formats cross-metric relationship patterns (margins, operating leverage, cash conversion)."""
        cols = ["Pattern", "Relationship Category", "Evaluated Years", "Primary Metric", "Secondary Metric", "Factual Quantitative Statement"]
        if not patterns:
            return pd.DataFrame(columns=cols)

        rows = []
        for p in patterns:
            rows.append({
                "Pattern": p.get("pattern_type", "").replace("_", " ").title(),
                "Relationship Category": p.get("relationship_category", "").replace("_", " ").title(),
                "Evaluated Years": ", ".join(str(y) for y in p.get("years", [])),
                "Primary Metric": (p.get("primary_metric") or "").replace("_", " ").title(),
                "Secondary Metric": (p.get("secondary_metric") or "").replace("_", " ").title(),
                "Factual Quantitative Statement": p.get("factual_statement", "")
            })
        return pd.DataFrame(rows)

    @classmethod
    def format_atomic_signals_table(cls, active_signals: List[Dict[str, Any]]) -> pd.DataFrame:
        """Formats Stage 8 atomic risk signals."""
        cols = [
            "Signal", "Signal Type", "Financial Year", "Period", "Prior Year",
            "Metric", "Observed Value", "Delta / Magnitude", "Severity Tier",
            "Evidence Chunk", "Factual Description"
        ]
        if not active_signals:
            return pd.DataFrame(columns=cols)

        rows = []
        for s in active_signals:
            delta_pct = s.get("delta_percentage")
            delta_bps = s.get("delta_bps")
            delta_str = (
                f"{delta_bps:+.0f} bps" if delta_bps is not None
                else (FinancialFormatter.format_percentage(delta_pct, include_sign=True) if delta_pct is not None else "Triggered")
            )
            sig_name = s.get("signal_type", "").replace("_", " ").title()
            metric_disp = (s.get("metric_name") or "").replace("_", " ").title()
            tier_disp = s.get("severity_tier", "TIER_1_ATOMIC").replace("_", " ").title()
            chunk_disp = "Audited 10-K Chunk"
            if isinstance(s.get("provenance"), list) and s.get("provenance"):
                first_prov = s["provenance"][0]
                if isinstance(first_prov, dict):
                    chunk_disp = first_prov.get("chunk_id", chunk_disp)

            rows.append({
                "Signal": sig_name,
                "Signal Type": sig_name,
                "Financial Year": int(s.get("financial_year", 0)),
                "Period": s.get("financial_year", "N/A"),
                "Prior Year": int(s.get("prior_year")) if s.get("prior_year") else "N/A",
                "Metric": metric_disp,
                "Observed Value": f"{s.get('metric_value', 0):,.1f} {s.get('unit', '')}",
                "Delta / Magnitude": delta_str,
                "Severity Tier": tier_disp,
                "Evidence Chunk": chunk_disp,
                "Factual Description": s.get("factual_statement", "")
            })
        return pd.DataFrame(rows)

    @classmethod
    def format_persistence_table(cls, persistence_records: List[Dict[str, Any]]) -> pd.DataFrame:
        """Formats Stage 8 multi-year persistence dynamics."""
        cols = [
            "Signal / Area", "Signal Type", "Persistence State", "Consecutive Periods",
            "Earliest Observed", "Latest Observed", "Acceleration Delta",
            "Trajectory Detail", "Factual Trajectory Summary"
        ]
        if not persistence_records:
            return pd.DataFrame(columns=cols)

        rows = []
        for p in persistence_records:
            accel = p.get("acceleration_delta")
            accel_str = f"{accel:+.2f}%" if accel is not None else "N/A"
            sig_name = p.get("signal_type", "").replace("_", " ").title()
            state_disp = p.get("persistence_type", "").replace("_", " ").title()

            rows.append({
                "Signal / Area": sig_name,
                "Signal Type": sig_name,
                "Persistence State": state_disp,
                "Consecutive Periods": p.get("consecutive_years_count", 1),
                "Earliest Observed": p.get("earliest_year", "N/A"),
                "Latest Observed": p.get("latest_year", "N/A"),
                "Acceleration Delta": accel_str,
                "Trajectory Detail": p.get("factual_summary", ""),
                "Factual Trajectory Summary": p.get("factual_summary", "")
            })
        return pd.DataFrame(rows)

    @classmethod
    def format_composite_patterns_table(cls, composite_patterns: List[Dict[str, Any]]) -> pd.DataFrame:
        """Formats Stage 8 cross-statement compound patterns."""
        cols = [
            "Composite Pattern", "Financial Year", "Severity Tier",
            "Contributing Signals", "Factual Explanation", "Factual Description"
        ]
        if not composite_patterns:
            return pd.DataFrame(columns=cols)

        rows = []
        for cp in composite_patterns:
            pattern_type = cp.get("pattern_type") or cp.get("composite_type", "")
            signals = cp.get("contributing_signals", [])
            signals_str = ", ".join(s.replace("_", " ").title() for s in signals)
            desc = cp.get("factual_description") or cp.get("factual_explanation", "")

            rows.append({
                "Composite Pattern": pattern_type.replace("_", " ").title(),
                "Financial Year": int(cp.get("financial_year", 0)) if cp.get("financial_year") else cp.get("period", "N/A"),
                "Severity Tier": cp.get("severity_tier", "").replace("_", " ").title(),
                "Contributing Signals": signals_str,
                "Factual Explanation": desc,
                "Factual Description": desc
            })
        return pd.DataFrame(rows)

    @classmethod
    def format_provenance_table(cls, provenance_records: List[Dict[str, Any]]) -> pd.DataFrame:
        """Formats complete 12-field audit provenance for risk signals and intelligence trends."""
        if not provenance_records:
            return pd.DataFrame()

        rows = []
        for p in provenance_records:
            pages = p.get("pages", [])
            page_str = ", ".join(str(x) for x in pages) if isinstance(pages, list) else str(p.get("page") or "N/A")

            rows.append({
                "Company": p.get("company", "Unknown"),
                "Financial Year": p.get("financial_year", "N/A"),
                "Document Year": p.get("document_year", "N/A"),
                "Metric Name": (p.get("metric_name") or "Metric").replace("_", " ").title(),
                "Raw Token": p.get("raw_token", "N/A"),
                "Raw Value": f"{p.get('raw_value', 0):,.2f}" if p.get("raw_value") is not None else "N/A",
                "Unit": p.get("unit", "N/A"),
                "Normalized USD": f"${p.get('normalized_usd', 0):,.0f}" if p.get("normalized_usd") is not None else "N/A",
                "Source File": p.get("source_file", "N/A"),
                "Page": page_str or "N/A",
                "Chunk ID": p.get("chunk_id", "N/A"),
                "Section": p.get("section", "N/A")
            })

        df = pd.DataFrame(rows)
        if "Company" in df.columns and "Financial Year" in df.columns:
            df = df.sort_values(by=["Company", "Financial Year"], ascending=[True, True])
        return df


# Alias helper methods for backwards compatibility and test convenience
RiskTrendsFormatter.format_atomic_signals = RiskTrendsFormatter.format_atomic_signals_table
RiskTrendsFormatter.format_persistence_records = RiskTrendsFormatter.format_persistence_table
RiskTrendsFormatter.format_composite_patterns = RiskTrendsFormatter.format_composite_patterns_table

