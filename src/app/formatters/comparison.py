"""
Comparison Formatters (Stage 10 - Phase 4)
===========================================
Formats multi-company comparison results, deterministic growth records,
provenance matrices, and chart datasets for Streamlit rendering.

Guarantees:
  - 100% presentation-only: zero financial arithmetic performed in formatters.
  - Formats authoritative values, differences, ratios, and growth figures from Stage 6.
  - Strict preservation of company audit provenance.
"""

from typing import Dict, Any, List, Optional
import pandas as pd

try:
    from app.formatters.financial import FinancialFormatter
except ImportError:
    from src.app.formatters.financial import FinancialFormatter


class ComparisonFormatter:
    """
    Standardized formatting helpers for cross-company financial comparisons.
    Extracts and styles Stage 6 data structures without modifying underlying numbers.
    """

    @classmethod
    def format_primary_comparison_table(cls, result: Dict[str, Any]) -> pd.DataFrame:
        """
        Builds the primary side-by-side comparison table specified in Stage 10:
        Columns: ["Company", "Financial Year", "Metric", "Value", "Unit"]
        """
        rows = []
        metric_name = (result.get("metric") or "Metric").replace("_", " ").title()
        common_unit = result.get("common_unit", "")
        comparison_table = result.get("comparison_table", [])
        companies = result.get("companies", [])

        for row_data in comparison_table:
            yr = row_data.get("financial_year")
            for co in companies:
                val = row_data.get(co)
                if val is not None:
                    formatted_val = FinancialFormatter.format_value_with_unit(val, common_unit)
                    rows.append({
                        "Company": co,
                        "Financial Year": int(yr),
                        "Metric": metric_name,
                        "Value": formatted_val,
                        "Unit": common_unit,
                        "Numeric Value": val
                    })

        if not rows:
            return pd.DataFrame(columns=["Company", "Financial Year", "Metric", "Value", "Unit"])

        df = pd.DataFrame(rows)
        df = df.sort_values(by=["Financial Year", "Company"], ascending=[True, True])
        return df[["Company", "Financial Year", "Metric", "Value", "Unit"]]

    @classmethod
    def format_multi_year_comparison_table(cls, result: Dict[str, Any]) -> pd.DataFrame:
        """
        Builds the multi-year horizontal matrix:
        Columns: ["Financial Year", Company A, Company B, "Difference", "Ratio"]
        Values, differences, and ratios are extracted directly from Stage 6 comparison_table.
        """
        comp_table = result.get("comparison_table", [])
        companies = result.get("companies", [])
        common_unit = result.get("common_unit", "")

        if not comp_table or not companies:
            return pd.DataFrame()

        rows = []
        for r in comp_table:
            row_dict: Dict[str, Any] = {"Financial Year": int(r.get("financial_year", 0))}
            for co in companies:
                val = r.get(co)
                row_dict[co] = FinancialFormatter.format_value_with_unit(val, common_unit) if val is not None else "N/A"

            # Difference and Ratio directly from Stage 6
            diff = r.get("difference")
            ratio = r.get("ratio")

            row_dict["Difference"] = (
                FinancialFormatter.format_value_with_unit(diff, common_unit, include_sign=True)
                if diff is not None else "N/A"
            )
            row_dict["Ratio"] = f"{ratio:.2f}x" if ratio is not None else "N/A"
            rows.append(row_dict)

        df = pd.DataFrame(rows)
        df = df.sort_values(by="Financial Year", ascending=True)
        return df

    @classmethod
    def format_growth_comparison_table(cls, result: Dict[str, Any]) -> pd.DataFrame:
        """
        Builds the growth comparison table from Stage 6 deterministic CalculationRecords:
        Columns: ["Company", "Prior Year", "Current Year", "YoY Growth", "Absolute Change"]
        """
        calc_records = result.get("calculation_records", [])
        if not calc_records:
            return pd.DataFrame()

        # Group by company and current year
        growth_by_key: Dict[str, Dict[str, Any]] = {}

        for rec in calc_records:
            calc_type = rec.get("calculation_type")
            operands = rec.get("operands", {})
            notes = rec.get("context_notes", [])
            co = "Unknown"
            for n in notes:
                if str(n).startswith("Company: "):
                    co = str(n).replace("Company: ", "").strip()
                    break

            if calc_type in ["yoy_growth", "absolute_change"]:
                # Identify years from operands: e.g. FY_2023, FY_2024 or year_prior, year_current
                years = [int(k.replace("FY_", "")) for k in operands.keys() if k.startswith("FY_")]
                if len(years) >= 2:
                    y_prior, y_curr = min(years), max(years)
                else:
                    y_prior = operands.get("year_prior", "N/A")
                    y_curr = operands.get("year_current", "N/A")

                key = f"{co}_{y_prior}_{y_curr}"
                if key not in growth_by_key:
                    growth_by_key[key] = {
                        "Company": co,
                        "Prior Year": y_prior,
                        "Current Year": y_curr,
                        "YoY Growth": "N/A",
                        "Absolute Change": "N/A"
                    }

                if calc_type == "yoy_growth":
                    growth_by_key[key]["YoY Growth"] = FinancialFormatter.format_percentage(
                        rec.get("result_value"), include_sign=True
                    )
                elif calc_type == "absolute_change":
                    unit = rec.get("result_unit", "")
                    growth_by_key[key]["Absolute Change"] = FinancialFormatter.format_value_with_unit(
                        rec.get("result_value"), unit=unit, include_sign=True
                    )

            elif calc_type == "cagr":
                years = [int(k.replace("FY_", "")) for k in operands.keys() if k.startswith("FY_")]
                if len(years) >= 2:
                    y_start, y_end = min(years), max(years)
                else:
                    y_start = operands.get("year_start", "N/A")
                    y_end = operands.get("year_end", "N/A")

                key = f"{co}_{y_start}_{y_end}_cagr"
                if key not in growth_by_key:
                    growth_by_key[key] = {
                        "Company": co,
                        "Prior Year": y_start,
                        "Current Year": y_end,
                        "YoY Growth": f"CAGR: {FinancialFormatter.format_percentage(rec.get('result_value'), include_sign=True)}",
                        "Absolute Change": "N/A (Multi-Year)"
                    }

        if not growth_by_key:
            return pd.DataFrame()

        df = pd.DataFrame(list(growth_by_key.values()))
        return df

    @classmethod
    def format_kpi_cards(cls, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Creates KPI summary cards using authoritative Stage 6 comparison results:
          1. Company A Latest Value
          2. Company B Latest Value
          3. Absolute Difference (A - B) from Stage 6
          4. Growth Difference (A YoY - B YoY) from Stage 6 calculation records
        """
        cards = []
        companies = result.get("companies", [])
        comp_table = result.get("comparison_table", [])
        common_unit = result.get("common_unit", "")
        calc_records = result.get("calculation_records", [])

        if not comp_table or len(companies) < 2:
            return cards

        co_a = companies[0]
        co_b = companies[1]

        # Get latest year with values
        latest_row = None
        for r in sorted(comp_table, key=lambda x: x.get("financial_year", 0), reverse=True):
            if r.get(co_a) is not None or r.get(co_b) is not None:
                latest_row = r
                break

        if not latest_row:
            return cards

        latest_yr = latest_row.get("financial_year")
        val_a = latest_row.get(co_a)
        val_b = latest_row.get(co_b)
        diff = latest_row.get("difference")

        # 1. Company A Latest
        cards.append({
            "label": f"{co_a} (FY{latest_yr})",
            "value": FinancialFormatter.format_value_with_unit(val_a, common_unit) if val_a is not None else "N/A",
            "subtext": f"Metric unit: {common_unit}",
            "icon": "🏢"
        })

        # 2. Company B Latest
        cards.append({
            "label": f"{co_b} (FY{latest_yr})",
            "value": FinancialFormatter.format_value_with_unit(val_b, common_unit) if val_b is not None else "N/A",
            "subtext": f"Metric unit: {common_unit}",
            "icon": "🏢"
        })

        # 3. Difference (A - B)
        diff_text = "N/A"
        diff_subtext = f"Variance ({co_a} vs {co_b})"
        if diff is not None:
            diff_text = FinancialFormatter.format_value_with_unit(diff, common_unit, include_sign=True)
            ratio = latest_row.get("ratio")
            if ratio is not None:
                diff_subtext = f"Ratio: {ratio:.2f}x ({co_a} / {co_b})"

        cards.append({
            "label": f"Difference ({co_a} - {co_b})",
            "value": diff_text,
            "subtext": diff_subtext,
            "icon": "⚖️"
        })

        # 4. Growth Difference (A YoY Growth - B YoY Growth)
        # Find latest YoY growth records for each company
        growth_a = None
        growth_b = None
        for rec in calc_records:
            if rec.get("calculation_type") == "yoy_growth":
                notes = " ".join(rec.get("context_notes", []))
                if co_a in notes and (growth_a is None or rec.get("result_value") is not None):
                    growth_a = rec.get("result_value")
                elif co_b in notes and (growth_b is None or rec.get("result_value") is not None):
                    growth_b = rec.get("result_value")

        if growth_a is not None and growth_b is not None:
            # Deterministic spread: A growth minus B growth
            spread = round(growth_a - growth_b, 2)
            cards.append({
                "label": "Growth Spread",
                "value": FinancialFormatter.format_percentage(spread, include_sign=True),
                "subtext": f"{co_a} ({growth_a:+.1f}%) vs {co_b} ({growth_b:+.1f}%)",
                "icon": "📊"
            })
        elif diff is not None:
            cards.append({
                "label": "Comparison Ratio",
                "value": f"{latest_row.get('ratio', 'N/A')}x" if latest_row.get("ratio") is not None else "N/A",
                "subtext": f"Relative size in FY{latest_yr}",
                "icon": "🔢"
            })

        return cards

    @classmethod
    def format_chart_data(cls, result: Dict[str, Any], chart_type: str = "multi_year") -> pd.DataFrame:
        """
        Transforms Stage 6 comparison table into a clean charting DataFrame.
        X-axis: Financial Year
        Series: Company A, Company B
        """
        comp_table = result.get("comparison_table", [])
        companies = result.get("companies", [])

        if not comp_table or not companies:
            return pd.DataFrame()

        rows = []
        for r in comp_table:
            yr = r.get("financial_year")
            row: Dict[str, Any] = {"Financial Year": int(yr)}
            has_val = False
            for co in companies:
                val = r.get(co)
                row[co] = val
                if val is not None:
                    has_val = True
            if has_val:
                rows.append(row)

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df = df.sort_values(by="Financial Year", ascending=True)
        # Set Financial Year as index for Streamlit chart compatibility
        df = df.set_index("Financial Year")
        return df

    @classmethod
    def format_provenance_table(cls, provenance_records: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Builds the 12-field Grounded SEC Filing Provenance matrix.
        Retains strict attribution per company.
        """
        if not provenance_records:
            return pd.DataFrame()

        rows = []
        for p in provenance_records:
            pages = p.get("pages", [])
            page_str = ", ".join(str(x) for x in pages) if isinstance(pages, list) else str(pages)

            rows.append({
                "Company": p.get("company", "Unknown"),
                "Financial Year": p.get("financial_year", "N/A"),
                "Document Year": p.get("document_year", "N/A"),
                "Metric Name": (p.get("metric_name") or "Unknown").replace("_", " ").title(),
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
        # Order by Company then Financial Year
        if "Company" in df.columns and "Financial Year" in df.columns:
            df = df.sort_values(by=["Company", "Financial Year"], ascending=[True, True])
        return df
