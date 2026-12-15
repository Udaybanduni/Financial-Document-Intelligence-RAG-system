"""
Financial Number Formatters (Stage 10 - Phase 3)
=================================================
Formats financial values, deterministic calculation records,
provenance matrices, and chart datasets for professional institutional presentation.
"""

from typing import Optional, Union, List, Dict, Any
import pandas as pd


class FinancialFormatter:
    """
    Standardized formatting helpers for financial values and indicators.
    Pure presentation layer: Does NOT recalculate or modify authoritative Stage 6 results.
    """

    @staticmethod
    def format_currency(
        value: Optional[Union[float, int]],
        unit: str = "USD million",
        include_sign: bool = False
    ) -> str:
        """
        Formats numbers into standard financial representation: e.g., $383,285.00 M.
        """
        if value is None:
            return "N/A"
        try:
            val_float = float(value)
            sign = "+" if include_sign and val_float > 0 else ""
            if abs(val_float) >= 1_000_000:
                return f"{sign}${val_float / 1_000_000:,.2f} T"
            elif abs(val_float) >= 1_000:
                return f"{sign}${val_float:,.1f} M"
            else:
                return f"{sign}${val_float:,.2f}"
        except (ValueError, TypeError):
            return str(value)

    @staticmethod
    def format_percentage(
        value: Optional[Union[float, int]],
        decimal_places: int = 2,
        include_sign: bool = True
    ) -> str:
        """
        Formats percentage numbers: e.g., +15.20% or -2.80%.
        """
        if value is None:
            return "N/A"
        try:
            val_float = float(value)
            sign = "+" if include_sign and val_float > 0 else ""
            return f"{sign}{val_float:.{decimal_places}f}%"
        except (ValueError, TypeError):
            return str(value)

    @staticmethod
    def format_ratio(
        value: Optional[Union[float, int]],
        decimal_places: int = 2
    ) -> str:
        """
        Formats multiples and ratios: e.g., 1.45x.
        """
        if value is None:
            return "N/A"
        try:
            val_float = float(value)
            return f"{val_float:.{decimal_places}f}x"
        except (ValueError, TypeError):
            return str(value)

    @classmethod
    def format_value_with_unit(
        cls,
        value: Optional[Union[float, int]],
        unit: Optional[str] = None,
        include_sign: bool = False
    ) -> str:
        """
        Formats a value respecting Stage 6 authoritative units.
        Handles percentages, per-share amounts, million, billion, and unresolved units.
        """
        if value is None:
            return "N/A"
        try:
            val_float = float(value)
        except (ValueError, TypeError):
            return str(value)

        unit_clean = (unit or "").lower().strip()

        if unit_clean in ["%", "percentage", "pct"]:
            return cls.format_percentage(val_float, decimal_places=2, include_sign=include_sign)

        if unit_clean in ["usd_per_share", "$ per share", "per_share", "eps"]:
            sign = "+" if include_sign and val_float > 0 else ""
            return f"{sign}${val_float:,.2f} per share"

        if "billion" in unit_clean:
            sign = "+" if include_sign and val_float > 0 else ""
            return f"{sign}${val_float:,.2f} B"

        if "million" in unit_clean:
            sign = "+" if include_sign and val_float > 0 else ""
            return f"{sign}${val_float:,.2f} M"

        if "thousand" in unit_clean:
            sign = "+" if include_sign and val_float > 0 else ""
            return f"{sign}${val_float:,.2f} K"

        if unit_clean in ["unresolved", "unknown"]:
            sign = "+" if include_sign and val_float > 0 else ""
            return f"{sign}{val_float:,.2f} (unresolved unit)"

        sign = "+" if include_sign and val_float > 0 else ""
        unit_display = f" {unit}" if unit else ""
        return f"{sign}{val_float:,.2f}{unit_display}"

    @classmethod
    def format_calculation_record(
        cls,
        record: Any
    ) -> Dict[str, Any]:
        """
        Formats a Stage 6 CalculationRecord (or equivalent dict) into clean UI presentation components.
        Does NOT alter operands, formulas, or results.
        """
        rec_dict = record.to_dict() if hasattr(record, "to_dict") else (record if isinstance(record, dict) else {})

        calc_type = rec_dict.get("calculation_type", "Calculation")
        formula = rec_dict.get("formula", "N/A")
        result_value = rec_dict.get("result_value")
        result_unit = rec_dict.get("result_unit", "")
        operands = rec_dict.get("operands", {})
        explanation = rec_dict.get("formatted_explanation", "")
        notes = rec_dict.get("context_notes", [])
        provenance = rec_dict.get("provenance", {})

        formatted_result = cls.format_value_with_unit(
            result_value,
            unit=result_unit,
            include_sign=(calc_type in ["yoy_growth", "absolute_change", "cagr"])
        )

        formatted_operands: Dict[str, str] = {}
        for op_name, op_val in operands.items():
            formatted_operands[op_name] = cls.format_value_with_unit(op_val, unit=None)

        type_labels = {
            "yoy_growth": "Year-over-Year Growth",
            "absolute_change": "Absolute Financial Change",
            "margin": "Financial Margin Analysis",
            "cagr": "Compound Annual Growth Rate (CAGR)"
        }

        return {
            "type": calc_type,
            "display_title": type_labels.get(calc_type, calc_type.replace("_", " ").title()),
            "formula": formula,
            "raw_result": result_value,
            "unit": result_unit,
            "formatted_result": formatted_result,
            "operands": formatted_operands,
            "explanation": explanation,
            "notes": notes,
            "provenance": provenance
        }

    @classmethod
    def format_historical_table(
        cls,
        extracted_values: List[Any]
    ) -> pd.DataFrame:
        """
        Transforms a list of Stage 6 ExtractedFinancialValue instances into a clean historical DataFrame.
        """
        rows: List[Dict[str, Any]] = []
        for val in extracted_values:
            d = val.to_dict() if hasattr(val, "to_dict") else (val if isinstance(val, dict) else {})
            fy = d.get("financial_year")
            raw_v = d.get("raw_value")
            unit = d.get("unit", "")
            raw_tok = d.get("raw_token", "")
            sec = d.get("section", "N/A")
            src = d.get("source_file", "N/A")

            rows.append({
                "Financial Year": int(fy) if fy is not None else "N/A",
                "Value": raw_v if raw_v is not None else 0.0,
                "Formatted Value": cls.format_value_with_unit(raw_v, unit),
                "Unit": unit,
                "Raw Token": raw_tok,
                "Section": sec,
                "Source File": src
            })

        if not rows:
            return pd.DataFrame(columns=["Financial Year", "Value", "Formatted Value", "Unit", "Raw Token", "Section", "Source File"])

        df = pd.DataFrame(rows)
        # Deduplicate and sort by financial year
        df = df.sort_values(by="Financial Year", ascending=True).reset_index(drop=True)
        return df

    @classmethod
    def format_provenance_table(
        cls,
        extracted_values: List[Any]
    ) -> pd.DataFrame:
        """
        Builds a comprehensive 12-field audit provenance DataFrame from Stage 6 extracted values.
        """
        rows: List[Dict[str, Any]] = []
        for val in extracted_values:
            d = val.to_dict() if hasattr(val, "to_dict") else (val if isinstance(val, dict) else {})
            rows.append({
                "Company": d.get("company", "N/A"),
                "Financial Year": d.get("financial_year", "N/A"),
                "Document Year": d.get("document_year", "N/A"),
                "Metric": d.get("metric_name", "N/A"),
                "Raw Token": d.get("raw_token", "N/A"),
                "Raw Value": d.get("raw_value", 0.0),
                "Unit": d.get("unit", "N/A"),
                "Normalized (USD)": f"${d.get('normalized_usd', 0.0):,.0f}" if d.get("normalized_usd") is not None else "N/A",
                "Source File": d.get("source_file", "N/A"),
                "Page": d.get("page", "N/A"),
                "Chunk ID": d.get("chunk_id", "N/A"),
                "Section": d.get("section", "N/A"),
                "Confidence": f"{float(d.get('confidence', 0.90)):.0%}" if d.get("confidence") is not None else "90%",
                "Source Type": d.get("extraction_source", "table_row")
            })

        if not rows:
            return pd.DataFrame(columns=[
                "Company", "Financial Year", "Document Year", "Metric", "Raw Token",
                "Raw Value", "Unit", "Normalized (USD)", "Source File", "Page",
                "Chunk ID", "Section", "Confidence", "Source Type"
            ])

        df = pd.DataFrame(rows)
        return df

    @classmethod
    def format_chart_data(
        cls,
        extracted_values: List[Any],
        calculation_records: Optional[List[Any]] = None
    ) -> pd.DataFrame:
        """
        Prepares a DataFrame ready for Streamlit charts (st.line_chart, st.bar_chart).
        Uses strictly authoritative Stage 6 financial values.
        """
        rows: List[Dict[str, Any]] = []
        for val in extracted_values:
            d = val.to_dict() if hasattr(val, "to_dict") else (val if isinstance(val, dict) else {})
            fy = d.get("financial_year")
            raw_v = d.get("raw_value")
            metric = d.get("metric_name", "Metric")
            unit = d.get("unit", "")
            if fy is not None and raw_v is not None:
                col_name = f"{metric.replace('_', ' ').title()} ({unit})"
                rows.append({
                    "Financial Year": str(fy),
                    col_name: float(raw_v)
                })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        # Deduplicate by year taking first
        df = df.drop_duplicates(subset=["Financial Year"]).sort_values(by="Financial Year")
        df = df.set_index("Financial Year")
        return df
