"""
Charts Component (Stage 10)
===========================
Renders interactive Altair / Plotly charts adhering strictly to the deep navy financial dashboard theme.
"""

import pandas as pd
from typing import List, Dict, Any, Optional
try:
    import streamlit as st
    import altair as alt
except ImportError:
    st = None
    alt = None


def render_company_chunks_bar_chart(df: pd.DataFrame) -> None:
    """
    Renders an Altair bar chart showing indexed chunks per enterprise.
    """
    if st is None or df.empty:
        return

    plot_df = df.copy()
    if "Indexed Chunks" in plot_df.columns:
        plot_df["Chunks"] = plot_df["Indexed Chunks"].astype(str).str.replace(",", "").astype(int)
    elif "chunks_count" in plot_df.columns:
        plot_df["Chunks"] = plot_df["chunks_count"]
    else:
        return

    if alt is not None:
        chart = (
            alt.Chart(plot_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#38BDF8")
            .encode(
                x=alt.X("Company:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-45, labelColor="#94A3B8")),
                y=alt.Y("Chunks:Q", title="Indexed Chunks", axis=alt.Axis(gridColor="rgba(255, 255, 255, 0.05)", labelColor="#94A3B8")),
                tooltip=[
                    alt.Tooltip("Company:N", title="Company"),
                    alt.Tooltip("Chunks:Q", title="Indexed Chunks", format=","),
                    alt.Tooltip("SEC 10-K Filings:Q", title="10-K Filings")
                ]
            )
            .properties(height=280)
            .configure_view(strokeWidth=0, fill="#182235")
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.bar_chart(plot_df.set_index("Company")["Chunks"])


def render_metric_trend_chart(
    years: List[int],
    values: List[float],
    metric_name: str = "Revenue",
    company: str = "Company"
) -> None:
    """Renders a multi-year line & point trend chart."""
    if st is None or not years or not values:
        return

    df = pd.DataFrame({
        "Fiscal Year": [str(y) for y in years],
        "Value": values
    })

    if alt is not None:
        base = alt.Chart(df).encode(
            x=alt.X("Fiscal Year:O", title="Fiscal Year", axis=alt.Axis(labelColor="#94A3B8", titleColor="#CBD5E1")),
            y=alt.Y("Value:Q", title=f"{metric_name} ($M)", axis=alt.Axis(gridColor="rgba(255, 255, 255, 0.05)", labelColor="#94A3B8", titleColor="#CBD5E1")),
            tooltip=[
                alt.Tooltip("Fiscal Year:O", title="Fiscal Year"),
                alt.Tooltip("Value:Q", title=metric_name, format=",.2f")
            ]
        )
        line = base.mark_line(color="#38BDF8", strokeWidth=3)
        points = base.mark_circle(size=80, color="#818CF8")
        chart = (line + points).properties(height=260).configure_view(strokeWidth=0, fill="#182235")
        st.altair_chart(chart, use_container_width=True)
    else:
        st.line_chart(df.set_index("Fiscal Year")["Value"])


def render_comparison_bar_chart(
    comparison_table: List[Dict[str, Any]],
    company_a: str,
    company_b: str,
    metric_name: str
) -> None:
    """Renders a grouped bar chart comparing Company A vs Company B across fiscal years."""
    if st is None or not comparison_table:
        return

    rows = []
    for row in comparison_table:
        yr = str(row.get("financial_year", ""))
        val_a = row.get(company_a, 0.0)
        val_b = row.get(company_b, 0.0)
        if val_a is not None:
            rows.append({"Year": yr, "Company": company_a, "Value": float(val_a)})
        if val_b is not None:
            rows.append({"Year": yr, "Company": company_b, "Value": float(val_b)})

    if not rows:
        return

    df = pd.DataFrame(rows)

    if alt is not None:
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Company:N", title=None, axis=alt.Axis(labels=False)),
                y=alt.Y("Value:Q", title=f"{metric_name} ($M)", axis=alt.Axis(gridColor="rgba(255, 255, 255, 0.05)", labelColor="#94A3B8")),
                color=alt.Color(
                    "Company:N",
                    scale=alt.Scale(domain=[company_a, company_b], range=["#38BDF8", "#818CF8"]),
                    legend=alt.Legend(title="Enterprise", orient="top", labelColor="#CBD5E1", titleColor="#F8FAFC")
                ),
                column=alt.Column("Year:O", title="Fiscal Year", header=alt.Header(labelColor="#CBD5E1", titleColor="#F8FAFC")),
                tooltip=[
                    alt.Tooltip("Company:N", title="Company"),
                    alt.Tooltip("Year:O", title="Fiscal Year"),
                    alt.Tooltip("Value:Q", title=metric_name, format=",.2f")
                ]
            )
            .properties(height=260)
            .configure_view(strokeWidth=0, fill="#182235")
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.write(df)
