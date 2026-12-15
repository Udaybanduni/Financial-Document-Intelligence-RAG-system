"""
Financial Document Intelligence & Analysis System
=================================================
Exploratory Data Analysis (EDA) Module for MSE-1

This module performs comprehensive exploratory data analysis across all
preprocessed financial filings stored in data/processed/.

Dynamic Discovery:
- Automatically discovers all company folders and JSON filings.
- No hardcoded company names in analytical routines.

Analytical Outputs:
1. Dataset Summary Statistics (12 required metrics).
2. Section-Level Distribution (per-company and corpus-wide).
3. Text Length Analysis (Word and character counts, mean/median/std).
4. Financial Terminology Frequency (Predefined domain terms & general corpus vocabulary).
5. Publication-Quality Visualizations (Matplotlib charts saved to experiments/eda/).
"""

import os
import sys
import glob
import json
import re
from collections import Counter
from typing import List, Dict, Any, Tuple

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CLI environments
import matplotlib.pyplot as plt

# Predefined domain financial terms for targeted frequency analysis
PREDEFINED_FINANCIAL_TERMS = [
    "revenue",
    "net sales",
    "operating income",
    "net income",
    "assets",
    "liabilities",
    "cash",
    "debt",
    "expenses",
    "earnings",
    "margin"
]

# Standard English stopwords to remove during general vocabulary analysis
# (carefully avoiding removal of financial terms)
STANDARD_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves", "also", "may", "will", "one", "two", "including",
    "within", "can", "see", "item", "page", "note", "part", "table", "december",
    "september", "june", "year", "ended", "period", "form", "report", "annual"
}


def load_all_processed_documents(processed_dir: str = "data/processed") -> List[Dict[str, Any]]:
    """
    Dynamically discover and load all preprocessed JSON files from processed_dir.
    """
    pattern = os.path.join(processed_dir, "*", "*.json")
    json_files = glob.glob(pattern)

    if not json_files:
        raise FileNotFoundError(f"No processed JSON documents found matching {pattern}")

    all_records: List[Dict[str, Any]] = []
    for file_path in sorted(json_files):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for record in data:
                # Augment record with token and character counts
                text = record.get("text", "")
                words = text.split()
                record["word_count"] = len(words)
                record["char_count"] = len(text)
                all_records.append(record)

    return all_records


# ============================================================
# 1. Dataset Summary EDA
# ============================================================

def compute_dataset_summary(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Calculate the 12 required dataset summary metrics across documents.
    """
    df = pd.DataFrame(records)

    summary_rows = []
    # Group by company and document
    grouped = df.groupby(["company", "source", "document_year", "document_type"])

    for (company, source, doc_year, doc_type), group in grouped:
        words = group["word_count"]
        chars = group["char_count"]
        unique_sections = group["section"].nunique()

        summary_rows.append({
            "Company": company,
            "Document": source,
            "Year": doc_year,
            "Type": doc_type,
            "Pages": len(group),
            "Total Words": int(words.sum()),
            "Total Characters": int(chars.sum()),
            "Average Words/Page": round(float(words.mean()), 2),
            "Median Words/Page": round(float(words.median()), 2),
            "Min Words/Page": int(words.min()),
            "Max Words/Page": int(words.max()),
            "Sections Detected": unique_sections
        })

    summary_df = pd.DataFrame(summary_rows)

    # Add overall Corpus Total Row
    corpus_words = df["word_count"]
    corpus_chars = df["char_count"]
    total_row = pd.DataFrame([{
        "Company": "CORPUS TOTAL / AVG",
        "Document": f"{df['source'].nunique()} Documents",
        "Year": "All",
        "Type": "All",
        "Pages": len(df),
        "Total Words": int(corpus_words.sum()),
        "Total Characters": int(corpus_chars.sum()),
        "Average Words/Page": round(float(corpus_words.mean()), 2),
        "Median Words/Page": round(float(corpus_words.median()), 2),
        "Min Words/Page": int(corpus_words.min()),
        "Max Words/Page": int(corpus_words.max()),
        "Sections Detected": df["section"].nunique()
    }])

    return pd.concat([summary_df, total_row], ignore_index=True)


# ============================================================
# 2. Section-Level EDA
# ============================================================

def compute_section_distribution(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Analyze section frequencies per company and corpus-wide.
    """
    df = pd.DataFrame(records)

    # Cross-tabulation of Section vs Company
    pivot = pd.crosstab(df["section"], df["company"], margins=True, margins_name="Corpus Total")
    pivot = pivot.sort_values(by="Corpus Total", ascending=False)
    pivot = pivot.reset_index()

    return pivot


# ============================================================
# 3. Text Length EDA
# ============================================================

def compute_page_statistics(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Analyze page-level word and character distributions (mean, median, min, max, std).
    """
    df = pd.DataFrame(records)

    stats_rows = []
    for company, group in df.groupby("company"):
        stats_rows.append({
            "Scope": company,
            "Total Pages": len(group),
            "Word Mean": round(float(group["word_count"].mean()), 2),
            "Word Median": round(float(group["word_count"].median()), 2),
            "Word StdDev": round(float(group["word_count"].std()), 2),
            "Word Min": int(group["word_count"].min()),
            "Word Max": int(group["word_count"].max()),
            "Char Mean": round(float(group["char_count"].mean()), 2),
            "Char Median": round(float(group["char_count"].median()), 2),
            "Char StdDev": round(float(group["char_count"].std()), 2),
            "Char Min": int(group["char_count"].min()),
            "Char Max": int(group["char_count"].max())
        })

    # Corpus-wide row
    stats_rows.append({
        "Scope": "Entire Corpus",
        "Total Pages": len(df),
        "Word Mean": round(float(df["word_count"].mean()), 2),
        "Word Median": round(float(df["word_count"].median()), 2),
        "Word StdDev": round(float(df["word_count"].std()), 2),
        "Word Min": int(df["word_count"].min()),
        "Word Max": int(df["word_count"].max()),
        "Char Mean": round(float(df["char_count"].mean()), 2),
        "Char Median": round(float(df["char_count"].median()), 2),
        "Char StdDev": round(float(df["char_count"].std()), 2),
        "Char Min": int(df["char_count"].min()),
        "Char Max": int(df["char_count"].max())
    })

    return pd.DataFrame(stats_rows)


# ============================================================
# 4. Financial Terminology EDA
# ============================================================

def compute_financial_terminology(records: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Part A: Predefined domain term frequency analysis.
    Part B: General corpus term frequency analysis with stopword filtering.
    """
    df = pd.DataFrame(records)
    companies = sorted(df["company"].unique().tolist())

    # --- Part A: Predefined Domain Terms ---
    term_rows = []
    for term in PREDEFINED_FINANCIAL_TERMS:
        # Match term as whole word/phrase
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        row = {"Financial Term": term}
        total = 0
        for comp in companies:
            comp_texts = df[df["company"] == comp]["text"]
            count = sum(len(pattern.findall(t)) for t in comp_texts)
            row[comp] = count
            total += count
        row["Corpus Total"] = total
        term_rows.append(row)

    predefined_df = pd.DataFrame(term_rows).sort_values(by="Corpus Total", ascending=False)

    # --- Part B: General Corpus Vocabulary ---
    general_counter: Counter = Counter()
    for text in df["text"]:
        # Extract lower-case alphabetic words of length >= 3
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        for tok in tokens:
            if tok not in STANDARD_STOPWORDS:
                general_counter[tok] += 1

    general_top = pd.DataFrame(
        general_counter.most_common(30),
        columns=["Corpus Term", "Frequency"]
    )

    return predefined_df, general_top


# ============================================================
# 5. Visualizations
# ============================================================

def generate_visualizations(
    summary_df: pd.DataFrame,
    section_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    fin_terms_df: pd.DataFrame,
    records: List[Dict[str, Any]],
    output_dir: str = "experiments/eda"
) -> None:
    """
    Generate 6 report-quality Matplotlib charts for MSE-1 documentation.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(records)

    # Set universal style
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8

    doc_rows = summary_df[summary_df["Company"] != "CORPUS TOTAL / AVG"]
    unique_companies = sorted(df["company"].unique().tolist())

    # Vibrant, distinct aesthetic palette supporting any number of companies
    base_colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
        "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"
    ]
    comp_color_map = {
        comp: base_colors[i % len(base_colors)]
        for i, comp in enumerate(unique_companies)
    }

    # 1. Documents per company
    fig, ax = plt.subplots(figsize=(max(8, len(unique_companies) * 0.9), 4.5), dpi=300)
    company_counts = doc_rows.groupby("Company")["Document"].count()
    colors = [comp_color_map.get(comp, "#1f77b4") for comp in company_counts.index]
    bars = ax.bar(range(len(company_counts)), company_counts.values, color=colors, width=0.55)
    ax.set_xticks(range(len(company_counts)))
    ax.set_xticklabels(company_counts.index, rotation=35, ha="right", fontsize=9)
    ax.set_title("Documents per Company (Corpus)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Document Count", fontsize=10)
    ax.set_ylim(0, max(company_counts.values) + 1.2)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 0.08, f"{int(yval)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "documents_per_company.png"))
    plt.close()

    # 2. Pages per document
    fig, ax = plt.subplots(figsize=(max(14, len(doc_rows) * 0.45), 6), dpi=300)
    doc_labels = [f"{r['Company']} {r['Year']}" for _, r in doc_rows.iterrows()]
    doc_colors = [comp_color_map.get(r["Company"], "#333333") for _, r in doc_rows.iterrows()]
    bars = ax.bar(range(len(doc_rows)), doc_rows["Pages"], color=doc_colors, width=0.65)
    ax.set_xticks(range(len(doc_rows)))
    ax.set_xticklabels(doc_labels, rotation=55, ha="right", fontsize=7.5)
    ax.set_title("Total Processed Pages per Document (Corpus)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Pages", fontsize=10)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 3, f"{int(yval)}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pages_per_document.png"))
    plt.close()

    # 3. Section distribution (Top 10 sections)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    sec_subset = section_df[section_df["section"] != "Corpus Total"].head(10)
    ax.barh(sec_subset["section"][::-1], sec_subset["Corpus Total"][::-1], color="#3b528b", height=0.6)
    ax.set_title("Top 10 Detected Sections by Page Count (Corpus-Wide)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Pages Assigned", fontsize=10)
    for i, (v, name) in enumerate(zip(sec_subset["Corpus Total"][::-1], sec_subset["section"][::-1])):
        ax.text(v + 0.5, i, f"{int(v)}", va="center", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "section_distribution.png"))
    plt.close()

    # 4. Words-per-page distribution
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    for comp in unique_companies:
        color = comp_color_map[comp]
        subset = df[df["company"] == comp]["word_count"]
        ax.hist(subset, bins=25, alpha=0.35, label=f"{comp} (Med: {int(subset.median())})", color=color)
    ax.set_title("Distribution of Page Word Counts by Company", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Words per Page", fontsize=10)
    ax.set_ylabel("Number of Pages", fontsize=10)
    ax.legend(frameon=True, ncol=2, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "words_per_page_distribution.png"))
    plt.close()

    # 5. Top financial terms
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    sorted_terms = fin_terms_df.sort_values(by="Corpus Total", ascending=True)
    ax.barh(sorted_terms["Financial Term"], sorted_terms["Corpus Total"], color="#21918c", height=0.6)
    ax.set_title("Frequency of Key Financial Domain Terminology (Entire Corpus)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Total Occurrences", fontsize=10)
    for i, v in enumerate(sorted_terms["Corpus Total"]):
        ax.text(v + 10, i, f"{int(v)}", va="center", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "top_financial_terms.png"))
    plt.close()

    # 6. Average words per page by company
    fig, ax = plt.subplots(figsize=(max(8, len(unique_companies) * 0.9), 4.5), dpi=300)
    comp_avg = df.groupby("company")["word_count"].mean()
    colors = [comp_color_map.get(comp, "#1f77b4") for comp in comp_avg.index]
    bars = ax.bar(range(len(comp_avg)), comp_avg.values, color=colors, width=0.55)
    ax.set_xticks(range(len(comp_avg)))
    ax.set_xticklabels(comp_avg.index, rotation=35, ha="right", fontsize=9)
    ax.set_title("Average Words per Page by Company", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Average Word Count", fontsize=10)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 10, f"{yval:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "average_words_per_page.png"))
    plt.close()

    # 7. Documents per year
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
    year_counts = doc_rows.groupby("Year")["Document"].count()
    bars = ax.bar([str(y) for y in year_counts.index], year_counts.values, color="#3b528b", width=0.5)
    ax.set_title("Documents per Document Year (Corpus)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Filings", fontsize=10)
    ax.set_xlabel("Document Year", fontsize=10)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 0.1, f"{int(yval)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "documents_per_year.png"))
    plt.close()

    # 8. Pages per company
    fig, ax = plt.subplots(figsize=(max(8, len(unique_companies) * 0.9), 4.5), dpi=300)
    comp_pages = df.groupby("company")["page"].count()
    colors = [comp_color_map.get(comp, "#1f77b4") for comp in comp_pages.index]
    bars = ax.bar(range(len(comp_pages)), comp_pages.values, color=colors, width=0.55)
    ax.set_xticks(range(len(comp_pages)))
    ax.set_xticklabels(comp_pages.index, rotation=35, ha="right", fontsize=9)
    ax.set_title("Total Processed Pages per Company", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Page Count", fontsize=10)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 15, f"{int(yval):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pages_per_company.png"))
    plt.close()

    # 9. Words per company
    fig, ax = plt.subplots(figsize=(max(8, len(unique_companies) * 0.9), 4.5), dpi=300)
    comp_words = df.groupby("company")["word_count"].sum()
    colors = [comp_color_map.get(comp, "#1f77b4") for comp in comp_words.index]
    bars = ax.bar(range(len(comp_words)), comp_words.values, color=colors, width=0.55)
    ax.set_xticks(range(len(comp_words)))
    ax.set_xticklabels(comp_words.index, rotation=35, ha="right", fontsize=9)
    ax.set_title("Total Word Count per Company", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Total Words", fontsize=10)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, yval + 10000, f"{int(yval):,}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "words_per_company.png"))
    plt.close()


# ============================================================
# Main EDA Execution
# ============================================================

def run_eda(
    processed_dir: str = "data/processed",
    output_dir: str = "experiments/eda"
) -> Dict[str, Any]:
    """
    Execute end-to-end MSE-1 EDA and save all CSVs and visualizations.
    """
    print("=" * 60)
    print("STARTING MSE-1 EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # 1. Load documents
    records = load_all_processed_documents(processed_dir)
    print(f"Loaded {len(records)} page records across {len(set(r['company'] for r in records))} companies.")

    os.makedirs(output_dir, exist_ok=True)

    # 2. Dataset summary
    summary_df = compute_dataset_summary(records)
    summary_csv = os.path.join(output_dir, "dataset_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Dataset Summary saved to: {summary_csv}")

    # 3. Section distribution
    section_df = compute_section_distribution(records)
    section_csv = os.path.join(output_dir, "section_distribution.csv")
    section_df.to_csv(section_csv, index=False)
    print(f"Section Distribution saved to: {section_csv}")

    # 4. Text length statistics
    page_stats_df = compute_page_statistics(records)
    page_stats_csv = os.path.join(output_dir, "page_statistics.csv")
    page_stats_df.to_csv(page_stats_csv, index=False)
    print(f"Page Length Statistics saved to: {page_stats_csv}")

    # 5. Financial terminology
    fin_terms_df, general_vocab_df = compute_financial_terminology(records)
    fin_terms_csv = os.path.join(output_dir, "financial_terms.csv")
    fin_terms_df.to_csv(fin_terms_csv, index=False)
    print(f"Financial Terminology Frequency saved to: {fin_terms_csv}")

    # 6. Generate Visualizations
    generate_visualizations(
        summary_df=summary_df,
        section_df=section_df,
        stats_df=page_stats_df,
        fin_terms_df=fin_terms_df,
        records=records,
        output_dir=output_dir
    )
    print(f"Generated 6 report-quality charts in: {output_dir}")

    # Print Key Tables
    print("\n" + "=" * 60)
    print("DATASET SUMMARY TABLE (MSE-1)")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("PAGE-LEVEL TEXT LENGTH STATISTICS")
    print("=" * 60)
    print(page_stats_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("KEY FINANCIAL TERMINOLOGY FREQUENCY")
    print("=" * 60)
    print(fin_terms_df.to_string(index=False))
    print("=" * 60 + "\n")

    return {
        "summary_df": summary_df,
        "section_df": section_df,
        "page_stats_df": page_stats_df,
        "fin_terms_df": fin_terms_df,
        "records_count": len(records)
    }


if __name__ == "__main__":
    results = run_eda()
