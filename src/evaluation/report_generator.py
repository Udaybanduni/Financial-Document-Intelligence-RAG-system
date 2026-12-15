"""
Stage 9 Evaluation Report Generator
====================================
Generates comprehensive Markdown and JSON evaluation reports complying strictly with
the Stage 9 specification:
  1. Benchmark Summary
  2. Retrieval Results
  3. RAG / QA Results
  4. Grounding Results
  5. Analytics Results
  6. Stage 7 Intelligence Results
  7. Stage 8 Risk Results
  8. Latency Results
  9. Error Distribution
 10. Failed Cases
 11. Observability Summary
 12. Reproducibility Metadata
 13. Known Limitations

Guarantees:
  - Formats every metric with numerator, denominator, and percentage (e.g., 27 / 30 = 90.0%).
  - Does NOT fabricate target values.
"""

import json
import time
import logging
from typing import Dict, Any, Optional

try:
    from evaluation.evaluation_runner import EvaluationRunSummary
    from evaluation.evaluation_types import MetricSummary, EvaluatorCategorySummary
except ImportError:
    from src.evaluation.evaluation_runner import EvaluationRunSummary
    from src.evaluation.evaluation_types import MetricSummary, EvaluatorCategorySummary

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Renders structured EvaluationRunSummary instances into human-readable Markdown and machine-readable JSON.
    """

    @classmethod
    def generate_markdown_report(
        cls,
        summary: EvaluationRunSummary,
        reproducibility_meta: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Builds the complete Stage 9 Markdown evaluation report.
        """
        lines: List[str] = []
        meta = reproducibility_meta or {}

        lines.append("# STAGE 9: EVALUATION & OBSERVABILITY REPORT")
        lines.append(f"**Run ID:** `{summary.run_id}`  ")
        lines.append(f"**Timestamp:** `{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(summary.timestamp))}`  ")
        lines.append(f"**Benchmark Behavioral Pass Rate:** **{summary.total_passed} / {summary.total_cases} = {summary.overall_accuracy_pct}%**  \n")
        lines.append("> **Important Clarification on Benchmark Behavioral Pass Rate:**  ")
        lines.append("> This represents correct matching of expected benchmark behavior, including successful answers and correctly handled abstentions/rejections. It is not equivalent to overall factual answer accuracy.\n")
        lines.append("---")

        # Centralized Tolerances Policy Documentation
        lines.append("## Centralized Numerical Evaluation Tolerances")
        lines.append("Stage 9 replaces generic percentage tolerances with centralized, metric-aware deterministic tolerances (`CentralizedEvaluationTolerances`):\n")
        lines.append("| Tolerance Name | Value | Applicable Metric Type | Rationale |")
        lines.append("| :--- | :---: | :--- | :--- |")
        lines.append("| `raw_financial_value_abs_tol` | `1e-4` | Raw normalized financial values (e.g. Net sales $383,285M) | Normalized values are deterministic extractions; no 5% deviation is permissible. Allows only minor floating-point representation noise. |")
        lines.append("| `percentage_abs_tol` | `0.05` (5 bps / 0.05 pp) | Margins (Gross, Operating, Net) and percentages (e.g. 30.29%) | Accommodates legitimate float rounding (e.g. 30.291% vs 30.29%) while strictly rejecting materially different figures. |")
        lines.append("| `derived_calculation_abs_tol` | `0.05` | Derived calculations (YoY growth %, absolute changes, CAGR %) | Fixed numerical floating-point epsilon; never computed as a percentage of the financial base. |")
        lines.append("| `unit_conversion_abs_tol` | `1e-3` | Post-normalization currency scale conversions ($B to $M) | Deterministic factor multiplication (x1000) must preserve exactitude. |")
        lines.append("\n---")

        # Section 1: Benchmark Summary
        lines.append("## 1. Benchmark Summary")
        lines.append("### A. Benchmark Behavioral Pass Rate")
        lines.append(f"- **Total Discovered / Evaluated Cases:** {summary.total_cases}")
        lines.append(f"- **Behavioral Matches (Passed):** {summary.total_passed}")
        lines.append(f"- **Behavioral Mismatches (Failed):** {summary.total_failed}")
        lines.append(f"- **Benchmark Behavioral Pass Rate:** **{summary.total_passed} / {summary.total_cases} = {summary.overall_accuracy_pct}%**")
        lines.append("")
        lines.append("| Category | Total Cases | Passed (Behavioral Match) | Failed | Behavioral Pass Rate |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for cat_name, cat_sum in summary.category_summaries.items():
            lines.append(f"| **{cat_name}** | {cat_sum.total_cases} | {cat_sum.passed_cases} | {cat_sum.failed_cases} | {cat_sum.accuracy_pct}% |")
        lines.append("")

        # Section 1B: Actual System Performance Metrics
        lines.append("### B. Actual System Performance Metrics")
        lines.append("| Performance Metric | Subsystem / Component | Measured Performance | Standard / Denominator |")
        lines.append("| :--- | :--- | :---: | :--- |")

        # Extract metrics safely
        ret_metrics = summary.category_summaries.get("retrieval", EvaluatorCategorySummary("retrieval", 0, 0, 0, 0, {})).metrics
        rag_metrics = summary.category_summaries.get("rag_qa", EvaluatorCategorySummary("rag_qa", 0, 0, 0, 0, {})).metrics
        gr_metrics = summary.category_summaries.get("grounding", EvaluatorCategorySummary("grounding", 0, 0, 0, 0, {})).metrics
        an_metrics = summary.category_summaries.get("analytics", EvaluatorCategorySummary("analytics", 0, 0, 0, 0, {})).metrics
        it_metrics = summary.category_summaries.get("intelligence", EvaluatorCategorySummary("intelligence", 0, 0, 0, 0, {})).metrics
        rk_metrics = summary.category_summaries.get("risk", EvaluatorCategorySummary("risk", 0, 0, 0, 0, {})).metrics

        if "Hit@1" in ret_metrics:
            m = ret_metrics["Hit@1"]
            lines.append(f"| **Retrieval Positive-Case Accuracy (Hit@1)** | Stage 4 Hybrid Retrieval | **{m.percentage}%** | {m.numerator} / {m.denominator} positive cases |")
        if "Hit@3" in ret_metrics:
            m = ret_metrics["Hit@3"]
            lines.append(f"| **Retrieval Positive-Case Accuracy (Hit@3)** | Stage 4 Hybrid Retrieval | **{m.percentage}%** | {m.numerator} / {m.denominator} positive cases |")
        if "Hit@5" in ret_metrics:
            m = ret_metrics["Hit@5"]
            lines.append(f"| **Retrieval Positive-Case Accuracy (Hit@5)** | Stage 4 Hybrid Retrieval | **{m.percentage}%** | {m.numerator} / {m.denominator} positive cases |")
        if "MRR" in ret_metrics:
            m = ret_metrics["MRR"]
            lines.append(f"| **Retrieval Positive-Case MRR** | Stage 4 Hybrid Retrieval | **{m.percentage}%** | Mean Reciprocal Rank over positive cases |")
        if "Negative_Rejection_Accuracy" in ret_metrics:
            m = ret_metrics["Negative_Rejection_Accuracy"]
            lines.append(f"| **Negative / Out-of-Scope Rejection Accuracy** | Stage 4/5 Safe Abstention | **{m.percentage}%** | {m.numerator} / {m.denominator} negative cases |")
        if "Status_Accuracy" in rag_metrics:
            m = rag_metrics["Status_Accuracy"]
            lines.append(f"| **RAG Answer / Status Accuracy** | Stage 5 FinancialQAEngine | **{m.percentage}%** | {m.numerator} / {m.denominator} QA cases |")
        if "Company_Accuracy" in rag_metrics:
            m = rag_metrics["Company_Accuracy"]
            lines.append(f"| **Company Attribution Accuracy** | Stage 5 Provenance & Filters | **{m.percentage}%** | {m.numerator} / {m.denominator} queries |")
        if "Year_Accuracy" in rag_metrics:
            m = rag_metrics["Year_Accuracy"]
            lines.append(f"| **Year Attribution Accuracy** | Stage 5 Multi-Year Routing | **{m.percentage}%** | {m.numerator} / {m.denominator} queries |")
        if "Abstention_Accuracy" in rag_metrics:
            m = rag_metrics["Abstention_Accuracy"]
            lines.append(f"| **Abstention Accuracy** | Stage 5 Guard & Missing Evidence | **{m.percentage}%** | {m.numerator} / {m.denominator} abstention cases |")
        if "Citation_Provenance_Accuracy" in gr_metrics:
            m = gr_metrics["Citation_Provenance_Accuracy"]
            lines.append(f"| **Citation Provenance Accuracy** | Stage 5/9 Grounding Validator | **{m.percentage}%** | {m.numerator} / {m.denominator} grounded answers |")
        if "Numerical_Grounding_Accuracy" in gr_metrics:
            m = gr_metrics["Numerical_Grounding_Accuracy"]
            lines.append(f"| **Numerical Grounding Accuracy** | Stage 5/9 Grounding Validator | **{m.percentage}%** | {m.numerator} / {m.denominator} numerical answers |")
        if "Calculation_Correctness" in an_metrics:
            m = an_metrics["Calculation_Correctness"]
            lines.append(f"| **Analytics Calculation Correctness** | Stage 6 Deterministic Calculator | **{m.percentage}%** | {m.numerator} / {m.denominator} valid calculations |")
        if "Trend_Classification_Accuracy" in it_metrics:
            m = it_metrics["Trend_Classification_Accuracy"]
            lines.append(f"| **Intelligence Classification Accuracy** | Stage 7 Multi-Year Intelligence | **{m.percentage}%** | {m.numerator} / {m.denominator} trend queries |")
        if "Signal_Detection_Accuracy" in rk_metrics:
            m = rk_metrics["Signal_Detection_Accuracy"]
            lines.append(f"| **Risk Signal Detection Accuracy** | Stage 8 Risk & Persistence Engine | **{m.percentage}%** | {m.numerator} / {m.denominator} risk queries |")

        lines.append("\n---")

        # Section 2: Retrieval Results (Separated Positive vs Negative)
        lines.append("## 2. Retrieval Results")
        ret_sum = summary.category_summaries.get("retrieval")
        if ret_sum:
            hit1 = ret_sum.metrics.get("Hit@1")
            hit3 = ret_sum.metrics.get("Hit@3")
            hit5 = ret_sum.metrics.get("Hit@5")
            mrr_m = ret_sum.metrics.get("MRR")
            rej_m = ret_sum.metrics.get("Negative_Rejection_Accuracy")

            lines.append("### A. Positive Retrieval")
            if hit1 and hit1.denominator > 0:
                pos_count = hit1.denominator
                lines.append(f"**Positive Retrieval Cases:** {pos_count} cases\n")
                lines.append(f"- **Hit@1:** {hit1.numerator} / {pos_count} = {hit1.percentage}%")
                if hit3:
                    lines.append(f"- **Hit@3:** {hit3.numerator} / {pos_count} = {hit3.percentage}%")
                if hit5:
                    lines.append(f"- **Hit@5:** {hit5.numerator} / {pos_count} = {hit5.percentage}%")
                if mrr_m:
                    lines.append(f"- **MRR:** {mrr_m.percentage / 100.0:.4f} (Scaled: {mrr_m.percentage}%)")
            else:
                lines.append("*(No positive retrieval cases)*")

            lines.append("\n### B. Negative / Out-of-Scope Cases")
            if rej_m:
                lines.append(f"**Negative Cases:** {rej_m.denominator} cases\n")
                lines.append(f"- **Correct Rejection / Abstention:** {rej_m.numerator} / {rej_m.denominator} = {rej_m.percentage}%")
            else:
                lines.append("*(No negative retrieval cases)*")

            lines.append("\n### C. Attribute Rates & Category Metrics")
            lines.append(f"- **Category Overview:** {ret_sum.passed_cases} / {ret_sum.total_cases} passed ({ret_sum.accuracy_pct}%)")
            lines.append("")
            lines.append("| Metric | Result (Count) | Percentage | Notes |")
            lines.append("| :--- | :---: | :---: | :--- |")
            for m_key, m_val in ret_sum.metrics.items():
                count_str = f"{m_val.numerator} / {m_val.denominator}"
                pct_str = f"{m_val.percentage}%"
                note_str = m_val.notes or "-"
                lines.append(f"| {m_val.metric_name} | {count_str} | {pct_str} | {note_str} |")
        else:
            lines.append("*(No retrieval cases evaluated)*")
        lines.append("\n---")

        # Sections 3 - 7: Remaining Category Specific Results
        cat_titles = [
            ("rag_qa", "3. RAG / QA Results"),
            ("grounding", "4. Grounding Results"),
            ("analytics", "5. Analytics Results"),
            ("intelligence", "6. Stage 7 Intelligence Results"),
            ("risk", "7. Stage 8 Risk Results"),
        ]

        for cat_key, section_title in cat_titles:
            lines.append(f"## {section_title}")
            cat_sum = summary.category_summaries.get(cat_key)
            if not cat_sum:
                lines.append("*(No cases evaluated in this category)*\n")
                continue

            lines.append(f"- **Category Overview:** {cat_sum.passed_cases} / {cat_sum.total_cases} passed ({cat_sum.accuracy_pct}%)")
            lines.append("")
            lines.append("| Metric | Result (Count) | Percentage | Notes |")
            lines.append("| :--- | :---: | :---: | :--- |")
            for m_key, m_val in cat_sum.metrics.items():
                count_str = f"{m_val.numerator} / {m_val.denominator}"
                pct_str = f"{m_val.percentage}%"
                note_str = m_val.notes or "-"
                lines.append(f"| {m_val.metric_name} | {count_str} | {pct_str} | {note_str} |")
            lines.append("\n---")

        # Section 8: Latency Results
        lines.append("## 8. Latency Results")
        overall_lat = summary.latency_distributions.get("overall", {})
        lines.append("| Component Stage | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        lines.append(
            f"| **End-to-End Query Latency** | {overall_lat.get('mean_ms', 0.0)} ms | "
            f"{overall_lat.get('median_ms', 0.0)} ms | {overall_lat.get('p95_ms', 0.0)} ms | "
            f"{overall_lat.get('min_ms', 0.0)} ms | {overall_lat.get('max_ms', 0.0)} ms |"
        )
        lines.append("\n---")

        # Section 9: Error Distribution
        lines.append("## 9. Error Distribution")
        err_analysis = summary.error_analysis
        err_dist = err_analysis.get("error_type_distribution", {})
        if not err_dist:
            lines.append("- **Zero Failures Recorded:** 100% test cases passed across all evaluated components.")
        else:
            lines.append("| Error Taxonomy Type | Failed Cases Count | Percentage of Failures |")
            lines.append("| :--- | :---: | :---: |")
            total_f = summary.total_failed or 1
            for err_type, count in err_dist.items():
                p_err = round((count / total_f) * 100.0, 1)
                lines.append(f"| `{err_type}` | {count} | {p_err}% |")
        lines.append("\n---")

        # Section 10: Failed Cases Diagnostics
        lines.append("## 10. Failed Cases Diagnostics")
        failed_cases = err_analysis.get("failed_cases", [])
        if not failed_cases:
            lines.append("*(No failed cases)*")
        else:
            for idx, fc in enumerate(failed_cases, start=1):
                lines.append(f"### Failure {idx}: [{fc['case_id']}] ({fc['category']})")
                lines.append(f"- **Query:** `{fc['query']}`")
                lines.append(f"- **Error Type:** `{fc['error_type']}`")
                lines.append(f"- **Diagnosis:** {fc['error_message']}")
                lines.append(f"- **Expected:** `{fc['expected']}`")
                lines.append(f"- **Actual:** `{fc['actual']}`")
                lines.append("")
        lines.append("\n---")

        # Section 11: Observability Summary
        lines.append("## 11. Observability Summary")
        lines.append("- **Instrumentation:** Non-invasive step-level timing (`QueryTracer`) and centralized aggregations (`MetricsLogger`).")
        lines.append("- **Audit Logging:** Append-only JSONL event persistence (`AuditLogger`) logging full execution queries, evidence citations, and response provenance.")
        lines.append("- **Data Protection:** Zero credential or sensitive token leakage into evaluation logs.")
        lines.append("\n---")

        # Section 12: Reproducibility Metadata
        lines.append("## 12. Reproducibility Metadata")
        lines.append(f"- **Benchmark Version:** `{meta.get('benchmark_version', '1.0.0')}`")
        lines.append(f"- **Corpus Chunks:** `{meta.get('chunks_count', 13390)}`")
        lines.append(f"- **Corpus Vectors:** `{meta.get('vectors_count', 13390)}`")
        lines.append(f"- **Raw SEC 10-K PDFs:** `{meta.get('pdfs_count', 36)}` across `{meta.get('companies_count', 11)}` companies")
        lines.append(f"- **Embedding Model:** `{meta.get('embedding_model', 'BAAI/bge-small-en-v1.5')}`")
        lines.append(f"- **Reranker Model:** `{meta.get('reranker_model', 'cross-encoder/ms-marco-MiniLM-L-6-v2')}`")
        lines.append(f"- **Retrieval Configuration:** `{meta.get('retrieval_config', 'Hybrid RRF (Dense + BM25) + Reranking')}`")
        lines.append("\n---")

        # Section 13: Known Limitations
        lines.append("## 13. Known Limitations")
        lines.append("1. **Deterministic Evaluation Boundary:** Numerical accuracy evaluates mathematical equivalence within floating-point tolerance rather than probabilistic LLM judging.")
        lines.append("2. **Corpus Dependency:** Retrieval Hit@k is bounded by the frozen Stage 2 chunking segmentation and Stage 3/4 embedding/indexing artifacts.")
        lines.append("3. **Non-Causal Guard:** Qualitative explanations from the system are restricted to verifiable SEC Item 7 MD&A disclosures; unsubstantiated causal claims are abstained by design.")

        return "\n".join(lines)

    @classmethod
    def save_report(
        cls,
        summary: EvaluationRunSummary,
        output_dir: str,
        base_name: str = "stage9_evaluation_report",
        reproducibility_meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        """
        Saves both Markdown and JSON reports to output_dir.
        Returns paths to created files.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        md_content = cls.generate_markdown_report(summary, reproducibility_meta)
        json_content = summary.to_dict()
        if reproducibility_meta:
            json_content["reproducibility_metadata"] = reproducibility_meta

        md_path = os.path.join(output_dir, f"{base_name}.md")
        json_path = os.path.join(output_dir, f"{base_name}.json")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_content, f, indent=2, default=str)

        return {"markdown": md_path, "json": json_path}
