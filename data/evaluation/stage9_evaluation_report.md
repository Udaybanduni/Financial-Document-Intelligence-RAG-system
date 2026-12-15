# STAGE 9: EVALUATION & OBSERVABILITY REPORT
**Run ID:** `eval_run_1791014397`  
**Timestamp:** `2026-10-03 07:59:57 UTC`  
**Benchmark Behavioral Pass Rate:** **130 / 130 = 100.0%**  

> **Important Clarification on Benchmark Behavioral Pass Rate:**  
> This represents correct matching of expected benchmark behavior, including successful answers and correctly handled abstentions/rejections. It is not equivalent to overall factual answer accuracy.

---
## Centralized Numerical Evaluation Tolerances
Stage 9 replaces generic percentage tolerances with centralized, metric-aware deterministic tolerances (`CentralizedEvaluationTolerances`):

| Tolerance Name | Value | Applicable Metric Type | Rationale |
| :--- | :---: | :--- | :--- |
| `raw_financial_value_abs_tol` | `1e-4` | Raw normalized financial values (e.g. Net sales $383,285M) | Normalized values are deterministic extractions; no 5% deviation is permissible. Allows only minor floating-point representation noise. |
| `percentage_abs_tol` | `0.05` (5 bps / 0.05 pp) | Margins (Gross, Operating, Net) and percentages (e.g. 30.29%) | Accommodates legitimate float rounding (e.g. 30.291% vs 30.29%) while strictly rejecting materially different figures. |
| `derived_calculation_abs_tol` | `0.05` | Derived calculations (YoY growth %, absolute changes, CAGR %) | Fixed numerical floating-point epsilon; never computed as a percentage of the financial base. |
| `unit_conversion_abs_tol` | `1e-3` | Post-normalization currency scale conversions ($B to $M) | Deterministic factor multiplication (x1000) must preserve exactitude. |

---
## 1. Benchmark Summary
### A. Benchmark Behavioral Pass Rate
- **Total Discovered / Evaluated Cases:** 130
- **Behavioral Matches (Passed):** 130
- **Behavioral Mismatches (Failed):** 0
- **Benchmark Behavioral Pass Rate:** **130 / 130 = 100.0%**

| Category | Total Cases | Passed (Behavioral Match) | Failed | Behavioral Pass Rate |
| :--- | :---: | :---: | :---: | :---: |
| **retrieval** | 30 | 30 | 0 | 100.0% |
| **rag_qa** | 30 | 30 | 0 | 100.0% |
| **grounding** | 20 | 20 | 0 | 100.0% |
| **analytics** | 20 | 20 | 0 | 100.0% |
| **intelligence** | 15 | 15 | 0 | 100.0% |
| **risk** | 15 | 15 | 0 | 100.0% |

### B. Actual System Performance Metrics
| Performance Metric | Subsystem / Component | Measured Performance | Standard / Denominator |
| :--- | :--- | :---: | :--- |
| **Retrieval Positive-Case Accuracy (Hit@1)** | Stage 4 Hybrid Retrieval | **100.0%** | 25 / 25 positive cases |
| **Retrieval Positive-Case Accuracy (Hit@3)** | Stage 4 Hybrid Retrieval | **100.0%** | 25 / 25 positive cases |
| **Retrieval Positive-Case Accuracy (Hit@5)** | Stage 4 Hybrid Retrieval | **100.0%** | 25 / 25 positive cases |
| **Retrieval Positive-Case MRR** | Stage 4 Hybrid Retrieval | **100.0%** | Mean Reciprocal Rank over positive cases |
| **Negative / Out-of-Scope Rejection Accuracy** | Stage 4/5 Safe Abstention | **100.0%** | 5 / 5 negative cases |
| **RAG Answer / Status Accuracy** | Stage 5 FinancialQAEngine | **100.0%** | 30 / 30 QA cases |
| **Company Attribution Accuracy** | Stage 5 Provenance & Filters | **100.0%** | 30 / 30 queries |
| **Year Attribution Accuracy** | Stage 5 Multi-Year Routing | **100.0%** | 30 / 30 queries |
| **Abstention Accuracy** | Stage 5 Guard & Missing Evidence | **100.0%** | 8 / 8 abstention cases |
| **Citation Provenance Accuracy** | Stage 5/9 Grounding Validator | **100.0%** | 20 / 20 grounded answers |
| **Numerical Grounding Accuracy** | Stage 5/9 Grounding Validator | **100.0%** | 20 / 20 numerical answers |
| **Analytics Calculation Correctness** | Stage 6 Deterministic Calculator | **100.0%** | 14 / 14 valid calculations |
| **Intelligence Classification Accuracy** | Stage 7 Multi-Year Intelligence | **100.0%** | 8 / 8 trend queries |
| **Risk Signal Detection Accuracy** | Stage 8 Risk & Persistence Engine | **100.0%** | 12 / 12 risk queries |

---
## 2. Retrieval Results
### A. Positive Retrieval
**Positive Retrieval Cases:** 25 cases

- **Hit@1:** 25 / 25 = 100.0%
- **Hit@3:** 25 / 25 = 100.0%
- **Hit@5:** 25 / 25 = 100.0%
- **MRR:** 1.0000 (Scaled: 100.0%)

### B. Negative / Out-of-Scope Cases
**Negative Cases:** 5 cases

- **Correct Rejection / Abstention:** 5 / 5 = 100.0%

### C. Attribute Rates & Category Metrics
- **Category Overview:** 30 / 30 passed (100.0%)

| Metric | Result (Count) | Percentage | Notes |
| :--- | :---: | :---: | :--- |
| Hit@1 | 25 / 25 | 100.0% | - |
| Hit@3 | 25 / 25 | 100.0% | - |
| Hit@5 | 25 / 25 | 100.0% | - |
| MRR | 2500 / 2500 | 100.0% | Mean Reciprocal Rank across 25 queries: 1.0000 |
| Negative_Rejection_Accuracy | 5 / 5 | 100.0% | - |
| Wrong_Company_Rate | 0 / 30 | 0.0% | - |
| Wrong_Year_Rate | 0 / 30 | 0.0% | - |

---
## 3. RAG / QA Results
- **Category Overview:** 30 / 30 passed (100.0%)

| Metric | Result (Count) | Percentage | Notes |
| :--- | :---: | :---: | :--- |
| Status_Accuracy | 30 / 30 | 100.0% | - |
| Company_Accuracy | 30 / 30 | 100.0% | - |
| Year_Accuracy | 30 / 30 | 100.0% | - |
| Abstention_Accuracy | 8 / 8 | 100.0% | - |

---
## 4. Grounding Results
- **Category Overview:** 20 / 20 passed (100.0%)

| Metric | Result (Count) | Percentage | Notes |
| :--- | :---: | :---: | :--- |
| Citation_Existence_Rate | 15 / 20 | 75.0% | - |
| Citation_Provenance_Accuracy | 20 / 20 | 100.0% | - |
| Numerical_Grounding_Accuracy | 20 / 20 | 100.0% | - |
| Fabricated_Citation_Rate | 0 / 20 | 0.0% | - |

---
## 5. Analytics Results
- **Category Overview:** 20 / 20 passed (100.0%)

| Metric | Result (Count) | Percentage | Notes |
| :--- | :---: | :---: | :--- |
| Calculation_Correctness | 14 / 14 | 100.0% | - |
| Refusal_Correctness | 6 / 6 | 100.0% | - |
| Unit_Correctness | 20 / 20 | 100.0% | - |

---
## 6. Stage 7 Intelligence Results
- **Category Overview:** 15 / 15 passed (100.0%)

| Metric | Result (Count) | Percentage | Notes |
| :--- | :---: | :---: | :--- |
| Trend_Classification_Accuracy | 8 / 8 | 100.0% | - |
| Pattern_Detection_Accuracy | 7 / 7 | 100.0% | - |
| Benchmark_Alignment | 15 / 15 | 100.0% | - |

---
## 7. Stage 8 Risk Results
- **Category Overview:** 15 / 15 passed (100.0%)

| Metric | Result (Count) | Percentage | Notes |
| :--- | :---: | :---: | :--- |
| Signal_Detection_Accuracy | 12 / 12 | 100.0% | - |
| Composite_Pattern_Accuracy | 2 / 2 | 100.0% | - |
| Edge_Case_Correctness | 3 / 3 | 100.0% | - |

---
## 8. Latency Results
| Component Stage | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **End-to-End Query Latency** | 0.0 ms | 0.0 ms | 0.0 ms | 0.0 ms | 0.0 ms |

---
## 9. Error Distribution
- **Zero Failures Recorded:** 100% test cases passed across all evaluated components.

---
## 10. Failed Cases Diagnostics
*(No failed cases)*

---
## 11. Observability Summary
- **Instrumentation:** Non-invasive step-level timing (`QueryTracer`) and centralized aggregations (`MetricsLogger`).
- **Audit Logging:** Append-only JSONL event persistence (`AuditLogger`) logging full execution queries, evidence citations, and response provenance.
- **Data Protection:** Zero credential or sensitive token leakage into evaluation logs.

---
## 12. Reproducibility Metadata
- **Benchmark Version:** `1.0.0`
- **Corpus Chunks:** `13390`
- **Corpus Vectors:** `13390`
- **Raw SEC 10-K PDFs:** `36` across `11` companies
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Reranker Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Retrieval Configuration:** `Hybrid RRF (Dense + BM25) + Reranking`

---
## 13. Known Limitations
1. **Deterministic Evaluation Boundary:** Numerical accuracy evaluates mathematical equivalence within floating-point tolerance rather than probabilistic LLM judging.
2. **Corpus Dependency:** Retrieval Hit@k is bounded by the frozen Stage 2 chunking segmentation and Stage 3/4 embedding/indexing artifacts.
3. **Non-Causal Guard:** Qualitative explanations from the system are restricted to verifiable SEC Item 7 MD&A disclosures; unsubstantiated causal claims are abstained by design.