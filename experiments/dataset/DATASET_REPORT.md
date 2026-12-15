# Financial Document Intelligence & Analysis System: Dataset Quality & Inventory Report

## A. Dataset Overview

This dataset serves as the expanded, authoritative corpus for the **Financial Document Intelligence & Analysis System using NLP and RAG**. It comprises official SEC Form 10-K filings across **11 leading U.S. corporations** spanning major sectors of the economy:
- **Alphabet Inc.** (GOOGL) — Interactive Media & Technology
- **Amazon.com, Inc.** (AMZN) — E-Commerce & Cloud Computing
- **Apple Inc.** (AAPL) — Consumer Electronics & Services
- **Berkshire Hathaway Inc.** (BRK.B) — Conglomerate Holding & Insurance
- **The Coca-Cola Company** (KO) — Global Beverages & Consumer Goods
- **Meta Platforms, Inc.** (META) — Social Media & AI Technology
- **Microsoft Corporation** (MSFT) — Enterprise Cloud & Software
- **NVIDIA Corporation** (NVDA) — Semiconductors & AI Computing Hardware
- **Tesla, Inc.** (TSLA) — Automotive & Renewable Energy
- **Walmart Inc.** (WMT) — Mass Merchandising & Retail
- **JPMorgan Chase & Co.** (JPM) — Diversified Commercial Banking

The ingestion and preprocessing stages isolate raw PDF inputs from processed JSON representations, preserving page-level granularity, section metadata, and 100% numerical financial integrity.

### Corpus Summary
- **Total Companies**: 11
- **Total Active Documents**: 36 SEC Form 10-K filings
- **Total Raw Pages**: 5,693
- **Total Processed Pages**: 5,676 (17 non-informative blank/separator pages safely filtered)
- **Total Word Count**: 2,930,322 words
- **Total Character Count**: 19,317,715 characters
- **Corpus Average Words per Page**: 516.27
- **Corpus Median Words per Page**: 537.50
- **Unique Detected Sections**: 172 distinct SEC Items and financial statement Notes
- **Financial Numerical Integrity**: **100% Passed** (Verified via exhaustive raw-vs-processed token accounting)

---

## B. Companies Included

| Company Name | Ticker | CIK | Primary Exchange | Industry Sector | Filings | Raw Pages | Fiscal Year End |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Alphabet Inc.** | GOOGL | 0001652044 | NASDAQ | Interactive Media & Technology | 3 | 326 | December 31 |
| **Amazon.com, Inc.** | AMZN | 0001018724 | NASDAQ | E-Commerce & Cloud Infrastructure | 4 | 358 | December 31 |
| **Apple Inc.** | AAPL | 0000320193 | NASDAQ | Consumer Electronics & Services | 3 | 283 | Last Saturday of September |
| **Berkshire Hathaway Inc.** | BRK.B | 0001067983 | NYSE | Multi-Sector Holding & Insurance | 3 | 439 | December 31 |
| **The Coca-Cola Company** | KO | 0000021344 | NYSE | Consumer Staples / Beverages | 2 | 421 | December 31 |
| **Meta Platforms, Inc.** | META | 0001326801 | NASDAQ | Social Media & AI Technology | 3 | 445 | December 31 |
| **Microsoft Corporation** | MSFT | 0000789019 | NASDAQ | Enterprise Software & Cloud | 4 | 570 | June 30 |
| **NVIDIA Corporation** | NVDA | 0001045810 | NASDAQ | Semiconductors & AI Hardware | 4 | 492 | Late January (Sunday) |
| **Tesla, Inc.** | TSLA | 0001318605 | NASDAQ | Automotive & Clean Energy | 4 | 608 | December 31 |
| **Walmart Inc.** | WMT | 0000104169 | NYSE | Mass Merchandising & Retail | 3 | 480 | January 31 |
| **JPMorgan Chase & Co.** | JPM | 0000019617 | NYSE | Diversified Commercial Banking | 3 | 1,271 | December 31 |
| **Total** | — | — | — | — | **36** | **5,693** | — |

---

## C. Documents Included & Verification Status

| Company | Source Raw File | Document Year | Financial Year | Raw Pages | Processed Pages | File Size (Bytes) | SHA-256 Digest (Prefix) | Synchronization Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Alphabet | `alphabet_2024.pdf` | 2024 | 2023 | 112 | 112 | 1,253,068 | `fb42684cfb50...` | PROCESSED |
| Alphabet | `alphabet_2025.pdf` | 2025 | 2024 | 109 | 109 | 1,219,964 | `58797288ecae...` | PROCESSED |
| Alphabet | `alphabet_2026.pdf` | 2026 | 2025 | 105 | 105 | 1,179,528 | `30199ceb4923...` | PROCESSED |
| Amazon | `Amazon_2023_10K.pdf` | 2023 | 2023 | 92 | 91 | 797,259 | `55751a382953...` | UNCHANGED |
| Amazon | `Amazon_2024_10k.pdf` | 2024 | 2024 | 91 | 90 | 755,860 | `eeefe076082a...` | UNCHANGED |
| Amazon | `Amazon_2025_10k.pdf` | 2025 | 2024 | 89 | 89 | 703,416 | `b86467079f0a...` | UNCHANGED |
| Amazon | `Amazon_2026_10k.pdf` | 2026 | 2025 | 86 | 86 | 676,456 | `e98e284bdb56...` | UNCHANGED |
| Apple | `Apple_2023_10K.pdf` | 2023 | 2023 | 80 | 80 | 807,316 | `068176ab6656...` | UNCHANGED |
| Apple | `Apple_2024_10k.pdf` | 2024 | 2024 | 122 | 122 | 1,198,177 | `3ebdc7890214...` | UNCHANGED |
| Apple | `Apple_2025_10k.pdf` | 2025 | 2025 | 81 | 81 | 836,821 | `364e1605960a...` | UNCHANGED |
| Berkshire | `berkshire_2024.pdf` | 2024 | 2023 | 145 | 140 | 1,420,495 | `4748c06c0841...` | PROCESSED |
| Berkshire | `berkshire_2025.pdf` | 2025 | 2024 | 145 | 144 | 1,649,697 | `999106f4d76f...` | PROCESSED |
| Berkshire | `berkshire_2026.pdf` | 2026 | 2025 | 149 | 148 | 1,480,576 | `c56842d2f260...` | PROCESSED |
| CocaCola | `CocaCola_2023_10K.pdf` | 2023 | 2023 | 211 | 211 | 6,076,453 | `1d28acc01fdd...` | UNCHANGED |
| CocaCola | `CocaCola_2024_10K.pdf` | 2024 | 2024 | 210 | 210 | 5,920,418 | `1ea22674e2a8...` | UNCHANGED |
| Meta | `meta_2024.pdf` | 2024 | 2023 | 148 | 148 | 2,368,428 | `1b89fa5a44ee...` | PROCESSED |
| Meta | `meta_2025.pdf` | 2025 | 2024 | 151 | 151 | 2,332,194 | `9479b47e2fe0...` | PROCESSED |
| Meta | `meta_2026.pdf` | 2026 | 2025 | 146 | 146 | 2,245,847 | `9b35bc4511d7...` | PROCESSED |
| Microsoft | `Microsoft_2023_10k.pdf` | 2023 | 2023 | 116 | 115 | 713,064 | `3ecf35952f41...` | UNCHANGED |
| Microsoft | `Microsoft_2024_10k.pdf` | 2024 | 2024 | 170 | 168 | 1,214,142 | `fe6ae9b5e589...` | UNCHANGED |
| Microsoft | `Microsoft_2025_10k.pdf` | 2025 | 2025 | 159 | 158 | 1,041,683 | `398fae5461c2...` | UNCHANGED |
| Microsoft | `Microsoft_2026_10k.pdf` | 2026 | 2026 | 125 | 124 | 963,407 | `4aeb272a2e85...` | UNCHANGED |
| Nvidia | `nvidia_2023.pdf` | 2023 | 2023 | 170 | 170 | 1,471,223 | `2d40e060ea86...` | PROCESSED |
| Nvidia | `nvidia_2024.pdf` | 2024 | 2024 | 97 | 97 | 1,038,305 | `27092c222ff2...` | PROCESSED |
| Nvidia | `nvidia_2025.pdf` | 2025 | 2025 | 131 | 131 | 1,349,395 | `33060c418705...` | PROCESSED |
| Nvidia | `nvidia_2026.pdf` | 2026 | 2026 | 94 | 94 | 1,012,429 | `30a65191bf88...` | PROCESSED |
| Tesla | `Tesla_2023_10K.pdf` | 2023 | 2023 | 163 | 163 | 4,233,655 | `0a8047913ca8...` | UNCHANGED |
| Tesla | `Tesla_2024_10K.pdf` | 2024 | 2024 | 156 | 156 | 4,152,954 | `85eeb9aeef29...` | UNCHANGED |
| Tesla | `tesla_2025.pdf` | 2025 | 2024 | 147 | 146 | 1,581,312 | `3c8121f66da5...` | PROCESSED |
| Tesla | `tesla_2026.pdf` | 2026 | 2025 | 142 | 140 | 1,156,523 | `3a554a9fc1ee...` | PROCESSED |
| Walmart | `Walmart_2024_10K.pdf` | 2024 | 2024 | 134 | 134 | 3,761,250 | `bdf5e08c48a7...` | UNCHANGED |
| Walmart | `Walmart_2025_10K.pdf` | 2025 | 2025 | 132 | 132 | 3,789,097 | `7d7c67c51478...` | UNCHANGED |
| Walmart | `walmart_2023.pdf` | 2023 | 2023 | 214 | 214 | 1,620,603 | `1ec7524ce8c7...` | PROCESSED |
| jpMorgan | `jpMorgan_2024.pdf` | 2024 | 2023 | 423 | 423 | 4,654,011 | `dfdf07693d3b...` | PROCESSED |
| jpMorgan | `jpMorgan_2025.pdf` | 2025 | 2024 | 437 | 437 | 5,535,567 | `d781bcf7047f...` | PROCESSED |
| jpMorgan | `jpMorgan_2026.pdf` | 2026 | 2025 | 411 | 411 | 4,123,769 | `1cb78ca0bfd9...` | PROCESSED |
| **Total** | **36 Filings** | — | — | **5,693** | **5,676** | — | — | **17 UNCHANGED, 19 PROCESSED** |

---

## D. Exhaustive Financial-Token Integrity Audit

Financial-number token integrity was validated using an exhaustive raw-vs-processed audit across all 36 documents. Raw extracted tokens were compared directly against cleaned processed tokens while accounting for verified repeated furniture lines (running headers and footers).

### Integrity Accounting Matrix

| Company | Source File | Raw Financial Tokens | Cleaned Financial Tokens | Furniture Tokens Removed | Content Tokens Lost | Content Tokens Modified | Validation Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Alphabet | `alphabet_2024.pdf` | 3,752 | 3,752 | 0 | **0** | **0** | **PASSED** |
| Alphabet | `alphabet_2025.pdf` | 3,817 | 3,817 | 0 | **0** | **0** | **PASSED** |
| Alphabet | `alphabet_2026.pdf` | 4,033 | 4,033 | 0 | **0** | **0** | **PASSED** |
| Amazon | `Amazon_2023_10K.pdf` | 3,316 | 3,316 | 0 | **0** | **0** | **PASSED** |
| Amazon | `Amazon_2024_10k.pdf` | 3,235 | 3,235 | 0 | **0** | **0** | **PASSED** |
| Amazon | `Amazon_2025_10k.pdf` | 3,244 | 3,244 | 0 | **0** | **0** | **PASSED** |
| Amazon | `Amazon_2026_10k.pdf` | 3,328 | 3,328 | 0 | **0** | **0** | **PASSED** |
| Apple | `Apple_2023_10K.pdf` | 3,556 | 3,382 | 174 | **0** | **0** | **PASSED** |
| Apple | `Apple_2024_10k.pdf` | 3,869 | 3,698 | 171 | **0** | **0** | **PASSED** |
| Apple | `Apple_2025_10k.pdf` | 3,442 | 3,268 | 174 | **0** | **0** | **PASSED** |
| Berkshire | `berkshire_2024.pdf` | 7,862 | 7,737 | 125 | **0** | **0** | **PASSED** |
| Berkshire | `berkshire_2025.pdf` | 7,720 | 7,597 | 123 | **0** | **0** | **PASSED** |
| Berkshire | `berkshire_2026.pdf` | 7,549 | 7,427 | 122 | **0** | **0** | **PASSED** |
| CocaCola | `CocaCola_2023_10K.pdf` | 8,987 | 8,682 | 305 | **0** | **0** | **PASSED** |
| CocaCola | `CocaCola_2024_10K.pdf` | 8,908 | 8,593 | 315 | **0** | **0** | **PASSED** |
| Meta | `meta_2024.pdf` | 3,869 | 3,869 | 0 | **0** | **0** | **PASSED** |
| Meta | `meta_2025.pdf` | 3,899 | 3,899 | 0 | **0** | **0** | **PASSED** |
| Meta | `meta_2026.pdf` | 4,046 | 4,046 | 0 | **0** | **0** | **PASSED** |
| Microsoft | `Microsoft_2023_10k.pdf` | 3,911 | 3,824 | 87 | **0** | **0** | **PASSED** |
| Microsoft | `Microsoft_2024_10k.pdf` | 4,620 | 4,535 | 85 | **0** | **0** | **PASSED** |
| Microsoft | `Microsoft_2025_10k.pdf` | 4,379 | 4,302 | 77 | **0** | **0** | **PASSED** |
| Microsoft | `Microsoft_2026_10k.pdf` | 4,086 | 4,011 | 75 | **0** | **0** | **PASSED** |
| Nvidia | `nvidia_2023.pdf` | 4,031 | 4,031 | 0 | **0** | **0** | **PASSED** |
| Nvidia | `nvidia_2024.pdf` | 3,337 | 3,337 | 0 | **0** | **0** | **PASSED** |
| Nvidia | `nvidia_2025.pdf` | 3,814 | 3,814 | 0 | **0** | **0** | **PASSED** |
| Nvidia | `nvidia_2026.pdf` | 3,286 | 3,286 | 0 | **0** | **0** | **PASSED** |
| Tesla | `Tesla_2023_10K.pdf` | 6,210 | 5,995 | 215 | **0** | **0** | **PASSED** |
| Tesla | `Tesla_2024_10K.pdf` | 5,990 | 5,775 | 215 | **0** | **0** | **PASSED** |
| Tesla | `tesla_2025.pdf` | 5,030 | 5,030 | 0 | **0** | **0** | **PASSED** |
| Tesla | `tesla_2026.pdf` | 4,064 | 4,064 | 0 | **0** | **0** | **PASSED** |
| Walmart | `Walmart_2024_10K.pdf` | 4,967 | 4,762 | 205 | **0** | **0** | **PASSED** |
| Walmart | `Walmart_2025_10K.pdf` | 4,916 | 4,736 | 180 | **0** | **0** | **PASSED** |
| Walmart | `walmart_2023.pdf` | 7,310 | 7,310 | 0 | **0** | **0** | **PASSED** |
| jpMorgan | `jpMorgan_2024.pdf` | 19,700 | 19,144 | 556 | **0** | **0** | **PASSED** |
| jpMorgan | `jpMorgan_2025.pdf` | 19,066 | 18,494 | 572 | **0** | **0** | **PASSED** |
| jpMorgan | `jpMorgan_2026.pdf` | 19,233 | 18,661 | 572 | **0** | **0** | **PASSED** |
| **Corpus Total** | **36 Documents** | **216,382** | **212,034** | **4,348** | **0** | **0** | **100% PASSED** |

**Conclusion**: Across all 216,382 raw financial numerical tokens, exactly **0 content tokens were lost** and **0 content tokens were modified**. All removed tokens correspond to static document furniture (running footers/headers with repeated form identifiers or page numbers).

---

## E. Per-Company Text Length Statistics

| Company | Documents | Raw Pages | Processed Pages | Total Words | Total Characters | Mean Words/Page | Median Words/Page | Min Words/Page | Max Words/Page |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Alphabet** | 3 | 326 | 326 | 166,681 | 1,092,426 | 511.29 | 520.50 | 16 | 939 |
| **Amazon** | 4 | 358 | 356 | 186,813 | 1,242,977 | 524.76 | 522.50 | 16 | 1,014 |
| **Apple** | 3 | 283 | 283 | 146,711 | 945,101 | 518.41 | 532.00 | 9 | 963 |
| **Berkshire** | 3 | 439 | 432 | 236,864 | 1,603,927 | 548.30 | 569.50 | 87 | 1,003 |
| **Coca-Cola** | 2 | 421 | 421 | 186,301 | 1,269,011 | 442.52 | 506.00 | 3 | 1,031 |
| **Meta** | 3 | 445 | 445 | 249,477 | 1,611,342 | 560.62 | 592.00 | 6 | 1,064 |
| **Microsoft** | 4 | 570 | 565 | 258,117 | 1,715,588 | 456.84 | 468.00 | 4 | 916 |
| **NVIDIA** | 4 | 492 | 492 | 274,821 | 1,783,339 | 558.58 | 561.50 | 12 | 1,117 |
| **Tesla** | 4 | 608 | 605 | 264,726 | 1,778,535 | 437.56 | 458.00 | 1 | 967 |
| **Walmart** | 3 | 480 | 480 | 224,413 | 1,492,207 | 467.53 | 475.00 | 3 | 1,525 |
| **JPMorgan** | 3 | 1,271 | 1,271 | 735,398 | 4,783,262 | 578.60 | 600.00 | 5 | 1,088 |
| **Corpus Total** | **36** | **5,693** | **5,676** | **2,930,322** | **19,317,715** | **516.27** | **537.50** | **1** | **1,525** |

---

## F. Top Financial Domain Terms Across Corpus

| Rank | Financial Term | Alphabet | Amazon | Apple | Berkshire | CocaCola | Meta | Microsoft | Nvidia | Tesla | Walmart | jpMorgan | Corpus Frequency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `assets` | 304 | 468 | 198 | 481 | 513 | 444 | 462 | 512 | 721 | 329 | 2,076 | 6,508 |
| 2 | `cash` | 428 | 836 | 242 | 318 | 489 | 551 | 379 | 518 | 621 | 559 | 1,079 | 6,020 |
| 3 | `revenue` | 130 | 179 | 93 | 153 | 72 | 711 | 991 | 656 | 583 | 56 | 942 | 4,566 |
| 4 | `liabilities`| 250 | 304 | 165 | 701 | 276 | 234 | 293 | 294 | 314 | 177 | 893 | 3,901 |
| 5 | `debt` | 207 | 249 | 273 | 150 | 302 | 138 | 259 | 176 | 311 | 292 | 1,131 | 3,488 |
| 6 | `expenses` | 264 | 292 | 60 | 508 | 192 | 263 | 237 | 213 | 215 | 151 | 120 | 2,515 |
| 7 | `earnings` | 91 | 111 | 59 | 966 | 80 | 74 | 123 | 69 | 53 | 182 | 295 | 2,103 |
| 8 | `net income` | 121 | 44 | 28 | 2 | 122 | 54 | 78 | 109 | 140 | 85 | 211 | 994 |
| 9 | `net sales` | 0 | 151 | 223 | 1 | 2 | 0 | 0 | 0 | 0 | 260 | 0 | 637 |
| 10 | `margin` | 19 | 14 | 43 | 46 | 22 | 39 | 96 | 51 | 66 | 48 | 140 | 584 |
| 11 | `operating income` | 27 | 106 | 27 | 0 | 100 | 0 | 79 | 44 | 0 | 128 | 0 | 511 |

---

## G. Reproducibility, Manifest & Traceability Architecture

### 1. Versioned Dataset Manifest (`v1.0.0`)
A machine-readable manifest is persisted at `dataset_manifest.json` and mirrored in `experiments/dataset/dataset_manifest.json`. It tracks:
- **`manifest_version`**: `"1.0.0"`
- **`corpus_metrics`**: Aggregate counts of companies, documents, raw/processed pages, words, characters, and blank page exclusions.
- **`documents`**: Full per-document record containing `source_file`, `company`, `document_year`, `financial_year`, full 64-character SHA-256 hash, raw/processed file paths, and synchronization status.

### 2. Full Page-Level Provenance
Every processed page object contains full attribution coordinates for downstream RAG citations:
- `source_file`: Identifies original PDF file.
- `page_number`: 1-indexed physical page in the SEC filing.
- `financial_year`: Actual corporate fiscal year covered.
- `document_year`: Calendar filing submission year.
- `section_header`: Classified SEC Item or Note name.

### 3. Automated Validation & Reusable Audit Suite
- **Interactive & CI Audit**: `python src/validation/financial_token_audit.py`
- **Dry-Run Inspection**: `python src/preprocessing/sync_dataset.py --dry-run`
- **Automated Regression**: `pytest` passes **39 / 39 tests (100%)**, including single-document, multi-sector, corpus-wide, intentional corruption detection, and complex financial format extraction.

