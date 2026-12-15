# Financial Document Intelligence & Analysis System: Dataset Documentation

## 1. Dataset Overview

This dataset serves as the comprehensive evaluation and retrieval corpus for the **Financial Document Intelligence & Analysis System using NLP and RAG**. It consists of multi-year, regulatory SEC Form 10-K annual filings from **11 major U.S. publicly traded corporations** across diverse sectors of the economy:

- **Technology & Cloud Platforms**: Alphabet Inc. (GOOGL), Amazon.com, Inc. (AMZN), Meta Platforms, Inc. (META), Microsoft Corporation (MSFT)
- **Consumer Electronics & Hardware**: Apple Inc. (AAPL)
- **Semiconductors & Accelerated Computing**: NVIDIA Corporation (NVDA)
- **Automotive & Renewable Energy**: Tesla, Inc. (TSLA)
- **Diversified Holding & Conglomerate**: Berkshire Hathaway Inc. (BRK.A/B)
- **Banking & Financial Services**: JPMorgan Chase & Co. (JPM)
- **Consumer Staples & Retail**: Walmart Inc. (WMT)
- **Beverages & Global Consumer Brands**: The Coca-Cola Company (KO)

### High-Level Corpus Aggregates
- **Total Companies**: 11
- **Total Active Documents**: 36 SEC Form 10-K filings
- **Total Raw Pages**: 5,693 pages
- **Total Processed Pages**: 5,676 pages (17 non-informative blank/separator pages filtered)
- **Total Word Count**: 2,930,322 words
- **Total Character Count**: 19,317,715 characters
- **Corpus Average Words per Page**: 516.27 words
- **Corpus Median Words per Page**: 537.50 words
- **Unique Detected Sections**: 172 distinct SEC Items and financial statement Notes
- **Financial Numerical Integrity**: **100% Passed** (216,382 raw financial tokens validated; 0 content tokens lost, 0 modified)

---

## 2. Companies Included

| Company Name | Ticker | CIK | Primary Exchange | Sector / Industry | Filings Count | Raw Pages | Fiscal Year End |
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
| **Total Corpus** | — | — | — | — | **36** | **5,693** | — |

---

## 3. Directory Layout & Organization

The repository enforces strict separation between raw input PDF filings and cleaned, structured JSON representations:

```text
financial-document-intelligence/
├── data/
│   ├── raw/                    # SOURCE OF TRUTH (Original SEC filings)
│   │   ├── Alphabet/           # 3 PDFs (326 raw pages)
│   │   ├── Amazon/             # 4 PDFs (358 raw pages)
│   │   ├── Apple/              # 3 PDFs (283 raw pages)
│   │   ├── Berkshire/          # 3 PDFs (439 raw pages)
│   │   ├── CocaCola/           # 2 PDFs (421 raw pages)
│   │   ├── Meta/               # 3 PDFs (445 raw pages)
│   │   ├── Microsoft/          # 4 PDFs (570 raw pages)
│   │   ├── Nvidia/             # 4 PDFs (492 raw pages)
│   │   ├── Tesla/              # 4 PDFs (608 raw pages)
│   │   ├── Walmart/            # 3 PDFs (480 raw pages)
│   │   └── jpMorgan/           # 3 PDFs (1,271 raw pages)
│   └── processed/              # Cleaned page-level JSON files
│       ├── Alphabet/           # 3 JSON arrays (326 pages)
│       ├── Amazon/             # 4 JSON arrays (356 pages)
│       ├── Apple/              # 3 JSON arrays (283 pages)
│       ├── Berkshire/          # 3 JSON arrays (432 pages)
│       ├── CocaCola/           # 2 JSON arrays (421 pages)
│       ├── Meta/               # 3 JSON arrays (445 pages)
│       ├── Microsoft/          # 4 JSON arrays (565 pages)
│       ├── Nvidia/             # 4 JSON arrays (492 pages)
│       ├── Tesla/              # 4 JSON arrays (605 pages)
│       ├── Walmart/            # 3 JSON arrays (480 pages)
│       └── jpMorgan/           # 3 JSON arrays (1,271 pages)
├── dataset_inventory.csv       # Root machine-readable inventory with SHA-256 hashes
├── dataset_summary.csv         # Root dataset summary table
└── experiments/
    ├── dataset/
    │   ├── DATASET_REPORT.md   # Detailed data quality & accounting report
    │   ├── dataset_inventory.csv
    │   └── dataset_summary.csv
    └── eda/                    # Regenerated analytical charts and CSV distributions
```

---

## 4. Document Year vs. Fiscal Year

Filings follow distinct corporate accounting cycles. Downstream retrieval and evaluation stages distinguish between:
- **`document_year`**: The calendar year in the filing title or SEC submission date.
- **`fiscal_year`**: The corporate fiscal accounting period covered by the financial tables.

### Calendar Endings Across Corpus:
- **December 31**: Alphabet, Amazon, Berkshire Hathaway, Coca-Cola, Meta, Tesla, JPMorgan Chase
- **January 31**: Walmart Inc. (e.g. `Walmart_2024_10K.pdf` covers FY 2024 ended Jan 31, 2024)
- **Late January**: NVIDIA Corporation (fiscal years end late January)
- **June 30**: Microsoft Corporation (e.g. `Microsoft_2024_10k.pdf` covers FY 2024 ended Jun 30, 2024)
- **Late September**: Apple Inc. (last Saturday of September)

---

## 5. Raw vs. Processed Data

### Raw Data (`data/raw/`)
Contains authentic SEC EDGAR Form 10-K submissions in PDF format. Preserves original page geometries, multi-column financial layouts, footnotes, and regulatory exhibits.

### Processed Data (`data/processed/`)
Contains structured JSON arrays where each object represents a single page with section classification and normalized text:

```json
[
  {
    "company": "Alphabet",
    "document_year": 2024,
    "document_type": "10-K",
    "source": "alphabet_2024.pdf",
    "page": 1,
    "section": "Front Matter",
    "text": "UNITED STATES\nSECURITIES AND EXCHANGE COMMISSION..."
  },
  {
    "company": "Alphabet",
    "document_year": 2024,
    "document_type": "10-K",
    "source": "alphabet_2024.pdf",
    "page": 4,
    "section": "Business",
    "text": "Item 1. Business\nOverview\nAlphabet is a collection of businesses..."
  }
]
```

---

## 6. Safe Preprocessing Invariants

The preprocessing module (`src/preprocessing/preprocessor.py`) guarantees:
1. **Strict Financial Numerical Invariance**:
   - Currency symbols (`$`), dates, commas, decimals, percentages (`%`), and accounting parentheses `(1,511)` are strictly protected.
   - Verified via raw-vs-processed token validation: across 216,382 raw financial tokens, exactly 0 content tokens were lost and 0 content tokens were modified.
2. **Conservative Repeated Furniture Removal**:
   - Headers and footers repeating across $\ge 15\%$ of pages at page top/bottom margins (3 scan lines) are removed.
   - Standalone financial values and tabular numeric rows are strictly prevented from classification as furniture.
3. **Safe Hyphenation Repair**:
   - End-of-line hyphens (`competi-\ntion`) are rejoined if the joined word exists in English vocabulary.
   - Compound words (`third-\nparty`, `cost-\neffective`) preserve their hyphens.
4. **Brand Name & Case-Boundary Safety**:
   - Terms like `iPhone`, `iPad`, `eCommerce`, `macOS`, and company names are protected from arbitrary word splitting.
5. **Blank Page Filtering**:
   - Trailing blank covers and empty signature divider pages are filtered out while maintaining consistent page index mapping.

---

## 7. Dynamic Dataset Synchronization

Whenever files in `data/raw/` are added, replaced, or removed:

```powershell
# Run dynamic dataset synchronization
.\.venv\Scripts\python.exe src/preprocessing/sync_dataset.py
```

### Synchronization Capabilities:
- **Source of Truth**: Scans `data/raw/` dynamically without hardcoded company lists.
- **SHA-256 Hashing**: Tracks 64-character cryptographic hashes for every raw file.
- **State Transition Detection**:
  - `UNCHANGED`: File hash matches previous inventory and processed JSON exists (preserves cached output without reprocessing).
  - `NEW`: Newly added PDF is processed through the extraction, preprocessing, and section detection pipeline.
  - `UPDATED`: If an existing PDF is replaced (hash differs), it is automatically reprocessed.
  - `REMOVED`: If a PDF is deleted from `data/raw/`, it is excluded from active inventory and active EDA analysis.
- **Inventory & Summary Sync**: Automatically regenerates `dataset_inventory.csv` and `dataset_summary.csv`.
- **Validation Audit**: Conducts exhaustive token validation across the active corpus.

---

## 8. How to Reproduce All MSE-1 Steps

### Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
*(All 30 unit tests pass across preprocessing, section detection, multi-company integrity, and synchronization).*

### Regenerate EDA Analysis & Charts
```powershell
.\.venv\Scripts\python.exe src/eda/financial_eda.py
```
*(Generates 4 CSV reports and 9 publication-quality charts in `experiments/eda/`).*
