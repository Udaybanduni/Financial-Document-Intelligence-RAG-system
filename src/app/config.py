"""
Stage 10 Application Configuration
===================================
Centralized configuration, file paths, and environment settings for the
Financial Document Intelligence UI & Application Layer.
"""

import os
from pathlib import Path

# Base Repository Paths
REPO_ROOT = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
DATA_DIR = REPO_ROOT / "data"
CHUNKS_DIR = DATA_DIR / "chunks"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
USER_UPLOADS_DIR = DATA_DIR / "user_uploads"
EVALUATION_DIR = DATA_DIR / "evaluation"

# Metadata Files
CHUNK_STATISTICS_PATH = CHUNKS_DIR / "chunk_statistics.json"
DATASET_SUMMARY_PATH = REPO_ROOT / "dataset_summary.csv"
DATASET_INVENTORY_PATH = REPO_ROOT / "dataset_inventory.csv"
DATASET_MANIFEST_PATH = REPO_ROOT / "dataset_manifest.json"
ALL_CHUNKS_PATH = CHUNKS_DIR / "all_chunks.jsonl"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
STAGE9_REPORT_PATH = EVALUATION_DIR / "stage9_evaluation_report.json"
BENCHMARK_PATH = EVALUATION_DIR / "benchmark_v1.jsonl"
MAX_UPLOAD_SIZE_MB = 50

# UI Navigation Structure
PAGES = {
    "DASHBOARD": "Dashboard",
    "ASK_DOCUMENTS": "Ask Documents",
    "UPLOAD_DOCUMENT": "Upload Document",
    "FINANCIAL_ANALYSIS": "Financial Analysis",
    "COMPANY_COMPARISON": "Company Comparison",
    "RISK_TRENDS": "Risk & Trends",
    "EVIDENCE_SOURCES": "Evidence & Sources"
}

PAGE_ICONS = {
    "Dashboard": "📊",
    "Ask Documents": "🔍",
    "Upload Document": "📤",
    "Financial Analysis": "📈",
    "Company Comparison": "⚖️",
    "Risk & Trends": "⚠️",
    "Evidence & Sources": "📑"
}

# Supported Companies in Frozen SEC 10-K Corpus
SUPPORTED_COMPANIES = [
    "Alphabet",
    "Amazon",
    "Apple",
    "Berkshire",
    "CocaCola",
    "Meta",
    "Microsoft",
    "Nvidia",
    "Tesla",
    "Walmart",
    "jpMorgan"
]

# Supported Years
SUPPORTED_YEARS = [2023, 2024, 2025, 2026]

# Supported Financial Metrics
SUPPORTED_METRICS = [
    "Revenue",
    "Gross Profit",
    "Operating Income",
    "Net Income",
    "Diluted EPS",
    "Operating Cash Flow",
    "Research & Development",
    "Gross Margin",
    "Operating Margin",
    "Net Margin",
    "Segment Revenue"
]

# Supported Analysis Types
ANALYSIS_TYPES = [
    "YoY Growth",
    "Absolute Change",
    "Multi-Year Trend",
    "Margin Analysis",
    "Compound Annual Growth Rate (CAGR)"
]
