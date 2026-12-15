"""
Financial Numerical Token Integrity Audit
=========================================
Financial Document Intelligence & Analysis System (MSE-1)

Validates that zero financial content tokens are lost or modified during
document preprocessing and cleaning. Compares raw PDF text against cleaned
processed JSON text using exact token accounting:

    Raw Tokens = Cleaned Content Tokens + Static Running Furniture Tokens

Ensures 100% numerical fidelity for all financial figures, percentages,
currencies, parentheses-wrapped negatives, and fiscal periods.
"""

import os
import sys
import json
import re
import argparse
from collections import Counter
from typing import Dict, List, Any, Optional, Tuple

import pymupdf
import pandas as pd

# Add src folder to sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from ingestion.pdf_loader import extract_text_from_pdf
from preprocessing.preprocessor import (
    extract_financial_tokens,
    detect_repeated_lines,
    clean_page,
    validate_financial_tokens
)


def audit_document(raw_path: str, proc_path: str) -> Dict[str, Any]:
    """
    Perform exhaustive raw-vs-processed financial token validation on a single document.
    
    Args:
        raw_path: Path to original SEC Form 10-K PDF file.
        proc_path: Path to processed JSON file.
        
    Returns:
        Validation metrics dictionary including token counts, loss counts, and pass status.
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw PDF not found at: {raw_path}")
    if not os.path.exists(proc_path):
        raise FileNotFoundError(f"Processed JSON not found at: {proc_path}")

    # 1. Extract raw pages from PDF
    raw_pages = extract_text_from_pdf(raw_path)

    # 2. Load processed JSON pages
    with open(proc_path, "r", encoding="utf-8") as f:
        proc_pages = json.load(f)

    # 3. Detect repeated header/footer furniture lines on raw pages
    detection = detect_repeated_lines(raw_pages, threshold_pct=0.15, min_count=3, scan_lines=3)
    removed_furniture_lines: List[str] = []
    for p in raw_pages:
        _, lines = clean_page(p["text"], repeated_patterns=detection, scan_lines=3)
        removed_furniture_lines.extend(lines)

    # 4. Compare raw vs cleaned vs furniture financial tokens
    report = validate_financial_tokens(
        raw_pages=raw_pages,
        cleaned_pages=proc_pages,
        furniture_removed_lines=removed_furniture_lines
    )

    return {
        "raw_path": raw_path,
        "processed_path": proc_path,
        "raw_pages_count": len(raw_pages),
        "processed_pages_count": len(proc_pages),
        "raw_tokens_total": report["raw_tokens_total"],
        "cleaned_tokens_total": report["cleaned_tokens_total"],
        "furniture_tokens_total": report["furniture_tokens_total"],
        "content_tokens_lost": report["content_tokens_lost"],
        "content_tokens_modified": report["content_tokens_modified"],
        "lost_details": report.get("lost_details", {}),
        "modified_details": report.get("modified_details", {}),
        "is_valid": report["is_valid"]
    }


def run_corpus_audit(
    inventory_path: str = "dataset_inventory.csv",
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Execute exhaustive financial token audit across all active documents in the corpus.
    
    Args:
        inventory_path: Path to dataset_inventory.csv
        verbose: If True, prints formatted per-document table and summary.
        
    Returns:
        Corpus-level validation summary dictionary.
    """
    if not os.path.exists(inventory_path):
        # Fallback to experiments/dataset/dataset_inventory.csv
        alt_path = os.path.join("experiments", "dataset", "dataset_inventory.csv")
        if os.path.exists(alt_path):
            inventory_path = alt_path
        else:
            raise FileNotFoundError(f"Inventory not found at: {inventory_path}")

    df = pd.read_csv(inventory_path)

    total_raw_tokens = 0
    total_cleaned_tokens = 0
    total_furniture_tokens = 0
    total_lost_tokens = 0
    total_modified_tokens = 0
    passed_docs = 0
    failed_docs = 0
    doc_results: List[Dict[str, Any]] = []

    if verbose:
        print("=" * 105)
        print("EXHAUSTIVE FINANCIAL TOKEN INTEGRITY AUDIT (RAW VS. PROCESSED)")
        print("=" * 105)
        print(f"{'Company':<12} | {'Source File':<25} | {'Raw':>6} | {'Clean':>6} | {'Furn':>5} | {'Lost':>5} | {'Mod':>5} | {'Status':<7}")
        print("-" * 105)

    for _, row in df.iterrows():
        raw_p = row["raw_path"]
        proc_p = row["processed_path"]
        company = str(row["company"])
        source_file = str(row["source_file"])

        doc_audit = audit_document(raw_p, proc_p)
        doc_audit["company"] = company
        doc_audit["source_file"] = source_file
        doc_results.append(doc_audit)

        total_raw_tokens += doc_audit["raw_tokens_total"]
        total_cleaned_tokens += doc_audit["cleaned_tokens_total"]
        total_furniture_tokens += doc_audit["furniture_tokens_total"]
        total_lost_tokens += doc_audit["content_tokens_lost"]
        total_modified_tokens += doc_audit["content_tokens_modified"]

        if doc_audit["is_valid"]:
            passed_docs += 1
            status_str = "PASSED"
        else:
            failed_docs += 1
            status_str = "FAILED"

        if verbose:
            print(
                f"{company:<12} | {source_file:<25} | "
                f"{doc_audit['raw_tokens_total']:>6d} | "
                f"{doc_audit['cleaned_tokens_total']:>6d} | "
                f"{doc_audit['furniture_tokens_total']:>5d} | "
                f"{doc_audit['content_tokens_lost']:>5d} | "
                f"{doc_audit['content_tokens_modified']:>5d} | "
                f"{status_str:<7}"
            )

    corpus_valid = (total_lost_tokens == 0 and total_modified_tokens == 0 and failed_docs == 0)
    loss_rate = (total_lost_tokens / total_raw_tokens * 100) if total_raw_tokens else 0.0

    if verbose:
        print("=" * 105)
        print("CORPUS AUDIT SUMMARY")
        print("=" * 105)
        print(f"Total Documents Audited     : {len(doc_results)}")
        print(f"Documents Passed            : {passed_docs} / {len(doc_results)} ({passed_docs/len(doc_results)*100:.1f}%)")
        print(f"Documents Failed            : {failed_docs}")
        print(f"Total Raw Financial Tokens  : {total_raw_tokens:,}")
        print(f"Total Cleaned Tokens (Pres) : {total_cleaned_tokens:,}")
        print(f"Total Furniture Tokens (Rem): {total_furniture_tokens:,}")
        print(f"Financial Content Lost      : {total_lost_tokens}")
        print(f"Financial Content Modified  : {total_modified_tokens}")
        print(f"Financial Token Loss Rate   : {loss_rate:.4f}%")
        print(f"Overall Audit Status        : {'100% PASSED' if corpus_valid else 'FAILED'}")
        print("=" * 105 + "\n")

    return {
        "is_valid": corpus_valid,
        "total_documents": len(doc_results),
        "passed_documents": passed_docs,
        "failed_documents": failed_docs,
        "total_raw_tokens": total_raw_tokens,
        "total_cleaned_tokens": total_cleaned_tokens,
        "total_furniture_tokens": total_furniture_tokens,
        "total_lost_tokens": total_lost_tokens,
        "total_modified_tokens": total_modified_tokens,
        "loss_rate_pct": loss_rate,
        "document_results": doc_results
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run financial token integrity audit on raw vs processed documents.")
    parser.add_argument("--inventory", type=str, default="dataset_inventory.csv", help="Path to dataset_inventory.csv")
    parser.add_argument("--raw", type=str, default=None, help="Audit a single raw PDF file")
    parser.add_argument("--processed", type=str, default=None, help="Path to single processed JSON file")
    args = parser.parse_args()

    if args.raw and args.processed:
        res = audit_document(args.raw, args.processed)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["is_valid"] else 1)
    else:
        corpus_summary = run_corpus_audit(inventory_path=args.inventory)
        sys.exit(0 if corpus_summary["is_valid"] else 1)
