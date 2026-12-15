import os
import sys
import json
import re
from typing import Optional, Dict, Any, List

# Add src folder to Python path
src_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from ingestion.pdf_loader import extract_text_from_pdf
from preprocessing.preprocessor import preprocess_pages
from preprocessing.section_detector import assign_sections


def parse_metadata_from_path(pdf_path: str) -> Dict[str, Any]:
    """
    Extract company, document_year, and document_type from filename and directory.
    Handles varied naming conventions dynamically:
    - 'Apple_2023_10K.pdf'
    - 'alphabet_2024.pdf'
    - 'meta_2025.pdf'
    - 'jpMorgan_2026.pdf'
    - 'Microsoft_2022_AnnualReport.pdf'
    """
    filename = os.path.splitext(os.path.basename(pdf_path))[0]
    parent_dir = os.path.basename(os.path.dirname(pdf_path))
    
    # 1. Company extraction: parent directory is the primary source of truth if not "raw"
    if parent_dir and parent_dir != "raw":
        company = parent_dir
    else:
        match_prefix = re.match(r"([A-Za-z]+)", filename)
        company = match_prefix.group(1) if match_prefix else "Unknown"

    # Standardize casing for well-known prefixes if needed
    if company.lower() == "jpmorgan":
        company = "jpMorgan"

    # 2. Document Year extraction: detect any 4-digit year (19xx or 20xx)
    from datetime import datetime
    year_match = re.search(r"(19\d{2}|20\d{2})", filename)
    document_year = int(year_match.group(1)) if year_match else datetime.now().year

    # 3. Document Type extraction
    if re.search(r"10[_-]?k", filename, re.IGNORECASE):
        document_type = "10-K"
    elif "annual" in filename.lower() or "report" in filename.lower():
        document_type = "AnnualReport"
    else:
        document_type = "10-K"

    return {
        "company": company,
        "document_year": document_year,
        "document_type": document_type
    }


def detect_financial_year(pages: List[Dict[str, Any]], fallback_year: Optional[int] = None) -> Optional[int]:
    """
    Extract corporate fiscal year covered by the filing from text of early pages.
    Conceptually distinct from document_year (calendar filing year).
    """
    first_text = " ".join(p.get("text", "") for p in pages[:15])
    regex_patterns = [
        r"for the fiscal year ended[\s\S]{1,80}?(20\d{2}|19\d{2})",
        r"fiscal year ended[\s\S]{1,80}?(20\d{2}|19\d{2})",
        r"annual report\s+(20\d{2})",
    ]
    for pat in regex_patterns:
        m = re.search(pat, first_text, re.IGNORECASE)
        if m:
            ym = re.search(r"(20\d{2}|19\d{2})", m.group(0))
            if ym:
                return int(ym.group(1))
    return fallback_year


def process_document(
    pdf_path: str,
    company: Optional[str] = None,
    document_year: Optional[int] = None,
    financial_year: Optional[int] = None,
    document_type: Optional[str] = None,
    output_dir: Optional[str] = None,
    validate: bool = True
) -> Dict[str, Any]:
    """
    Execute the end-to-end document preprocessing pipeline:
    1. Extract PDF pages
    2. Apply safe preprocessing (furniture removal, safe hyphenation, case repair, joined-word repair, whitespace)
    3. Detect sections at page level
    4. Validate financial token integrity
    5. Save structured JSON output

    Returns summary metrics dictionary.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    # Metadata extraction
    inferred_meta = parse_metadata_from_path(pdf_path)
    company = company or inferred_meta["company"]
    document_year = document_year if document_year is not None else inferred_meta["document_year"]
    document_type = document_type or inferred_meta["document_type"]
    source = os.path.basename(pdf_path)

    # 1. Extract PDF
    print("=" * 60)
    print(f"Starting extraction for: {source}")
    print("=" * 60)
    pages = extract_text_from_pdf(pdf_path)
    print(f"PDF extraction completed: {len(pages)} pages extracted.")

    # 2. Preprocess pages
    cleaned_pages, preproc_meta = preprocess_pages(pages, validate=validate)
    print(f"Preprocessing completed: {len(cleaned_pages)} pages processed.")

    # 3. Detect sections
    structured_pages = assign_sections(cleaned_pages)
    print("Section detection completed.")

    # 4. Structure documents
    fin_year = financial_year or detect_financial_year(structured_pages, fallback_year=document_year)
    documents: List[Dict[str, Any]] = []
    for page in structured_pages:
        documents.append({
            "company": company,
            "document_year": document_year,
            "financial_year": fin_year,
            "document_type": document_type,
            "source_file": source,
            "source": source,
            "page_number": page["page"],
            "page": page["page"],
            "section_header": page["section"],
            "section": page["section"],
            "text": page["text"]
        })

    # 5. Output Path & Saving
    if not output_dir:
        output_dir = os.path.join("data", "processed", company)
    os.makedirs(output_dir, exist_ok=True)

    base_raw = os.path.splitext(source)[0]
    candidate_names = [
        f"{base_raw}.json",
        f"{base_raw.lower()}.json",
        f"{company}_{document_year}_10K.json",
        f"{company}_{document_year}_10k.json",
    ]
    output_filename = f"{company}_{document_year}_10K.json"
    for cname in candidate_names:
        if os.path.exists(os.path.join(output_dir, cname)):
            output_filename = cname
            break

    output_path = os.path.join(output_dir, output_filename)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)

    # Report & Metrics
    val_report = preproc_meta.get("validation_report", {})
    rep_patterns = preproc_meta.get("repeated_patterns", {})
    bottom_pats = rep_patterns.get("bottom_patterns", set())
    top_pats = rep_patterns.get("top_patterns", set())

    metrics = {
        "source": source,
        "source_file": source,
        "company": company,
        "document_year": document_year,
        "financial_year": fin_year,
        "document_type": document_type,
        "pages_extracted": len(pages),
        "pages_processed": len(cleaned_pages),
        "headers_detected": list(top_pats),
        "footers_detected": list(bottom_pats),
        "furniture_lines_removed": preproc_meta.get("removed_furniture_count", 0),
        "financial_tokens_raw": val_report.get("raw_tokens_total", 0),
        "financial_tokens_cleaned": val_report.get("cleaned_tokens_total", 0),
        "financial_tokens_in_furniture": val_report.get("furniture_tokens_total", 0),
        "financial_tokens_lost": val_report.get("content_tokens_lost", 0),
        "financial_tokens_modified": val_report.get("content_tokens_modified", 0),
        "validation_passed": val_report.get("is_valid", False),
        "output_path": output_path
    }

    print("\n" + "=" * 60)
    print(f"PIPELINE EXECUTION SUMMARY: {company} ({document_year})")
    print("=" * 60)
    print(f"Pages Extracted             : {metrics['pages_extracted']}")
    print(f"Pages Processed             : {metrics['pages_processed']}")
    print(f"Detected Headers            : {metrics['headers_detected']}")
    print(f"Detected Footers            : {metrics['footers_detected']}")
    print(f"Furniture Lines Removed     : {metrics['furniture_lines_removed']}")
    print(f"Financial Tokens (Raw)      : {metrics['financial_tokens_raw']}")
    print(f"Financial Tokens (Cleaned)  : {metrics['financial_tokens_cleaned']}")
    print(f"Financial Tokens (Furniture): {metrics['financial_tokens_in_furniture']}")
    print(f"Financial Tokens Lost       : {metrics['financial_tokens_lost']}")
    print(f"Financial Tokens Modified   : {metrics['financial_tokens_modified']}")
    print(f"Validation Status           : {'PASSED' if metrics['validation_passed'] else 'FAILED'}")
    print(f"Output File                 : {output_path}")
    print("=" * 60 + "\n")

    return metrics


def process_all_documents(
    raw_dir: str = "data/raw",
    output_base_dir: str = "data/processed",
    validate: bool = True
) -> Dict[str, Any]:
    """
    Discover and process all financial PDF documents in raw_dir.
    """
    if not os.path.exists(raw_dir):
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    results = {}
    for root, _, files in os.walk(raw_dir):
        for f in sorted(files):
            if f.lower().endswith(".pdf"):
                pdf_path = os.path.join(root, f)
                # Invert company name from parent folder if present
                parent_name = os.path.basename(root)
                company = parent_name if parent_name != "raw" else None
                try:
                    summary = process_document(
                        pdf_path=pdf_path,
                        company=company,
                        output_dir=os.path.join(output_base_dir, company) if company else None,
                        validate=validate
                    )
                    results[summary["source"]] = summary
                except Exception as e:
                    print(f"Error processing {pdf_path}: {e}")
                    results[f] = {"error": str(e)}

    return results


if __name__ == "__main__":
    all_results = process_all_documents()

