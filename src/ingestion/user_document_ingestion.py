"""
User Document Ingestion & Validation Pipeline
==============================================
Financial Document Intelligence & Analysis System

Provides isolated ingestion, validation, preprocessing, and structure-aware chunking
for user-uploaded financial PDF documents.

Key Principles:
1. Strict PDF Validation:
   - Validates file format, size limits, corruption, and text extractability.
   - Gracefully rejects empty or scanned/image-only PDFs with informative errors.
2. Zero Corpus Contamination:
   - User documents are processed into session-isolated directories and structures.
   - Never writes to the production 36-document corpus index.
3. Provenance & Metadata Fidelity:
   - Extracts document_id, upload_session_id, page numbers, sections, and chunk IDs.
   - Detects company/year only when confident; never hallucinates metadata.
4. Component Reuse:
   - Reuses existing preprocessing (clean_text, safe hyphenation, whitespace repair),
     section detection, and structure-aware chunking.
"""

import os
import sys
import re
import uuid
import json
import logging
from pathlib import Path
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple, Union, Callable
import pymupdf

# Ensure project root and src/ are on sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if _repo_root not in sys.path:
    sys.path.insert(1, _repo_root)

try:
    from preprocessing.preprocessor import preprocess_pages
    from preprocessing.section_detector import assign_sections
    from chunking.chunker import StructureAwareChunker, DocumentChunk
    from chunking.config import ChunkingConfig
    from rag.query_processor import COMPANY_ALIASES
except ImportError:
    from src.preprocessing.preprocessor import preprocess_pages
    from src.preprocessing.section_detector import assign_sections
    from src.chunking.chunker import StructureAwareChunker, DocumentChunk
    from src.chunking.config import ChunkingConfig
    from src.rag.query_processor import COMPANY_ALIASES

logger = logging.getLogger(__name__)

# Maximum allowed file size for user uploads (default: 50 MB)
DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024


@dataclass
class PDFValidationResult:
    """Result of PDF file validation."""
    is_valid: bool
    error_message: Optional[str] = None
    page_count: int = 0
    total_characters: int = 0
    total_words: int = 0
    file_size_bytes: int = 0
    is_scanned: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UploadedDocumentMetadata:
    """Standardized metadata record for an ingested user document."""
    document_id: str
    document_name: str
    upload_session_id: str
    company: Optional[str]
    document_year: Optional[int]
    financial_year: Optional[int]
    document_type: str
    page_count: int
    chunk_count: int
    file_size_bytes: int
    storage_dir: str
    chunks_file: str
    vector_store_dir: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UploadedDocumentMetadata":
        """Instantiates UploadedDocumentMetadata from a dictionary."""
        return cls(
            document_id=data.get("document_id", ""),
            document_name=data.get("document_name", ""),
            upload_session_id=data.get("upload_session_id", ""),
            company=data.get("company"),
            document_year=data.get("document_year"),
            financial_year=data.get("financial_year"),
            document_type=data.get("document_type", "FinancialDocument"),
            page_count=data.get("page_count", 0),
            chunk_count=data.get("chunk_count", 0),
            file_size_bytes=data.get("file_size_bytes", 0),
            storage_dir=data.get("storage_dir", ""),
            chunks_file=data.get("chunks_file", ""),
            vector_store_dir=data.get("vector_store_dir", ""),
            created_at=data.get("created_at") or datetime.now().isoformat()
        )


class UserDocumentIngestion:
    """
    Handles PDF validation, text extraction, section detection,
    and structure-aware chunking for user-uploaded documents.
    """

    def __init__(
        self,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        chunking_config: Optional[ChunkingConfig] = None
    ):
        self.max_file_size_bytes = max_file_size_bytes
        self.chunking_config = chunking_config or ChunkingConfig()

    def validate_pdf(
        self,
        file_input: Union[bytes, str, Path],
        filename: str
    ) -> Tuple[PDFValidationResult, Optional[pymupdf.Document]]:
        """
        Validates the uploaded PDF file:
        - Rejects non-PDF extensions/types.
        - Rejects files exceeding size limit.
        - Rejects empty files (0 bytes).
        - Rejects corrupted/unreadable PDFs.
        - Detects empty or scanned/image-only PDFs lacking extractable text.

        Returns:
            Tuple of (PDFValidationResult, optional open pymupdf.Document).
        """
        # 1. Filename / Extension check
        if not filename.lower().endswith(".pdf"):
            return PDFValidationResult(
                is_valid=False,
                error_message="Unsupported file format. Please upload a standard PDF document (.pdf)."
            ), None

        # 2. File size & data check
        if isinstance(file_input, bytes):
            file_bytes = file_input
            file_size = len(file_bytes)
        else:
            path = Path(file_input)
            if not path.exists():
                return PDFValidationResult(
                    is_valid=False,
                    error_message=f"File not found: {filename}"
                ), None
            file_size = path.stat().st_size
            with open(path, "rb") as f:
                file_bytes = f.read()

        if file_size == 0:
            return PDFValidationResult(
                is_valid=False,
                error_message="The uploaded file is empty (0 bytes). Please upload a valid PDF.",
                file_size_bytes=0
            ), None

        if file_size > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            size_mb = file_size / (1024 * 1024)
            return PDFValidationResult(
                is_valid=False,
                error_message=f"File size ({size_mb:.1f} MB) exceeds maximum allowed size ({max_mb:.0f} MB).",
                file_size_bytes=file_size
            ), None

        # 3. Document structure & readability check via PyMuPDF
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as e:
            return PDFValidationResult(
                is_valid=False,
                error_message=f"The uploaded PDF file is corrupted or cannot be parsed: {str(e)}",
                file_size_bytes=file_size
            ), None

        page_count = len(doc)
        if page_count == 0:
            doc.close()
            return PDFValidationResult(
                is_valid=False,
                error_message="The uploaded PDF contains 0 pages.",
                file_size_bytes=file_size,
                page_count=0
            ), None

        # 4. Text extractability & scanned PDF check
        total_chars = 0
        total_words = 0
        for page in doc:
            text = page.get_text("text") or ""
            total_chars += len(text.strip())
            total_words += len(text.split())

        # If very little extractable text exists across the entire document
        if total_chars < 20 or total_words < 4:
            doc.close()
            return PDFValidationResult(
                is_valid=False,
                error_message=(
                    "The uploaded PDF does not contain extractable text. "
                    "It appears to be a scanned image-only PDF. "
                    "Optical Character Recognition (OCR) is not enabled on this system."
                ),
                page_count=page_count,
                total_characters=total_chars,
                total_words=total_words,
                file_size_bytes=file_size,
                is_scanned=True
            ), None

        return PDFValidationResult(
            is_valid=True,
            page_count=page_count,
            total_characters=total_chars,
            total_words=total_words,
            file_size_bytes=file_size,
            is_scanned=False
        ), doc

    def extract_raw_pages(self, doc: pymupdf.Document) -> List[Dict[str, Any]]:
        """
        Extracts raw text per page with 1-indexed page numbering.
        """
        pages = []
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append({
                "page": page_num,
                "text": text
            })
        return pages

    def infer_metadata(
        self,
        filename: str,
        pages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Infers document company, year, and type without hallucination.
        Returns None for company or year if cannot be confidently determined.
        """
        stem = Path(filename).stem
        combined_early_text = " ".join(p.get("text", "") for p in pages[:5])

        # 1. Company Detection
        detected_company: Optional[str] = None
        # Check filename first against canonical aliases
        for canonical, aliases in COMPANY_ALIASES.items():
            for alias in aliases:
                # Word-boundary match in filename stem
                pattern = r"(?:^|[\W_])" + re.escape(alias) + r"(?:$|[\W_])"
                if re.search(pattern, stem, re.IGNORECASE):
                    detected_company = canonical
                    break
            if detected_company:
                break

        # If not found in filename, check early pages for prominent title mentions
        if not detected_company and combined_early_text:
            for canonical, aliases in COMPANY_ALIASES.items():
                for alias in aliases:
                    pattern = r"\b" + re.escape(alias) + r"\b"
                    if re.search(pattern, combined_early_text, re.IGNORECASE):
                        detected_company = canonical
                        break
                if detected_company:
                    break

        # 2. Year Detection
        detected_year: Optional[int] = None
        # Search filename for 4-digit year (19xx or 20xx)
        year_match = re.search(r"\b(19\d{2}|20\d{2})\b", stem)
        if year_match:
            detected_year = int(year_match.group(1))
        elif combined_early_text:
            # Look for fiscal year ended / annual report patterns
            reg_patterns = [
                r"for\s+the\s+fiscal\s+year\s+ended[\s\S]{1,80}?(20\d{2}|19\d{2})",
                r"fiscal\s+year\s+ended[\s\S]{1,80}?(20\d{2}|19\d{2})",
                r"annual\s+report\s+(20\d{2}|19\d{2})",
                r"\b(20\d{2})\s+annual\s+report\b"
            ]
            for pat in reg_patterns:
                m = re.search(pat, combined_early_text, re.IGNORECASE)
                if m:
                    ym = re.search(r"(20\d{2}|19\d{2})", m.group(0))
                    if ym:
                        detected_year = int(ym.group(1))
                        break

        # 3. Document Type Detection
        if re.search(r"10[_-]?k", stem, re.IGNORECASE) or re.search(r"\bform\s+10-k\b", combined_early_text, re.IGNORECASE):
            doc_type = "10-K"
        elif "annual" in stem.lower() or "report" in stem.lower() or "annual report" in combined_early_text.lower():
            doc_type = "AnnualReport"
        elif "quarterly" in stem.lower() or "10-q" in stem.lower():
            doc_type = "QuarterlyReport"
        else:
            doc_type = "FinancialDocument"

        return {
            "company": detected_company,
            "document_year": detected_year,
            "financial_year": detected_year,
            "document_type": doc_type
        }

    def preprocess_and_detect_sections(
        self,
        raw_pages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Cleans page text using existing preprocessor and assigns section headers.
        """
        # Run standard preprocessing with validation=False so non-10K user documents succeed safely
        cleaned_pages, _ = preprocess_pages(raw_pages, validate=False)

        # Detect sections (Item 1, Item 8, Notes, etc. or fallback to 'General')
        structured_pages = assign_sections(cleaned_pages)
        return structured_pages

    def create_chunks(
        self,
        structured_pages: List[Dict[str, Any]],
        inferred_meta: Dict[str, Any],
        filename: str,
        document_id: str,
        session_id: str
    ) -> List[DocumentChunk]:
        """
        Produces structure-aware chunks reusing StructureAwareChunker.
        """
        chunker = StructureAwareChunker(config=self.chunking_config)

        # Prepare metadata for chunker
        company_label = inferred_meta.get("company") or "UploadedDoc"
        doc_year = inferred_meta.get("document_year") or 0
        fin_year = inferred_meta.get("financial_year") or doc_year
        doc_type = inferred_meta.get("document_type") or "UploadedDoc"

        doc_meta = {
            "company": company_label,
            "document_year": doc_year,
            "financial_year": fin_year,
            "document_type": doc_type,
            "source_file": filename
        }

        # Format structured pages for chunker
        formatted_pages = []
        for p in structured_pages:
            formatted_pages.append({
                "page": p.get("page", 1),
                "page_number": p.get("page", 1),
                "section": p.get("section", "General"),
                "section_header": p.get("section", "General"),
                "text": p.get("text", "")
            })

        chunks = chunker.chunk_document(formatted_pages, doc_metadata=doc_meta)

        # Ensure chunks have deterministic identifiers and session metadata
        for idx, chunk in enumerate(chunks, start=1):
            chunk.chunk_id = f"upload_{document_id[:8]}_p{chunk.page_number}_c{idx:03d}"

        return chunks

    def ingest_pdf(
        self,
        file_input: Union[bytes, str, Path],
        filename: str,
        session_id: Optional[str] = None,
        base_upload_dir: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Tuple[UploadedDocumentMetadata, List[DocumentChunk]]:
        """
        Full end-to-end user document ingestion pipeline:
        1. Validate PDF file
        2. Extract raw pages
        3. Infer metadata (without hallucination)
        4. Preprocess text & assign sections
        5. Generate structure-aware chunks
        6. Persist isolated session artifacts

        Returns:
            Tuple of (UploadedDocumentMetadata, List[DocumentChunk]).
        """
        if progress_callback:
            progress_callback(0.05, "Validating PDF file structure and integrity...")

        # Validate
        validation, doc = self.validate_pdf(file_input, filename)
        if not validation.is_valid:
            raise ValueError(validation.error_message)

        if progress_callback:
            progress_callback(0.12, f"Extracting text from {validation.page_count} pages...")

        try:
            # Extract
            raw_pages = self.extract_raw_pages(doc)
        finally:
            doc.close()

        # Generate IDs
        session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"
        document_id = f"doc_{uuid.uuid4().hex[:12]}"

        # Infer metadata
        if progress_callback:
            progress_callback(0.20, "Detecting document metadata (company, year, type)...")
        inferred_meta = self.infer_metadata(filename, raw_pages)

        # Preprocess & detect sections
        if progress_callback:
            progress_callback(0.28, "Preprocessing text and identifying structural sections...")
        structured_pages = self.preprocess_and_detect_sections(raw_pages)

        # Chunk
        if progress_callback:
            progress_callback(0.36, "Generating structure-aware chunks with BGE tokenizer limits...")
        chunks = self.create_chunks(
            structured_pages=structured_pages,
            inferred_meta=inferred_meta,
            filename=filename,
            document_id=document_id,
            session_id=session_id
        )

        if not chunks:
            raise ValueError("No text chunks could be generated from the uploaded document.")

        if progress_callback:
            progress_callback(0.44, f"Created {len(chunks)} chunks. Preparing isolated session storage...")

        # Prepare isolated storage directory
        base_dir = base_upload_dir or os.path.join(_repo_root, "data", "user_uploads")
        session_dir = os.path.join(base_dir, session_id)
        os.makedirs(session_dir, exist_ok=True)

        chunks_file = os.path.join(session_dir, "chunks.jsonl")
        vector_store_dir = os.path.join(session_dir, "vector_store")
        os.makedirs(vector_store_dir, exist_ok=True)

        # Save isolated chunks JSONL
        with open(chunks_file, "w", encoding="utf-8") as f:
            for c in chunks:
                record = c.to_dict()
                record["document_id"] = document_id
                record["upload_session_id"] = session_id
                # Record explicit company and year metadata
                record["company_detected"] = inferred_meta.get("company")
                record["year_detected"] = inferred_meta.get("document_year")
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Create metadata record
        meta_record = UploadedDocumentMetadata(
            document_id=document_id,
            document_name=filename,
            upload_session_id=session_id,
            company=inferred_meta.get("company"),
            document_year=inferred_meta.get("document_year"),
            financial_year=inferred_meta.get("financial_year"),
            document_type=inferred_meta.get("document_type", "FinancialDocument"),
            page_count=validation.page_count,
            chunk_count=len(chunks),
            file_size_bytes=validation.file_size_bytes,
            storage_dir=session_dir,
            chunks_file=chunks_file,
            vector_store_dir=vector_store_dir
        )

        # Save document info JSON
        doc_info_path = os.path.join(session_dir, "document_info.json")
        with open(doc_info_path, "w", encoding="utf-8") as f:
            f.write(meta_record.to_json())

        return meta_record, chunks
