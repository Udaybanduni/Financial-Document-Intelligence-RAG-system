"""
Structure-Aware Recursive Chunker
=================================
Financial Document Intelligence & Analysis System (Stage 2: Chunking)

Implements structure-aware recursive chunking for SEC Form 10-K filings.
Preserves section boundaries, page traceability, financial figures,
and guarantees deterministic chunk IDs.
"""

import os
import re
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

try:
    from chunking.config import ChunkingConfig
    from chunking.tokenizer import FinancialTokenizer, get_tokenizer
    from chunking.recursive_splitter import recursive_split_text, split_sentences_financial
    from chunking.bge_safety import (
        get_bge_tokenizer,
        count_bge_tokens,
        recursive_bge_split,
        merge_safe_siblings
    )
except ImportError:
    from src.chunking.config import ChunkingConfig
    from src.chunking.tokenizer import FinancialTokenizer, get_tokenizer
    from src.chunking.recursive_splitter import recursive_split_text, split_sentences_financial
    from src.chunking.bge_safety import (
        get_bge_tokenizer,
        count_bge_tokens,
        recursive_bge_split,
        merge_safe_siblings
    )


@dataclass
class DocumentChunk:
    """
    Representation of a single structure-aware document chunk.

    Schema:
        chunk_id: Deterministic unique identifier (e.g., 'apple_2025_p12_c001')
        company: Name of the reporting entity
        document_year: Calendar / filing year
        financial_year: Fiscal year covered by report
        document_type: Filing type (e.g., '10-K')
        source_file: Original PDF filename
        source_pages: List of 1-indexed page numbers contributing to chunk
        page_number: Primary / starting page number
        section_header: SEC section / Item heading
        token_count: Exact BPE token count
        text: Preprocessed text content
    """
    chunk_id: str
    company: str
    document_year: int
    financial_year: int
    document_type: str
    source_file: str
    source_pages: List[int]
    page_number: int
    section_header: str
    token_count: int
    text: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to standard dictionary format."""
        return {
            "chunk_id": self.chunk_id,
            "company": self.company,
            "document_year": self.document_year,
            "financial_year": self.financial_year,
            "document_type": self.document_type,
            "source_file": self.source_file,
            "source_pages": self.source_pages,
            "page_number": self.page_number,
            "section_header": self.section_header,
            "token_count": self.token_count,
            "text": self.text
        }


@dataclass
class _TextSegment:
    """Internal structural text unit tagged with its source page."""
    text: str
    page_number: int
    token_count: int


class StructureAwareChunker:
    """
    Structure-aware recursive chunker for SEC 10-K filings.
    """

    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or ChunkingConfig()
        self.tokenizer = get_tokenizer(self.config.tokenizer_name)
        self.bge_tokenizer = (
            get_bge_tokenizer(self.config.bge_model_name)
            if self.config.enable_bge_safety_guard
            else None
        )
        self.safety_split_chunks_count = 0

    def _apply_bge_guard(self, text: str) -> List[str]:
        """
        Secondary BGE Tokenizer Safety Guard.
        Ensures text never exceeds max_bge_tokens (default: 500).
        If bge_tokens <= max_bge_tokens, returns [text].
        Otherwise, recursively splits using structural boundaries
        (paragraphs -> lines -> financial sentences -> words -> tokens),
        merges safe adjacent siblings, and returns safe pieces.
        """
        if not self.config.enable_bge_safety_guard or not self.bge_tokenizer:
            return [text]

        bge_cnt = count_bge_tokens(text, self.bge_tokenizer)
        if bge_cnt <= self.config.max_bge_tokens:
            return [text]

        self.safety_split_chunks_count += 1
        raw_pieces = recursive_bge_split(
            text,
            max_tokens=self.config.max_bge_tokens,
            tokenizer=self.bge_tokenizer
        )
        safe_pieces = merge_safe_siblings(
            raw_pieces,
            max_tokens=self.config.max_bge_tokens,
            tokenizer=self.bge_tokenizer
        )
        return safe_pieces

    def _extract_overlap_segments(
        self,
        current_segments: List[_TextSegment]
    ) -> List[_TextSegment]:
        """
        Extract trailing semantic units amounting to ~config.chunk_overlap tokens.
        """
        if not current_segments or self.config.chunk_overlap <= 0:
            return []

        overlap_target = self.config.chunk_overlap
        overlap_segments: List[_TextSegment] = []
        overlap_tokens = 0

        # Try to select whole segments from the tail
        for s in reversed(current_segments):
            if overlap_tokens + s.token_count <= int(overlap_target * 1.5):
                overlap_segments.insert(0, s)
                overlap_tokens += s.token_count
            else:
                break

        # If last segment is too large to fit in whole units, extract trailing sentences
        if not overlap_segments and current_segments:
            last_seg = current_segments[-1]
            sentences = split_sentences_financial(last_seg.text)
            trailing_sentences = []
            sent_tokens = 0
            for sent in reversed(sentences):
                stok = self.tokenizer.count_tokens(sent)
                if sent_tokens + stok <= int(overlap_target * 1.3):
                    trailing_sentences.insert(0, sent)
                    sent_tokens += stok
                else:
                    break

            if trailing_sentences and len(trailing_sentences) < len(sentences):
                ov_text = " ".join(trailing_sentences).strip()
                if ov_text:
                    overlap_segments = [_TextSegment(
                        text=ov_text,
                        page_number=last_seg.page_number,
                        token_count=self.tokenizer.count_tokens(ov_text)
                    )]

        # Guarantee strict forward progress: overlap cannot be 100% of current_segments
        if len(overlap_segments) >= len(current_segments):
            overlap_segments = overlap_segments[1:]

        return overlap_segments

    def chunk_document(
        self,
        pages: List[Dict[str, Any]],
        doc_metadata: Optional[Dict[str, Any]] = None
    ) -> List[DocumentChunk]:
        """
        Process an ordered list of page dictionaries into structure-aware chunks.

        Args:
            pages: List of preprocessed page dictionaries from MSE-1 pipeline.
            doc_metadata: Optional override for document-level metadata.

        Returns:
            List of DocumentChunk objects with deterministic IDs and full traceability.
        """
        if not pages:
            return []

        # 1. Resolve Document-level Metadata
        meta = doc_metadata or {}
        first_page = pages[0]
        company = meta.get("company", first_page.get("company", "Unknown"))
        document_year = meta.get(
            "document_year", first_page.get("document_year", 0)
        )
        financial_year = meta.get(
            "financial_year", first_page.get("financial_year", document_year)
        )
        document_type = meta.get(
            "document_type", first_page.get("document_type", "10-K")
        )
        source_file = meta.get(
            "source_file", first_page.get("source_file", first_page.get("source", "unknown.pdf"))
        )

        company_clean = re.sub(r"[^a-zA-Z0-9]", "", company).lower()

        # 2. Group pages by Section if preserve_section_boundaries is active
        section_groups: List[Dict[str, Any]] = []
        if self.config.preserve_section_boundaries:
            current_section = None
            current_group_pages: List[Dict[str, Any]] = []

            for p in pages:
                sec = p.get("section_header", p.get("section", "General"))
                if sec != current_section and current_group_pages:
                    section_groups.append({
                        "section_header": current_section,
                        "pages": current_group_pages
                    })
                    current_group_pages = []
                current_section = sec
                current_group_pages.append(p)

            if current_group_pages:
                section_groups.append({
                    "section_header": current_section,
                    "pages": current_group_pages
                })
        else:
            section_groups.append({
                "section_header": "Combined",
                "pages": pages
            })

        # 3. Process each section group into chunks
        all_chunks: List[DocumentChunk] = []
        global_chunk_idx = 0

        for sgroup in section_groups:
            section_header = sgroup["section_header"]
            group_pages = sgroup["pages"]

            # Flatten page texts into structural segments
            segments: List[_TextSegment] = []
            for p in group_pages:
                page_num = p.get("page_number", p.get("page", 1))
                page_text = p.get("text", "").strip()
                if not page_text:
                    continue

                split_pieces = recursive_split_text(
                    page_text,
                    max_tokens=self.config.target_chunk_size,
                    tokenizer=self.tokenizer
                )
                for piece in split_pieces:
                    ptok = self.tokenizer.count_tokens(piece)
                    segments.append(_TextSegment(
                        text=piece,
                        page_number=page_num,
                        token_count=ptok
                    ))

            if not segments:
                continue

            # Accumulate segments into chunks respecting target and max chunk sizes
            section_chunks: List[DocumentChunk] = []
            current_segments: List[_TextSegment] = []
            current_tokens = 0
            overlap_prefix_len = 0  # number of leading segments that are overlap

            i = 0
            while i < len(segments):
                seg = segments[i]

                # Check if adding this segment fits within max_chunk_size
                if not current_segments or (current_tokens + seg.token_count <= self.config.max_chunk_size):
                    current_segments.append(seg)
                    current_tokens += seg.token_count
                    i += 1
                else:
                    # Emit current chunk
                    chunk_text = "\n\n".join(s.text for s in current_segments).strip()
                    if len(chunk_text) >= self.config.min_content_chars:
                        source_pages = sorted(list(set(s.page_number for s in current_segments)))
                        start_page = min(source_pages) if source_pages else 1

                        emitted_texts = self._apply_bge_guard(chunk_text)
                        for piece_text in emitted_texts:
                            if not piece_text.strip():
                                continue
                            global_chunk_idx += 1
                            chunk_id = f"{company_clean}_{document_year}_p{start_page}_c{global_chunk_idx:03d}"
                            tok_cnt = self.tokenizer.count_tokens(piece_text)

                            new_chunk = DocumentChunk(
                                chunk_id=chunk_id,
                                company=company,
                                document_year=document_year,
                                financial_year=financial_year,
                                document_type=document_type,
                                source_file=source_file,
                                source_pages=source_pages,
                                page_number=start_page,
                                section_header=section_header,
                                token_count=tok_cnt,
                                text=piece_text
                            )
                            section_chunks.append(new_chunk)

                    # Prepare overlap for next chunk
                    overlap = self._extract_overlap_segments(current_segments)
                    current_segments = list(overlap)
                    current_tokens = sum(s.token_count for s in current_segments)
                    overlap_prefix_len = len(overlap)

            # Handle remaining trailing segments for this section
            # Discard if it only contains the overlap prefix without newly added text
            new_segments_in_tail = current_segments[overlap_prefix_len:] if overlap_prefix_len > 0 else current_segments

            if new_segments_in_tail:
                tail_text = "\n\n".join(s.text for s in current_segments).strip()
                if len(tail_text) >= self.config.min_content_chars:
                    tail_tokens = self.tokenizer.count_tokens(tail_text)

                    # If tail is very small and previous chunk exists in this section, merge if within bounds
                    can_merge = False
                    if (tail_tokens < self.config.min_chunk_size) and section_chunks:
                        prev_chunk = section_chunks[-1]
                        merged_text = (prev_chunk.text + "\n\n" + tail_text).strip()
                        merged_tokens = self.tokenizer.count_tokens(merged_text)
                        
                        # Merge if doesn't exceed max_chunk_size AND BGE safety limit
                        if merged_tokens <= self.config.max_chunk_size:
                            if self.config.enable_bge_safety_guard and self.bge_tokenizer:
                                merged_bge_tokens = count_bge_tokens(merged_text, self.bge_tokenizer)
                                can_merge = (merged_bge_tokens <= self.config.max_bge_tokens)
                            else:
                                can_merge = True

                        if can_merge:
                            prev_chunk.text = merged_text
                            prev_chunk.source_pages = sorted(list(set(
                                prev_chunk.source_pages + [s.page_number for s in current_segments]
                            )))
                            prev_chunk.token_count = merged_tokens
                    
                    if not can_merge:
                        source_pages = sorted(list(set(s.page_number for s in current_segments)))
                        start_page = min(source_pages) if source_pages else 1
                        emitted_texts = self._apply_bge_guard(tail_text)
                        for piece_text in emitted_texts:
                            if not piece_text.strip():
                                continue
                            global_chunk_idx += 1
                            chunk_id = f"{company_clean}_{document_year}_p{start_page}_c{global_chunk_idx:03d}"
                            tok_cnt = self.tokenizer.count_tokens(piece_text)
                            section_chunks.append(DocumentChunk(
                                chunk_id=chunk_id,
                                company=company,
                                document_year=document_year,
                                financial_year=financial_year,
                                document_type=document_type,
                                source_file=source_file,
                                source_pages=source_pages,
                                page_number=start_page,
                                section_header=section_header,
                                token_count=tok_cnt,
                                text=piece_text
                            ))

            all_chunks.extend(section_chunks)

        return all_chunks

    def chunk_processed_file(
        self,
        input_json_path: str,
        output_json_path: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Load a processed document JSON, generate chunks, and optionally save output.

        Args:
            input_json_path: Path to MSE-1 processed JSON file.
            output_json_path: Optional destination path for chunk JSON.

        Returns:
            List of chunk dictionaries.
        """
        if not os.path.exists(input_json_path):
            raise FileNotFoundError(f"Processed file not found: {input_json_path}")

        with open(input_json_path, "r", encoding="utf-8") as f:
            pages = json.load(f)

        chunks = self.chunk_document(pages)
        chunk_dicts = [c.to_dict() for c in chunks]

        if output_json_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(chunk_dicts, f, ensure_ascii=False, indent=2)

        return chunk_dicts


def chunk_document(
    pages: List[Dict[str, Any]],
    config: Optional[ChunkingConfig] = None
) -> List[Dict[str, Any]]:
    """Convenience function to chunk document pages."""
    chunker = StructureAwareChunker(config)
    return [c.to_dict() for c in chunker.chunk_document(pages)]


def chunk_file(
    input_path: str,
    output_path: Optional[str] = None,
    config: Optional[ChunkingConfig] = None
) -> List[Dict[str, Any]]:
    """Convenience function to chunk a processed JSON file."""
    chunker = StructureAwareChunker(config)
    return chunker.chunk_processed_file(input_path, output_path)
