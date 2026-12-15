"""
Chunking Pipeline Runner & Corpus Statistics Generator
======================================================
Financial Document Intelligence & Analysis System (Stage 2: Chunking)

Executes structure-aware recursive chunking across all processed SEC Form 10-K
documents in data/processed/, preserves metadata traceability, saves structured
chunk datasets in data/chunks/, and computes corpus-wide quality statistics.
"""

import os
import sys
import json
import argparse
import statistics
from typing import Dict, List, Any, Optional
from collections import Counter, defaultdict

# Ensure project root is in sys.path
_chunking_dir = os.path.dirname(os.path.abspath(__file__))
_src_dir = os.path.dirname(_chunking_dir)
_root_dir = os.path.dirname(_src_dir)
for p in [_root_dir, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from chunking.config import ChunkingConfig
from chunking.chunker import StructureAwareChunker, DocumentChunk


def discover_processed_files(input_dir: str) -> List[str]:
    """Discover all processed JSON documents recursively."""
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    json_files = []
    for root, _, files in os.walk(input_dir):
        for f in sorted(files):
            if f.endswith(".json") and not f.endswith("_chunks.json"):
                json_files.append(os.path.join(root, f))
    return sorted(json_files)


def run_chunking_pipeline(
    config: Optional[ChunkingConfig] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Execute structure-aware recursive chunking across the processed corpus.

    Args:
        config: ChunkingConfig instance (default: standard configuration)
        verbose: If True, log progress and statistical summaries to stdout.

    Returns:
        Comprehensive statistics dictionary.
    """
    cfg = config or ChunkingConfig()
    chunker = StructureAwareChunker(cfg)

    input_files = discover_processed_files(cfg.input_dir)
    if not input_files:
        raise RuntimeError(f"No processed JSON documents discovered under: {cfg.input_dir}")

    if verbose:
        print("=" * 70)
        print("STRUCTURE-AWARE RECURSIVE CHUNKING PIPELINE (STAGE 2)")
        print("=" * 70)
        print(f"Input Directory            : {cfg.input_dir}")
        print(f"Output Directory           : {cfg.output_dir}")
        print(f"Discovered Documents       : {len(input_files)}")
        print(f"Target Chunk Size          : {cfg.target_chunk_size} tokens")
        print(f"Max Chunk Size             : {cfg.max_chunk_size} tokens")
        print(f"Min Chunk Size             : {cfg.min_chunk_size} tokens")
        print(f"Chunk Overlap              : {cfg.chunk_overlap} tokens")
        print(f"Tokenizer                  : {cfg.tokenizer_name}")
        print(f"Preserve Section Boundaries: {cfg.preserve_section_boundaries}")
        print("=" * 70)

    os.makedirs(cfg.output_dir, exist_ok=True)

    # Save active configuration alongside chunks for reproducibility
    config_path = os.path.join(cfg.output_dir, "chunking_config.json")
    cfg.save(config_path)

    all_chunks: List[Dict[str, Any]] = []
    chunks_per_company: Dict[str, int] = Counter()
    chunks_per_document: Dict[str, int] = {}
    pages_per_document: Dict[str, int] = {}
    section_distribution: Dict[str, int] = Counter()
    multi_page_chunks_count = 0
    all_token_counts: List[int] = []
    processed_doc_keys = set()

    for file_path in input_files:
        rel_path = os.path.relpath(file_path, cfg.input_dir)
        company_folder = os.path.dirname(rel_path)
        base_name = os.path.splitext(os.path.basename(file_path))[0]

        with open(file_path, "r", encoding="utf-8") as f:
            pages = json.load(f)

        if not pages:
            continue

        doc_chunks = chunker.chunk_document(pages)
        chunk_dicts = [c.to_dict() for c in doc_chunks]

        # Destination file path mirroring folder structure
        company_out_dir = os.path.join(cfg.output_dir, company_folder)
        os.makedirs(company_out_dir, exist_ok=True)
        chunk_file_name = f"{base_name}_chunks.json"
        chunk_file_path = os.path.join(company_out_dir, chunk_file_name)

        with open(chunk_file_path, "w", encoding="utf-8") as f:
            json.dump(chunk_dicts, f, ensure_ascii=False, indent=2)

        # Update stats
        doc_key = f"{company_folder}/{base_name}"
        processed_doc_keys.add(doc_key)
        chunks_per_document[doc_key] = len(chunk_dicts)
        pages_per_document[doc_key] = len(pages)

        for c in chunk_dicts:
            all_chunks.append(c)
            company_name = c.get("company", company_folder)
            chunks_per_company[company_name] += 1
            section_distribution[c.get("section_header", "Unknown")] += 1
            tok_count = c.get("token_count", 0)
            all_token_counts.append(tok_count)
            if len(c.get("source_pages", [])) > 1:
                multi_page_chunks_count += 1

        if verbose:
            print(f"  Processed {doc_key:<40} -> {len(chunk_dicts):>4} chunks ({len(pages):>3} pages)")

    # Save consolidated dataset files
    jsonl_path = os.path.join(cfg.output_dir, "all_chunks.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Compute descriptive statistics
    total_chunks = len(all_chunks)
    avg_tokens = statistics.mean(all_token_counts) if all_token_counts else 0.0
    median_tokens = statistics.median(all_token_counts) if all_token_counts else 0.0
    min_tokens = min(all_token_counts) if all_token_counts else 0
    max_tokens = max(all_token_counts) if all_token_counts else 0

    stats = {
        "total_source_documents": len(input_files),
        "processed_documents": len(processed_doc_keys),
        "total_chunks": total_chunks,
        "total_pages_processed": sum(pages_per_document.values()),
        "chunks_per_company": dict(chunks_per_company),
        "chunks_per_document": chunks_per_document,
        "token_statistics": {
            "mean": round(avg_tokens, 2),
            "median": round(median_tokens, 2),
            "min": min_tokens,
            "max": max_tokens,
            "target_configured": cfg.target_chunk_size,
            "overlap_configured": cfg.chunk_overlap
        },
        "multi_page_chunks_count": multi_page_chunks_count,
        "multi_page_chunks_percentage": round((multi_page_chunks_count / total_chunks * 100), 2) if total_chunks else 0.0,
        "safety_split_chunks_count": chunker.safety_split_chunks_count,
        "section_distribution": dict(section_distribution),
        "output_files": {
            "config_file": config_path,
            "consolidated_jsonl": jsonl_path
        }
    }

    stats_path = os.path.join(cfg.output_dir, "chunk_statistics.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    if verbose:
        print("\n" + "=" * 70)
        print("CORPUS CHUNKING EXECUTION SUMMARY")
        print("=" * 70)
        print(f"Total Documents Processed     : {stats['processed_documents']} / {stats['total_source_documents']}")
        print(f"Total Pages Processed         : {stats['total_pages_processed']}")
        print(f"Total Chunks Generated        : {total_chunks}")
        print(f"Average Token Count           : {stats['token_statistics']['mean']}")
        print(f"Median Token Count            : {stats['token_statistics']['median']}")
        print(f"Min Token Count               : {stats['token_statistics']['min']}")
        print(f"Max Token Count               : {stats['token_statistics']['max']}")
        print(f"Chunks Spanning Multiple Pages: {multi_page_chunks_count} ({stats['multi_page_chunks_percentage']}%)")
        print("\nChunks per Company:")
        for comp, count in sorted(chunks_per_company.items()):
            print(f"  - {comp:<15}: {count:>5} chunks")
        print("\nTop 10 Sections by Chunk Count:")
        top_sections = sorted(section_distribution.items(), key=lambda x: x[1], reverse=True)[:10]
        for sec, count in top_sections:
            print(f"  - {sec:<45}: {count:>5} chunks")
        print(f"\nStatistics saved to: {stats_path}")
        print(f"Consolidated dataset: {jsonl_path}")
        print("=" * 70)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Run Structure-Aware Recursive Chunking Pipeline")
    parser.add_argument("--target-size", type=int, default=350, help="Target token count per chunk (default: 350)")
    parser.add_argument("--max-size", type=int, default=400, help="Maximum token count per chunk (default: 400)")
    parser.add_argument("--min-size", type=int, default=60, help="Minimum token count per chunk (default: 60)")
    parser.add_argument("--overlap", type=int, default=60, help="Overlap token count (default: 60)")
    parser.add_argument("--tokenizer", type=str, default="cl100k_base", help="Tokenizer encoding name (default: cl100k_base)")
    parser.add_argument("--input-dir", type=str, default="data/processed", help="Directory of processed JSON documents")
    parser.add_argument("--output-dir", type=str, default="data/chunks", help="Directory to save chunk datasets")
    parser.add_argument("--no-preserve-sections", action="store_true", help="Allow chunks to cross section boundaries")
    args = parser.parse_args()

    config = ChunkingConfig(
        target_chunk_size=args.target_size,
        max_chunk_size=args.max_size,
        min_chunk_size=args.min_size,
        chunk_overlap=args.overlap,
        tokenizer_name=args.tokenizer,
        preserve_section_boundaries=not args.no_preserve_sections,
        input_dir=args.input_dir,
        output_dir=args.output_dir
    )

    run_chunking_pipeline(config=config, verbose=True)


if __name__ == "__main__":
    main()
