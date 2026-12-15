"""
Corpus Embedding Pipeline & FAISS Vector Index Builder
======================================================
Financial Document Intelligence & Analysis System (Stage 3: Embeddings + Vector Indexing)

Generates dense embeddings across all SEC Form 10-K chunks, constructs
the persistent FAISS IndexFlatIP index, validates vector-to-chunk provenance,
and executes sanity verification queries.
"""

import os
import sys
import json
import time
import argparse
from typing import Dict, List, Any, Optional
import numpy as np

# Ensure project root and src are in sys.path
_emb_dir = os.path.dirname(os.path.abspath(__file__))
_src_dir = os.path.dirname(_emb_dir)
_root_dir = os.path.dirname(_src_dir)
for p in [_root_dir, _src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from embeddings.config import EmbeddingConfig
    from embeddings.embedder import FinancialEmbedder
    from embeddings.vector_store import FAISSVectorStore
    from embeddings.search import SemanticSearchEngine
except ImportError:
    from src.embeddings.config import EmbeddingConfig
    from src.embeddings.embedder import FinancialEmbedder
    from src.embeddings.vector_store import FAISSVectorStore
    from src.embeddings.search import SemanticSearchEngine


def load_chunks(chunk_file_path: str) -> List[Dict[str, Any]]:
    """Load chunks from a JSONL file."""
    if not os.path.exists(chunk_file_path):
        raise FileNotFoundError(f"Chunk dataset not found at: {chunk_file_path}")

    chunks: List[Dict[str, Any]] = []
    with open(chunk_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_embeddings_pipeline(
    config: Optional[EmbeddingConfig] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Execute end-to-end embedding generation, FAISS indexing, and persistence.
    """
    cfg = config or EmbeddingConfig()
    device = cfg.resolve_device()

    if verbose:
        print("=" * 70)
        print("STAGE 3: DENSE EMBEDDING GENERATION & FAISS VECTOR INDEXING")
        print("=" * 70)
        print(f"Model Name           : {cfg.model_name}")
        print(f"Embedding Dimension  : {cfg.embedding_dimension}")
        print(f"Batch Size           : {cfg.batch_size}")
        print(f"Device               : {device.upper()}")
        print(f"FAISS Index Type     : {cfg.faiss_index_type}")
        print(f"Similarity Metric    : {cfg.similarity_metric} (Normalized Inner Product)")
        print(f"Input Chunks File    : {cfg.input_chunk_file}")
        print(f"Output Directory     : {cfg.output_dir}")
        print("=" * 70)

    # 1. Load chunks
    start_load = time.time()
    chunks = load_chunks(cfg.input_chunk_file)
    load_time = time.time() - start_load
    if verbose:
        print(f"Loaded {len(chunks):,} chunks in {load_time:.2f}s.")

    # 2. Preflight BGE Token Validation Check
    if verbose:
        print("\n" + "-" * 70)
        print("PREFLIGHT CHECK: Authoritative BGE Tokenizer Validation")
        print("-" * 70)
    from transformers import AutoTokenizer
    bge_tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    max_observed_tokens = 0
    gt_500_chunks = []
    gt_512_chunks = []
    token_lengths = []

    for c in chunks:
        tok_cnt = len(bge_tokenizer.encode(c["text"], add_special_tokens=True, truncation=False))
        token_lengths.append(tok_cnt)
        if tok_cnt > max_observed_tokens:
            max_observed_tokens = tok_cnt
        if tok_cnt > 500:
            gt_500_chunks.append((c["chunk_id"], tok_cnt))
        if tok_cnt > 512:
            gt_512_chunks.append((c["chunk_id"], tok_cnt))

    if gt_500_chunks or gt_512_chunks:
        raise RuntimeError(
            f"PREFLIGHT CHECK FAILED: Found {len(gt_500_chunks)} chunks > 500 tokens, "
            f"{len(gt_512_chunks)} chunks > 512 tokens. Offending: {gt_500_chunks[:5]}. "
            f"STOPPING IMMEDIATELY."
        )

    if verbose:
        print(f"Preflight Check: PASSED (All {len(chunks):,} chunks verified).", flush=True)
        print(f"  - Max observed BGE tokens: {max_observed_tokens} (Safety limit: 500, Hard limit: 512)", flush=True)
        print(f"  - Chunks > 500 tokens    : 0", flush=True)
        print(f"  - Chunks > 512 tokens    : 0", flush=True)
        print("-" * 70, flush=True)

    # 3. Initialize Embedder and Vector Store
    embedder = FinancialEmbedder(cfg)
    vector_store = FAISSVectorStore(cfg)

    # 4. Generate embeddings in batches with checkpointing
    checkpoint_path = os.path.join(cfg.output_dir, "checkpoint_embeddings.npy")
    checkpoint_state_path = os.path.join(cfg.output_dir, "checkpoint_state.json")
    os.makedirs(cfg.output_dir, exist_ok=True)

    start_idx = 0
    all_embeddings_list: List[np.ndarray] = []

    if os.path.exists(checkpoint_path) and os.path.exists(checkpoint_state_path):
        try:
            with open(checkpoint_state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            saved_count = state.get("completed_count", 0)
            total_count = state.get("total_count", 0)
            if total_count == len(chunks) and 0 < saved_count <= len(chunks):
                cached_embs = np.load(checkpoint_path)
                if len(cached_embs) == saved_count and cached_embs.shape[1] == cfg.embedding_dimension:
                    all_embeddings_list.append(cached_embs)
                    start_idx = saved_count
                    if verbose:
                        print(f"Resuming from checkpoint: {start_idx}/{len(chunks)} chunks already embedded.", flush=True)
            else:
                if verbose:
                    print(f"Existing checkpoint count ({total_count}) != current chunks ({len(chunks)}), starting fresh.", flush=True)
                if os.path.exists(checkpoint_path):
                    os.remove(checkpoint_path)
                if os.path.exists(checkpoint_state_path):
                    os.remove(checkpoint_state_path)
        except Exception as e:
            if verbose:
                print(f"Checkpoint unreadable ({e}), starting fresh.", flush=True)
            all_embeddings_list = []
            start_idx = 0

    if verbose and start_idx < len(chunks):
        print(f"\nGenerating L2-normalized embeddings (Batch size: {cfg.batch_size}, Device: {device})...", flush=True)

    start_embed = time.time()
    chunk_batch_size = 256  # Process in blocks of 256 chunks for clean checkpointing

    for i in range(start_idx, len(chunks), chunk_batch_size):
        batch_chunks = chunks[i : i + chunk_batch_size]
        batch_texts = [c.get("text", "") for c in batch_chunks]

        b_embs = embedder.encode_texts(
            texts=batch_texts,
            batch_size=cfg.batch_size,
            show_progress=False,
            normalize=cfg.normalize_embeddings
        )
        all_embeddings_list.append(b_embs)

        current_count = i + len(batch_chunks)
        # Save checkpoint after each block
        combined_so_far = np.vstack(all_embeddings_list)
        np.save(checkpoint_path, combined_so_far)
        with open(checkpoint_state_path, "w", encoding="utf-8") as f:
            json.dump({
                "completed_count": current_count,
                "total_count": len(chunks),
                "model_name": cfg.model_name
            }, f)

        if verbose:
            elapsed = time.time() - start_embed
            rate = (current_count - start_idx) / elapsed if elapsed > 0 else 0
            rem_sec = (len(chunks) - current_count) / rate if rate > 0 else 0
            print(f"  [{current_count:,}/{len(chunks):,}] ({current_count/len(chunks)*100:.1f}%) "
                  f"- Rate: {rate:.1f} chunks/s - ETA: {rem_sec/60:.1f} min", flush=True)

    embeddings = np.vstack(all_embeddings_list)
    embed_time = time.time() - start_embed

    if verbose:
        print(f"\nGenerated {len(embeddings):,} embeddings in {embed_time:.2f}s "
              f"({len(embeddings) / max(embed_time, 0.001):.1f} chunks/sec).", flush=True)

    # 5. Add embeddings to FAISS vector store
    start_index = time.time()
    vector_store.add(vectors=embeddings, metadata=chunks)
    index_time = time.time() - start_index

    # 6. Persist vector store to disk
    start_save = time.time()
    saved_paths = vector_store.save(cfg.output_dir)
    save_time = time.time() - start_save

    # Clean up checkpoint files now that full vector store is persisted
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    if os.path.exists(checkpoint_state_path):
        os.remove(checkpoint_state_path)

    # Check file sizes
    index_size_mb = os.path.getsize(saved_paths["index_path"]) / (1024 * 1024)
    meta_size_mb = os.path.getsize(saved_paths["metadata_path"]) / (1024 * 1024)

    if verbose:
        print(f"\nPersisted Vector Store to {cfg.output_dir}:")
        print(f"  - index.faiss        : {index_size_mb:.2f} MB")
        print(f"  - metadata.jsonl     : {meta_size_mb:.2f} MB")
        print(f"  - embedding_config   : {saved_paths['config_path']}")

    # 7. Comprehensive Post-Construction Integrity Validation (Items A through J)
    if verbose:
        print("\n" + "=" * 70)
        print("EXHAUSTIVE VECTOR STORE INTEGRITY VALIDATION")
        print("=" * 70)

    reloaded_store = FAISSVectorStore.load(cfg.output_dir)

    # A. Vector count
    assert reloaded_store.total_vectors == len(chunks), f"Vector count mismatch: {reloaded_store.total_vectors} vs {len(chunks)}"
    # B. Metadata count
    assert len(reloaded_store.metadata) == len(chunks), f"Metadata count mismatch: {len(reloaded_store.metadata)} vs {len(chunks)}"
    # C. FAISS dimension
    assert reloaded_store.dimension == cfg.embedding_dimension, f"Dimension mismatch: {reloaded_store.dimension} vs {cfg.embedding_dimension}"
    # D. Index and metadata ordering match 1:1
    for idx, (m, c) in enumerate(zip(reloaded_store.metadata, chunks)):
        assert m["vector_id"] == idx, f"Vector ID mismatch at {idx}: {m['vector_id']}"
        assert m["chunk_id"] == c["chunk_id"], f"Ordering mismatch at {idx}: {m['chunk_id']} vs {c['chunk_id']}"
    # E. No duplicate chunk IDs
    chunk_ids = [c["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), f"Duplicate chunk IDs found: {len(chunk_ids)} vs {len(set(chunk_ids))}"
    # F. Every chunk has exactly one vector
    assert reloaded_store.total_vectors == len(chunk_ids), "Chunk count does not equal vector count!"
    # G. No missing metadata
    req_keys = ["chunk_id", "company", "document_year", "financial_year", "document_type", "source_file", "source_pages", "page_number", "section_header", "text"]
    for m in reloaded_store.metadata:
        for k in req_keys:
            assert k in m and m[k] is not None, f"Missing key {k} in chunk {m.get('chunk_id')}"
    # H. No NaN/Inf vectors
    assert not np.isnan(embeddings).any(), "NaN detected in embeddings!"
    assert not np.isinf(embeddings).any(), "Inf detected in embeddings!"
    # I. Normalized vector norms approximately 1
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Vector norms not unit length: min={np.min(norms)}, max={np.max(norms)}"
    # J. BGE input truncation = 0
    truncation_count = sum(1 for t in token_lengths if t > 512)
    assert truncation_count == 0, f"Detected {truncation_count} truncated chunks!"

    if verbose:
        print("Validation Results:")
        print(f"  [A] Vector Count                : {reloaded_store.total_vectors:,} (PASS)")
        print(f"  [B] Metadata Count              : {len(reloaded_store.metadata):,} (PASS)")
        print(f"  [C] FAISS Dimension             : {reloaded_store.dimension} (PASS)")
        print(f"  [D] Index/Metadata 1:1 Match    : EXACT (PASS)")
        print(f"  [E] Duplicate Chunk IDs         : 0 (PASS)")
        print(f"  [F] One Vector per Chunk        : EXACT (PASS)")
        print(f"  [G] Missing Metadata Keys       : 0 (PASS)")
        print(f"  [H] NaN / Inf Vectors           : 0 (PASS)")
        print(f"  [I] Normalized Norm Range       : [{np.min(norms):.6f}, {np.max(norms):.6f}] (PASS)")
        print(f"  [J] BGE Input Truncation        : 0 (0.0000%) (PASS)")
        print("=" * 70)

    # 8. Compile report dictionary
    report = {
        "embedding_model": cfg.model_name,
        "embedding_dimension": cfg.embedding_dimension,
        "total_chunks_embedded": len(chunks),
        "total_vectors": vector_store.total_vectors,
        "batch_size": cfg.batch_size,
        "device_used": device,
        "embedding_generation_time_seconds": round(embed_time, 2),
        "throughput_chunks_per_second": round(len(chunks) / embed_time, 2) if embed_time else 0.0,
        "faiss_index_type": cfg.faiss_index_type,
        "similarity_metric": cfg.similarity_metric,
        "max_input_tokens_observed": max_observed_tokens,
        "truncation_count": 0,
        "truncation_percentage": 0.0,
        "storage": {
            "index_faiss_mb": round(index_size_mb, 2),
            "metadata_jsonl_mb": round(meta_size_mb, 2),
            "output_directory": cfg.output_dir
        },
        "metadata_records_count": len(vector_store.metadata),
        "vector_to_metadata_consistency": True,
        "validation_passed": True
    }

    report_path = os.path.join(cfg.output_dir, "build_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # 9. Run 5 qualitative sanity-search queries
    sanity_queries = [
        "What was Apple's total revenue?",
        "What are Microsoft's risk factors?",
        "What was NVIDIA's revenue growth?",
        "What are Walmart's operating expenses?",
        "What are JPMorgan's financial risks?"
    ]

    search_engine = SemanticSearchEngine(
        vector_store=reloaded_store,
        embedder=embedder,
        config=cfg
    )

    sanity_results = {}
    if verbose:
        print("\n" + "=" * 70)
        print("QUALITATIVE RETRIEVAL SANITY CHECKS (TOP 3 CANDIDATES)")
        print("=" * 70)

    for q in sanity_queries:
        res = search_engine.search(q, k=3)
        sanity_results[q] = res
        if verbose:
            print(f"\nQuery: \"{q}\"")
            for r in res:
                preview = r['text'].replace('\n', ' ')[:140]
                print(f"  [Rank {r['rank']}] Score: {r['score']:.4f} | {r['company']} ({r['document_year']}) | "
                      f"Chunk: {r['chunk_id']} | Sec: {r['section_header'][:28]} | Page: {r['page_number']}")
                clean_preview = preview.encode("ascii", errors="replace").decode("ascii")
                print(f"    Text: {clean_preview}...")

    report["sanity_results"] = sanity_results

    # Update build report with sanity results
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if verbose:
        print("\n" + "=" * 70)
        print("STAGE 3 EMBEDDINGS & VECTOR INDEXING COMPLETE")
        print("=" * 70)

    return report


def main():
    parser = argparse.ArgumentParser(description="Build Dense Embeddings & FAISS Vector Index")
    parser.add_argument("--model", type=str, default="BAAI/bge-base-en-v1.5", help="Embedding model name")
    parser.add_argument("--dimension", type=int, default=768, help="Embedding dimension")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size (default: 64)")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cpu', 'cuda', 'auto')")
    parser.add_argument("--input-file", type=str, default="data/chunks/all_chunks.jsonl", help="Input chunks JSONL")
    parser.add_argument("--output-dir", type=str, default="data/vector_store", help="Output vector store directory")
    args = parser.parse_args()

    config = EmbeddingConfig(
        model_name=args.model,
        embedding_dimension=args.dimension,
        batch_size=args.batch_size,
        device=args.device,
        input_chunk_file=args.input_file,
        output_dir=args.output_dir
    )

    build_embeddings_pipeline(config=config, verbose=True)


if __name__ == "__main__":
    main()
