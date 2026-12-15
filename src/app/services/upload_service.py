"""
Upload Service for User Document Support
=========================================
Financial Document Intelligence & Analysis System

Connects the Streamlit UI to isolated user document ingestion, single-pass
BGE embedding generation, isolated FAISS + BM25 indexing, and the Stage 5
evidence-grounded Financial QA Engine.

Guarantees:
- Strict Data Isolation: Uploaded documents live in session-isolated directories
  and indexes. Zero cross-document leakage or pollution into the 36-document corpus.
- Performance: Embeddings and vector stores are created once during processing,
  then cached in session memory. Subsequent queries reuse the active index.
- Evidence Grounding: Generates structured answers with citations, verifiable
  evidence items, deterministic calculations, and post-generation grounding audits.
"""

import os
import sys
import shutil
import logging
import uuid
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Union, List, BinaryIO, Callable

# Add src and repo root to sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_src_dir = os.path.join(_repo_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if _repo_root not in sys.path:
    sys.path.insert(1, _repo_root)

try:
    from ingestion.user_document_ingestion import (
        UserDocumentIngestion,
        UploadedDocumentMetadata,
        PDFValidationResult
    )
    from embeddings.config import EmbeddingConfig
    from embeddings.embedder import FinancialEmbedder
    from embeddings.vector_store import FAISSVectorStore
    from embeddings.search import SemanticSearchEngine
    from retrieval.bm25_retriever import BM25Retriever
    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.reranker import FinancialReranker
    from rag.retriever import FinancialRAGRetriever, RAGRetrieverConfig
    from rag.qa_engine import FinancialQAEngine, FinancialQAResponse
    from rag.query_processor import FinancialQueryProcessor, ParsedQuery
    from rag.metadata_filter import MetadataFilterManager, RetrievalFilters
    from rag.evidence import EvidencePack
    from rag.abstention import AbstentionGuard, AbstentionDecision, STANDARD_ABSTENTION_MESSAGE
except ImportError:
    from src.ingestion.user_document_ingestion import (
        UserDocumentIngestion,
        UploadedDocumentMetadata,
        PDFValidationResult
    )
    from src.embeddings.config import EmbeddingConfig
    from src.embeddings.embedder import FinancialEmbedder
    from src.embeddings.vector_store import FAISSVectorStore
    from src.embeddings.search import SemanticSearchEngine
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import FinancialReranker
    from src.rag.retriever import FinancialRAGRetriever, RAGRetrieverConfig
    from src.rag.qa_engine import FinancialQAEngine, FinancialQAResponse
    from src.rag.query_processor import FinancialQueryProcessor, ParsedQuery
    from src.rag.metadata_filter import MetadataFilterManager, RetrievalFilters
    from src.rag.evidence import EvidencePack
    from src.rag.abstention import AbstentionGuard, AbstentionDecision, STANDARD_ABSTENTION_MESSAGE

logger = logging.getLogger(__name__)


@dataclass
class UploadProcessResult:
    """Result of processing an uploaded user document."""
    success: bool
    message: str
    metadata: Optional[UploadedDocumentMetadata] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "metadata": self.metadata.to_dict() if self.metadata else None,
            "error": self.error
        }


class UploadedAbstentionGuard(AbstentionGuard):
    """
    Abstention guard customized for isolated user-uploaded documents.
    Does not restrict queries to the frozen 11-company catalog, while still
    strictly enforcing evidence presence, relevance thresholds, and non-hallucination.
    """

    def check(self, pack: EvidencePack, parsed_query: Optional[ParsedQuery] = None) -> AbstentionDecision:
        filters_dict = pack.filters or {}
        fallback_used = pack.fallback_used

        # 1. Zero evidence chunks
        if not pack.has_evidence or pack.evidence_count == 0:
            return AbstentionDecision(
                should_abstain=True,
                reason="No relevant evidence chunks were retrieved from the uploaded document.",
                evidence_count=0,
                max_relevance_score=None,
                filters_applied=filters_dict,
                fallback_used=fallback_used
            )

        # 2. Relevance Score Quality Floor
        if pack.max_rerank_score is not None and pack.max_rerank_score < self.min_rerank_score:
            return AbstentionDecision(
                should_abstain=True,
                reason=f"Top candidate relevance score ({pack.max_rerank_score}) fell below confidence threshold ({self.min_rerank_score}).",
                evidence_count=pack.evidence_count,
                max_relevance_score=pack.max_rerank_score,
                filters_applied=filters_dict,
                fallback_used=fallback_used
            )

        return AbstentionDecision(
            should_abstain=False,
            reason=None,
            evidence_count=pack.evidence_count,
            max_relevance_score=pack.max_rerank_score,
            filters_applied=filters_dict,
            fallback_used=fallback_used
        )


class UploadedRAGRetriever(FinancialRAGRetriever):
    """
    Retriever tailored for isolated single-document querying.
    Maintains full hybrid dense + BM25 + CrossEncoder reranker pipeline while
    ensuring company filtering does not inadvertently drop the uploaded document's chunks.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: FinancialReranker,
        doc_metadata: UploadedDocumentMetadata,
        query_processor: Optional[FinancialQueryProcessor] = None,
        config: Optional[RAGRetrieverConfig] = None
    ):
        super().__init__(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            query_processor=query_processor or FinancialQueryProcessor(),
            config=config or RAGRetrieverConfig()
        )
        self.doc_metadata = doc_metadata

    def retrieve(
        self,
        query: Union[str, ParsedQuery]
    ) -> tuple[List[Dict[str, Any]], RetrievalFilters, ParsedQuery]:
        if isinstance(query, str):
            parsed = self.query_processor.parse(query)
        else:
            parsed = query

        if not parsed.raw_query or not parsed.raw_query.strip():
            return [], RetrievalFilters(), parsed

        initial_filters = MetadataFilterManager.build_filters(parsed)

        # In Upload Mode, all indexed chunks belong solely to this uploaded document.
        # If the query mentions a company alias, only filter if it matches the detected company;
        # otherwise, avoid filtering out the uploaded document's chunks.
        if self.doc_metadata.company:
            if initial_filters.company_filter and initial_filters.company_filter.lower() != self.doc_metadata.company.lower():
                initial_filters.company_filter = None
        else:
            initial_filters.company_filter = None

        def retrieval_wrapper(query: str, filter_company=None, filter_year=None, filter_section=None):
            if not self.hybrid_retriever:
                return []
            return self.hybrid_retriever.retrieve(
                query=query,
                k=self.config.dense_top_k,
                filter_company=filter_company,
                filter_section=filter_section,
                filter_year=filter_year
            )

        raw_candidates, active_filters = MetadataFilterManager.execute_with_fallback(
            retrieval_fn=retrieval_wrapper,
            query=parsed.raw_query,
            initial_filters=initial_filters,
            min_results=self.config.min_fallback_results
        )

        if not raw_candidates:
            return [], active_filters, parsed

        final_candidates = self.reranker.rerank(
            query=parsed.raw_query,
            candidates=raw_candidates,
            top_n=self.config.rerank_top_n,
            top_k=self.config.final_evidence_count
        )

        return final_candidates, active_filters, parsed


class UploadService:
    """
    Central service orchestrating user-uploaded document lifecycle:
    - Validation and ingestion
    - Single-pass dense embeddings & isolated FAISS vector store
    - Lexical BM25 index on uploaded chunks
    - Cached session QA engines
    - Evidence-grounded query execution
    - Safe session cleanup
    """

    _instance: Optional["UploadService"] = None

    def __init__(
        self,
        embedder: Optional[FinancialEmbedder] = None,
        reranker: Optional[FinancialReranker] = None,
        base_upload_dir: Optional[str] = None
    ):
        self._embedder = embedder
        self._reranker = reranker
        self.base_upload_dir = base_upload_dir or os.path.join(_repo_root, "data", "user_uploads")
        self.ingestion_pipeline = UserDocumentIngestion()

        # In-memory registry: session_id -> { "metadata": UploadedDocumentMetadata, "qa_engine": FinancialQAEngine }
        self._session_engines: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def get_instance(cls) -> "UploadService":
        """Singleton accessor, cached via st.cache_resource in Streamlit."""
        if _streamlit_cached_upload_service is not None:
            try:
                return _streamlit_cached_upload_service()
            except Exception:
                pass
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def embedder(self) -> FinancialEmbedder:
        """Lazy-loaded shared FinancialEmbedder."""
        if self._embedder is None:
            self._embedder = FinancialEmbedder(EmbeddingConfig())
        return self._embedder

    @property
    def reranker(self) -> FinancialReranker:
        """Lazy-loaded shared FinancialReranker."""
        if self._reranker is None:
            self._reranker = FinancialReranker()
        return self._reranker

    def validate_file(
        self,
        file_input: Union[bytes, BinaryIO, str, Path],
        filename: str
    ) -> PDFValidationResult:
        """Performs pre-processing validation on an uploaded PDF."""
        if hasattr(file_input, "read"):
            data = file_input.read()
            if hasattr(file_input, "seek"):
                file_input.seek(0)
            res, _ = self.ingestion_pipeline.validate_pdf(data, filename)
            return res
        else:
            res, _ = self.ingestion_pipeline.validate_pdf(file_input, filename)
            return res

    def load_existing_session(self, session_id: str) -> Optional[UploadedDocumentMetadata]:
        """
        Loads an existing session from disk into memory if available.
        Avoids re-extracting and re-embedding if session files already exist.
        """
        if session_id in self._session_engines:
            return self._session_engines[session_id]["metadata"]

        session_dir = os.path.join(self.base_upload_dir, session_id)
        info_path = os.path.join(session_dir, "document_info.json")
        vector_store_dir = os.path.join(session_dir, "vector_store")
        index_file = os.path.join(vector_store_dir, "index.faiss")

        if not (os.path.exists(info_path) and os.path.exists(index_file)):
            return None

        try:
            with open(info_path, "r", encoding="utf-8") as f:
                info_dict = json.load(f)
            meta = UploadedDocumentMetadata.from_dict(info_dict)

            vector_store = FAISSVectorStore.load(vector_store_dir)
            bm25_retriever = BM25Retriever(corpus_path=meta.chunks_file)

            dense_engine = SemanticSearchEngine(
                vector_store=vector_store,
                embedder=self.embedder,
                config=vector_store.config
            )
            hybrid_retriever = HybridRetriever(
                dense_engine=dense_engine,
                bm25_retriever=bm25_retriever,
                default_alpha=0.5
            )
            uploaded_retriever = UploadedRAGRetriever(
                hybrid_retriever=hybrid_retriever,
                reranker=self.reranker,
                doc_metadata=meta
            )
            abstention_guard = UploadedAbstentionGuard(min_rerank_score=-4.0)
            qa_engine = FinancialQAEngine(
                retriever=uploaded_retriever,
                abstention_guard=abstention_guard
            )

            self._session_engines[session_id] = {
                "metadata": meta,
                "qa_engine": qa_engine,
                "vector_store": vector_store,
                "bm25_retriever": bm25_retriever
            }
            return meta
        except Exception as e:
            logger.warning(f"Could not restore session {session_id} from disk: {e}")
            return None

    def get_most_recent_session(self) -> Optional[UploadedDocumentMetadata]:
        """
        Finds the most recently created valid session directory in base_upload_dir
        and loads it into memory.
        """
        if not os.path.exists(self.base_upload_dir):
            return None

        candidates = []
        try:
            for item in os.listdir(self.base_upload_dir):
                dir_path = os.path.join(self.base_upload_dir, item)
                if os.path.isdir(dir_path):
                    info_path = os.path.join(dir_path, "document_info.json")
                    idx_path = os.path.join(dir_path, "vector_store", "index.faiss")
                    if os.path.exists(info_path) and os.path.exists(idx_path):
                        mtime = os.path.getmtime(info_path)
                        candidates.append((mtime, item))
        except Exception as e:
            logger.warning(f"Error scanning for existing sessions: {e}")
            return None

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        latest_session_id = candidates[0][1]
        return self.load_existing_session(latest_session_id)

    def process_uploaded_file(
        self,
        file_input: Union[bytes, BinaryIO, str, Path],
        filename: str,
        session_id: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> UploadProcessResult:
        """
        Ingests, embeds, indexes, and prepares an uploaded document for querying.
        All data is written strictly to an isolated session directory.
        """
        session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"

        # Extract file bytes if a file-like object was provided
        if hasattr(file_input, "read"):
            data = file_input.read()
            if hasattr(file_input, "seek"):
                file_input.seek(0)
        else:
            data = file_input

        try:
            # 1. Ingest document (validation, text extraction, section detection, structure chunking)
            meta, chunks = self.ingestion_pipeline.ingest_pdf(
                file_input=data,
                filename=filename,
                session_id=session_id,
                base_upload_dir=self.base_upload_dir,
                progress_callback=progress_callback
            )

            # 2. Generate BGE embeddings for chunks
            chunk_texts = [c.text for c in chunks]
            total_chunks = len(chunk_texts)
            batch_size = 64

            if progress_callback and total_chunks > 0:
                all_vectors = []
                for i in range(0, total_chunks, batch_size):
                    batch = chunk_texts[i : i + batch_size]
                    batch_vecs = self.embedder.encode_texts(batch, show_progress=False)
                    all_vectors.append(batch_vecs)
                    done = min(i + len(batch), total_chunks)
                    pct = 0.45 + 0.45 * (done / total_chunks)
                    progress_callback(pct, f"Generating BGE embeddings: {done}/{total_chunks} chunks ({int(done / total_chunks * 100)}%)...")
                vectors = np.vstack(all_vectors) if all_vectors else np.empty((0, self.embedder.config.embedding_dimension), dtype=np.float32)
            else:
                vectors = self.embedder.encode_texts(chunk_texts, show_progress=False)

            # 3. Build session-isolated FAISS vector store
            if progress_callback:
                progress_callback(0.92, "Building session-isolated FAISS vector store...")
            vector_store = FAISSVectorStore(config=EmbeddingConfig())
            vector_store.add(vectors, [c.to_dict() for c in chunks])
            vector_store.save(meta.vector_store_dir)

            # 4. Build session-isolated BM25 retriever
            if progress_callback:
                progress_callback(0.96, "Building lexical BM25 index on document chunks...")
            bm25_retriever = BM25Retriever(corpus_path=meta.chunks_file)

            # 5. Assemble hybrid retrieval engine
            dense_engine = SemanticSearchEngine(
                vector_store=vector_store,
                embedder=self.embedder,
                config=vector_store.config
            )
            hybrid_retriever = HybridRetriever(
                dense_engine=dense_engine,
                bm25_retriever=bm25_retriever,
                default_alpha=0.5
            )

            # 6. Assemble isolated RAG retriever and QA engine
            uploaded_retriever = UploadedRAGRetriever(
                hybrid_retriever=hybrid_retriever,
                reranker=self.reranker,
                doc_metadata=meta
            )
            abstention_guard = UploadedAbstentionGuard(min_rerank_score=-4.0)

            qa_engine = FinancialQAEngine(
                retriever=uploaded_retriever,
                abstention_guard=abstention_guard
            )

            # 7. Register in session memory cache
            self._session_engines[session_id] = {
                "metadata": meta,
                "qa_engine": qa_engine,
                "vector_store": vector_store,
                "bm25_retriever": bm25_retriever
            }

            if progress_callback:
                progress_callback(1.0, f"Indexing complete! {len(chunks)} chunks ready for queries.")

            return UploadProcessResult(
                success=True,
                message=f"Document '{filename}' successfully ingested and indexed ({meta.page_count} pages, {meta.chunk_count} chunks).",
                metadata=meta
            )

        except Exception as e:
            logger.exception(f"Error processing uploaded document '{filename}': {e}")
            return UploadProcessResult(
                success=False,
                message="Processing failed.",
                error=str(e)
            )

    def query_uploaded_document(
        self,
        query_text: str,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Executes an evidence-grounded question against the session's uploaded document.
        """
        if not query_text or not query_text.strip():
            return {
                "query": query_text or "",
                "answer": "Please enter a question to query your uploaded document.",
                "abstained": True,
                "abstention_reason": "Empty query entered.",
                "citations": [],
                "evidence": []
            }

        session_entry = self._session_engines.get(session_id)
        if not session_entry:
            return {
                "query": query_text,
                "answer": "No active document found for this session. Please upload and process a document first.",
                "abstained": True,
                "abstention_reason": "No document indexed in current session.",
                "citations": [],
                "evidence": []
            }

        qa_engine: FinancialQAEngine = session_entry["qa_engine"]
        response: FinancialQAResponse = qa_engine.answer_query(query_text)
        return response.to_dict()

    def get_active_document(self, session_id: str) -> Optional[UploadedDocumentMetadata]:
        """Returns metadata for the session's active uploaded document if available."""
        entry = self._session_engines.get(session_id)
        if entry:
            return entry.get("metadata")
        return None

    def clear_uploaded_document(self, session_id: str) -> None:
        """
        Safely clears session engine cache and cleans up temporary disk artifacts.
        """
        entry = self._session_engines.pop(session_id, None)
        session_dir = os.path.join(self.base_upload_dir, session_id)
        if os.path.exists(session_dir):
            try:
                shutil.rmtree(session_dir)
            except Exception as e:
                logger.warning(f"Could not remove session upload directory {session_dir}: {e}")


def _load_upload_service() -> UploadService:
    return UploadService()


try:
    import streamlit as _st
    if hasattr(_st, "cache_resource"):
        _streamlit_cached_upload_service = _st.cache_resource(
            show_spinner="Initializing Document Upload Service & Neural Models..."
        )(_load_upload_service)
    else:
        _streamlit_cached_upload_service = None
except Exception:
    _streamlit_cached_upload_service = None
