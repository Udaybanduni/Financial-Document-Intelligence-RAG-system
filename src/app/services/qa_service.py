"""
QA & Document Query Service (Stage 10 - Phase 2)
=================================================
Service boundary encapsulating Stage 5 FinancialQAEngine.
Connects the Streamlit UI to the frozen RAG, hybrid retriever, and grounding validator.
"""

import logging
from typing import Dict, Any, Optional, Union

try:
    from rag.qa_engine import FinancialQAEngine, FinancialQAResponse
except ImportError:
    from src.rag.qa_engine import FinancialQAEngine, FinancialQAResponse

logger = logging.getLogger(__name__)

# Module-level engine singleton for non-Streamlit environments (e.g. tests)
_global_engine_instance: Optional[FinancialQAEngine] = None


def _load_qa_engine(
    vector_store_dir: str,
    corpus_path: str,
    reranker_model: str
) -> FinancialQAEngine:
    return FinancialQAEngine.load(
        vector_store_dir=vector_store_dir,
        corpus_path=corpus_path,
        reranker_model=reranker_model
    )


try:
    import streamlit as _st
    if hasattr(_st, "cache_resource"):
        _streamlit_cached_qa_engine = _st.cache_resource(
            show_spinner="Initializing Financial QA Engine & Neural Models..."
        )(_load_qa_engine)
    else:
        _streamlit_cached_qa_engine = None
except Exception:
    _streamlit_cached_qa_engine = None


def get_cached_qa_engine(
    vector_store_dir: str = "data/vector_store",
    corpus_path: str = "data/chunks/all_chunks.jsonl",
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
) -> FinancialQAEngine:
    """
    Loads or retrieves the singleton FinancialQAEngine.
    Uses st.cache_resource if running under active Streamlit context.
    """
    global _global_engine_instance

    if _streamlit_cached_qa_engine is not None:
        try:
            return _streamlit_cached_qa_engine(
                vector_store_dir=vector_store_dir,
                corpus_path=corpus_path,
                reranker_model=reranker_model
            )
        except Exception:
            pass

    if _global_engine_instance is None:
        _global_engine_instance = _load_qa_engine(
            vector_store_dir=vector_store_dir,
            corpus_path=corpus_path,
            reranker_model=reranker_model
        )
    return _global_engine_instance


class QAService:
    """
    Facade managing RAG query execution, caching, and response structuring for the UI.
    Consumes the frozen Stage 5 FinancialQAEngine without reimplementing retrieval or calculations.
    """

    def __init__(self, qa_engine: Optional[FinancialQAEngine] = None):
        self._engine = qa_engine

    @property
    def qa_engine(self) -> FinancialQAEngine:
        """Returns the active QA engine (injected or cached singleton)."""
        if self._engine is not None:
            return self._engine
        return get_cached_qa_engine()

    def query(
        self,
        query_text: str,
        company_filter: Optional[str] = None,
        year_filter: Optional[Union[int, str]] = None
    ) -> Dict[str, Any]:
        """
        Executes an end-to-end evidence-grounded question through the Stage 5 QA Engine.

        Args:
            query_text: Natural language financial question.
            company_filter: Optional company filter (e.g., 'Apple' or 'All Companies').
            year_filter: Optional year filter (e.g., 2024 or 'All Years').

        Returns:
            Structured dictionary matching FinancialQAResponse schema.
        """
        if not query_text or not query_text.strip():
            return {
                "query": query_text or "",
                "user_query": query_text or "",
                "effective_query": "",
                "answer": "Please enter a valid financial question.",
                "abstained": True,
                "abstention_reason": "Empty question entered.",
                "citations": [],
                "evidence": [],
                "calculation": None,
                "filters_applied": {},
                "retrieval_metadata": {}
            }

        cleaned_query = query_text.strip()
        effective_query = cleaned_query

        # Apply UI company filter if not already explicitly present in query text
        if company_filter and company_filter != "All Companies":
            if company_filter.lower() not in effective_query.lower():
                effective_query = f"{company_filter}: {effective_query}"

        # Apply UI year filter if not already explicitly present in query text
        if year_filter and str(year_filter) != "All Years":
            y_str = str(year_filter)
            if y_str not in effective_query:
                effective_query = f"{effective_query} in {y_str}"

        try:
            # Call the authoritative Stage 5 public interface: answer_query()
            resp: FinancialQAResponse = self.qa_engine.answer_query(effective_query)
            data = resp.to_dict()
            data["user_query"] = cleaned_query
            data["effective_query"] = effective_query
            return data
        except Exception as e:
            logger.error(f"Error in QAService: {e}")
            return {
                "query": cleaned_query,
                "user_query": cleaned_query,
                "effective_query": effective_query,
                "answer": f"System encountered an error processing query: {str(e)}",
                "abstained": True,
                "abstention_reason": f"Execution exception: {str(e)}",
                "citations": [],
                "evidence": [],
                "calculation": None,
                "filters_applied": {},
                "retrieval_metadata": {"error": str(e)}
            }
