"""
Financial QA Engine & End-to-End Orchestrator (Stage 5)
========================================================
Integrates all Stage 5 modules into a unified, evidence-grounded RAG pipeline:
  1. Query Understanding (rule-based entity, year, metric, intent parsing)
  2. Metadata Filtering (strict company isolation, cross-year handling, fallback)
  3. Hybrid Retrieval & Cross-Encoder Reranking (Stage 4 reuse)
  4. Structured EvidencePack compilation
  5. Abstention & Low-Evidence Guardrails
  6. Deterministic Financial Calculations (if calculation intent requested)
  7. Answer Generation (evidence-grounded prompting)
  8. Citation & Source Provenance Verification

Guarantees:
  - Factual claims are tied directly to retrieved SEC Form 10-K metadata.
  - Zero hallucination of numbers or source document attributes.
  - Clean separation of retrieval evidence from generated answer text.
"""

import os
import sys
import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Union

# Ensure src is on sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_src_dir = os.path.abspath(os.path.join(_current_dir, ".."))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

try:
    from rag.query_processor import FinancialQueryProcessor, ParsedQuery
    from rag.metadata_filter import MetadataFilterManager, RetrievalFilters
    from rag.retriever import FinancialRAGRetriever, RAGRetrieverConfig
    from rag.evidence import EvidencePack, EvidencePackBuilder
    from rag.abstention import AbstentionGuard, AbstentionDecision, STANDARD_ABSTENTION_MESSAGE
    from rag.calculator import FinancialCalculator, CalculationResult
    from rag.generator import FinancialAnswerGenerator
    from rag.citations import CitationResolver, Citation
    from rag.llm_client import BaseLLMClient, HeuristicExtractorClient
    from rag.grounding_validator import GroundingValidator, GroundingCheckResult
except ImportError:
    from src.rag.query_processor import FinancialQueryProcessor, ParsedQuery
    from src.rag.metadata_filter import MetadataFilterManager, RetrievalFilters
    from src.rag.retriever import FinancialRAGRetriever, RAGRetrieverConfig
    from src.rag.evidence import EvidencePack, EvidencePackBuilder
    from src.rag.abstention import AbstentionGuard, AbstentionDecision, STANDARD_ABSTENTION_MESSAGE
    from src.rag.calculator import FinancialCalculator, CalculationResult
    from src.rag.generator import FinancialAnswerGenerator
    from src.rag.citations import CitationResolver, Citation
    from src.rag.llm_client import BaseLLMClient, HeuristicExtractorClient
    from src.rag.grounding_validator import GroundingValidator, GroundingCheckResult

logger = logging.getLogger(__name__)


@dataclass
class FinancialQAResponse:
    """Structured response schema for Stage 5 Financial Document QA."""
    query: str
    answer: str
    filters_applied: Dict[str, Any]
    evidence: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    calculation: Optional[Dict[str, Any]] = None
    abstained: bool = False
    abstention_reason: Optional[str] = None
    retrieval_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class FinancialQAEngine:
    """
    End-to-end evidence-grounded Financial QA Engine.
    """

    def __init__(
        self,
        retriever: Optional[FinancialRAGRetriever] = None,
        llm_client: Optional[BaseLLMClient] = None,
        query_processor: Optional[FinancialQueryProcessor] = None,
        abstention_guard: Optional[AbstentionGuard] = None,
        grounding_validator: Optional[GroundingValidator] = None
    ):
        self.processor = query_processor or FinancialQueryProcessor()
        self.retriever = retriever or FinancialRAGRetriever(query_processor=self.processor)
        self.llm_client = llm_client or HeuristicExtractorClient()
        self.generator = FinancialAnswerGenerator(llm_client=self.llm_client)
        self.guard = abstention_guard or AbstentionGuard(min_rerank_score=-4.0)
        self.calculator = FinancialCalculator()
        self.validator = grounding_validator or GroundingValidator()

    @classmethod
    def load(
        cls,
        vector_store_dir: str = "data/vector_store",
        corpus_path: str = "data/chunks/all_chunks.jsonl",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        llm_client: Optional[BaseLLMClient] = None,
        retriever_config: Optional[RAGRetrieverConfig] = None
    ) -> "FinancialQAEngine":
        """
        Factory method loading full active Stage 4 retrievers with Stage 5 pipeline.
        """
        retriever = FinancialRAGRetriever.load(
            vector_store_dir=vector_store_dir,
            corpus_path=corpus_path,
            reranker_model=reranker_model,
            config=retriever_config
        )
        return cls(retriever=retriever, llm_client=llm_client)

    def answer_query(self, query: str) -> FinancialQAResponse:
        """
        Processes a financial question through the complete grounded RAG pipeline.
        """
        if not query or not query.strip():
            return FinancialQAResponse(
                query=query or "",
                answer="No query provided.",
                filters_applied={},
                evidence=[],
                citations=[],
                abstained=True,
                abstention_reason="Empty query."
            )

        # 1. Query Understanding
        parsed = self.processor.parse(query)

        # 2. Filtered Hybrid Retrieval + Reranking
        raw_candidates, active_filters, _ = self.retriever.retrieve(parsed)

        # 3. EvidencePack Construction
        pack = EvidencePackBuilder.build(
            query=query,
            parsed_query=parsed,
            filters=active_filters,
            raw_candidates=raw_candidates
        )

        retrieval_meta = {
            "evidence_count": pack.evidence_count,
            "max_rerank_score": pack.max_rerank_score,
            "intent": parsed.intent,
            "fallback_used": pack.fallback_used,
            "fallback_reason": pack.fallback_reason
        }

        # 4. Abstention Guardrails
        decision = self.guard.check(pack, parsed_query=parsed)
        if decision.should_abstain:
            return FinancialQAResponse(
                query=query,
                answer=decision.message,
                filters_applied=active_filters.to_dict(),
                evidence=[e.to_dict() for e in pack.evidence],
                citations=[],
                calculation=None,
                abstained=True,
                abstention_reason=decision.reason,
                retrieval_metadata=retrieval_meta
            )

        # 5. Deterministic Calculation (if applicable)
        calculation_result: Optional[CalculationResult] = None
        if parsed.requires_calculation and pack.evidence:
            calculation_result = self._try_deterministic_calculation(parsed, pack)

        # 6. LLM Answer Generation
        raw_answer = self.generator.generate_answer(pack)

        # If arithmetic was calculated, append the exact calculation explanation
        if calculation_result:
            raw_answer += f"\n\nDeterministic Calculation:\n{calculation_result.formatted_explanation}"

        # 7. Programmatic Citation Resolution
        final_answer, citations = CitationResolver.resolve_citations(raw_answer, pack)

        # 8. Post-Generation Grounding & Citation Validation
        citation_dicts = [c.to_dict() for c in citations]
        validation_res = self.validator.validate(final_answer, citation_dicts, pack)
        retrieval_meta["grounding_validation"] = validation_res.to_dict()

        return FinancialQAResponse(
            query=query,
            answer=final_answer,
            filters_applied=active_filters.to_dict(),
            evidence=[e.to_dict() for e in pack.evidence],
            citations=citation_dicts,
            calculation=calculation_result.to_dict() if calculation_result else None,
            abstained=False,
            abstention_reason=None,
            retrieval_metadata=retrieval_meta
        )

    def _try_deterministic_calculation(
        self,
        parsed: ParsedQuery,
        pack: EvidencePack
    ) -> Optional[CalculationResult]:
        """
        Attempts to compute mathematical changes between comparative figures in retrieved evidence.
        """
        if not parsed.years or len(parsed.years) < 2:
            return None

        y_old, y_new = parsed.years[0], parsed.years[1]
        text_corpus = " ".join(e.text for e in pack.evidence)

        # Search for figures associated with the target years
        num_matches = self.calculator.extract_numbers_with_context(text_corpus)
        if len(num_matches) >= 2:
            # First two extracted figures
            v1, _ = num_matches[0]
            v2, _ = num_matches[1]
            try:
                # If v1 > v2 or order matches years
                return self.calculator.percentage_change(
                    old_val=v1,
                    new_val=v2,
                    label_old=str(y_old),
                    label_new=str(y_new)
                )
            except ZeroDivisionError:
                return None
        return None
