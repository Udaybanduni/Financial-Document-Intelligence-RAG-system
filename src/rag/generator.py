"""
Answer Generation & Grounding Validation Module for Financial RAG (Stage 5)
===========================================================================
Orchestrates:
  EvidencePack → Formatted Grounding Prompt → LLM Generation → Grounding Validation
"""

import re
import logging
from typing import Optional, List, Dict, Any

try:
    from rag.evidence import EvidencePack
    from rag.prompts import SYSTEM_PROMPT, build_rag_prompt
    from rag.llm_client import BaseLLMClient, HeuristicExtractorClient
except ImportError:
    from src.rag.evidence import EvidencePack
    from src.rag.prompts import SYSTEM_PROMPT, build_rag_prompt
    from src.rag.llm_client import BaseLLMClient, HeuristicExtractorClient

logger = logging.getLogger(__name__)


class FinancialAnswerGenerator:
    """
    Generates grounded answers from an EvidencePack using an LLM backend.
    """

    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.llm_client = llm_client or HeuristicExtractorClient()

    def generate_answer(
        self,
        evidence_pack: EvidencePack,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generates an evidence-grounded answer.
        """
        if not evidence_pack.has_evidence:
            return "I couldn't find sufficient evidence in the indexed documents to answer this reliably."

        sys_prompt = system_prompt or SYSTEM_PROMPT
        context_str = evidence_pack.format_context_for_prompt()
        intent = evidence_pack.parsed_query.get("intent", "general_qa")

        user_prompt = build_rag_prompt(
            query=evidence_pack.query,
            formatted_context=context_str,
            intent_hint=intent
        )

        raw_answer = self.llm_client.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt
        )

        return raw_answer.strip()
