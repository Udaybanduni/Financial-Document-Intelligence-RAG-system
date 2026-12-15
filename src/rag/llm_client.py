"""
LLM Client Interfaces for Financial RAG (Stage 5)
=================================================
Provides pluggable LLM generation backends:
  1. BaseLLMClient: Abstract interface
  2. MockLLMClient: Deterministic, offline client for unit testing
  3. HeuristicExtractorClient: Deterministic rule-based extractor answering without external API
  4. OpenAICompatibleLLMClient: Live client connecting to OpenAI, Groq, Ollama, vLLM
"""

import os
import re
import json
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


class BaseLLMClient(ABC):
    """Abstract interface for LLM text generation."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """Generate response text given system and user prompt strings."""
        pass


class MockLLMClient(BaseLLMClient):
    """
    Deterministic mock LLM client for testing without external API calls.
    Allows exact pre-mapped query responses or fallback templates.
    """

    def __init__(self, predefined_responses: Optional[Dict[str, str]] = None, default_response: Optional[str] = None):
        self.responses = predefined_responses or {}
        self.default_response = default_response or "Mock grounded financial answer [Evidence 1]."
        self.call_history: List[Dict[str, str]] = []

    def register_response(self, query_snippet: str, response: str):
        self.responses[query_snippet.lower()] = response

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        self.call_history.append({"system": system_prompt, "user": user_prompt})
        lower_user = user_prompt.lower()

        # Check registered snippets
        for snippet, resp in self.responses.items():
            if snippet in lower_user:
                return resp

        # Check if prompt states NO EVIDENCE
        if "NO EVIDENCE AVAILABLE IN INDEXED DOCUMENTS" in user_prompt:
            return "I couldn't find sufficient evidence in the indexed documents to answer this reliably."

        return self.default_response


class HeuristicExtractorClient(BaseLLMClient):
    """
    High-precision extractive synthesizer that can operate completely offline
    by identifying relevant evidence sentences containing numbers or target keywords.
    """

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        if "NO EVIDENCE AVAILABLE IN INDEXED DOCUMENTS" in user_prompt:
            return "I couldn't find sufficient evidence in the indexed documents to answer this reliably."

        # Extract evidence blocks
        evidence_matches = re.findall(
            r"\[Evidence\s+(\d+)\][^\n]*\n(.*?)(?=(?:\[Evidence\s+\d+\]|={10,}|$))",
            user_prompt,
            re.DOTALL
        )

        if not evidence_matches:
            return "I couldn't find sufficient evidence in the indexed documents to answer this reliably."

        # Search for lines containing key metrics or figures
        answers = []
        for ev_num, text in evidence_matches:
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            for line in lines:
                # Look for financial figures ($ or numbers with percentages)
                if any(sym in line for sym in ["$", "%", "million", "billion"]):
                    answers.append(f"{line} [Evidence {ev_num}]")
                    break
            if len(answers) >= 2:
                break

        if answers:
            return "According to the financial statements: " + "; ".join(answers)

        # Fallback to the first evidence text snippet
        ev_num, text = evidence_matches[0]
        preview = text.strip().split(". ")[0] + "."
        return f"{preview} [Evidence {ev_num}]"


def _get_config_value(key: str) -> str:
    """Read a configuration value from environment variables or Streamlit secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return ""


class OpenAICompatibleLLMClient(BaseLLMClient):
    """
    Connects to any OpenAI-compatible API endpoint (Groq, Ollama, OpenAI, vLLM).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: str = "llama-3.1-70b-versatile"
    ):
        self.api_key = api_key or _get_config_value("OPENAI_API_KEY") or _get_config_value("GROQ_API_KEY") or ""
        self.base_url = base_url or _get_config_value("OPENAI_BASE_URL") or "https://api.groq.com/openai/v1"
        self.model_name = model_name

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        if not self.api_key:
            raise ValueError("No API key configured for OpenAICompatibleLLMClient.")

        import requests

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": 1024
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
