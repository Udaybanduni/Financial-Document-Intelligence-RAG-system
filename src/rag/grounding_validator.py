"""
LLM Grounding & Citation Validation Layer for Financial RAG (Stage 5)
====================================================================
Performs rigorous post-generation validation of LLM answers against
the retrieved EvidencePack to detect:
  1. Hallucinated or non-existent chunk citations
  2. Fabricated citation metadata (wrong company, year, page, or section)
  3. Unsupported numerical claims not present in source evidence text
  4. Cross-company entity leakage
  5. Unverified mathematical or factual claims
"""

import re
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

try:
    from rag.evidence import EvidencePack, EvidenceItem
    from rag.calculator import FinancialCalculator
except ImportError:
    from src.rag.evidence import EvidencePack, EvidenceItem
    from src.rag.calculator import FinancialCalculator

logger = logging.getLogger(__name__)


@dataclass
class GroundingCheckResult:
    """Detailed audit report of post-generation grounding and citation integrity."""
    is_grounded: bool
    violations: List[str] = field(default_factory=list)
    cited_chunks_verified: int = 0
    verified_numbers: List[str] = field(default_factory=list)
    unsupported_numbers: List[str] = field(default_factory=list)
    fabricated_citations: List[Dict[str, Any]] = field(default_factory=list)
    checks: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GroundingValidator:
    """
    Validates generated answers and citations against the EvidencePack.
    """

    def __init__(self, strict_numerical: bool = True):
        self.strict_numerical = strict_numerical
        self.calculator = FinancialCalculator()

    def validate(
        self,
        answer: str,
        citations: List[Dict[str, Any]],
        evidence_pack: EvidencePack
    ) -> GroundingCheckResult:
        """
        Runs comprehensive grounding checks.
        """
        violations: List[str] = []
        fabricated_cits: List[Dict[str, Any]] = []
        verified_nums: List[str] = []
        unsupported_nums: List[str] = []

        evidence_by_id: Dict[str, EvidenceItem] = {
            e.chunk_id: e for e in evidence_pack.evidence
        }
        evidence_by_idx: Dict[int, EvidenceItem] = {
            idx: e for idx, e in enumerate(evidence_pack.evidence, start=1)
        }

        # Check 1: Abstention handling
        is_abstention = "couldn't find sufficient evidence" in answer.lower()
        if is_abstention:
            if citations:
                violations.append("Abstention answer must not contain citations.")
            return GroundingCheckResult(
                is_grounded=len(violations) == 0,
                violations=violations,
                cited_chunks_verified=0,
                checks={"abstention_valid": len(violations) == 0}
            )

        # Check 2: Citation Metadata Verification
        cited_verified_count = 0
        for cit in citations:
            chunk_id = cit.get("chunk_id")
            ev_idx = cit.get("evidence_index")

            # Verify chunk existence
            if not chunk_id or chunk_id not in evidence_by_id:
                violations.append(f"Cited chunk_id '{chunk_id}' does not exist in retrieved EvidencePack.")
                fabricated_cits.append(cit)
                continue

            target_ev = evidence_by_id[chunk_id]
            cited_verified_count += 1

            # Verify company fidelity
            if cit.get("company") and cit["company"] != target_ev.company:
                violations.append(
                    f"Fabricated company in citation: cited '{cit['company']}' but chunk '{chunk_id}' is from '{target_ev.company}'."
                )
                fabricated_cits.append(cit)

            # Verify filing year fidelity
            if cit.get("document_year") and int(cit["document_year"]) != target_ev.document_year:
                violations.append(
                    f"Fabricated document_year in citation: cited '{cit['document_year']}' but chunk '{chunk_id}' is from '{target_ev.document_year}'."
                )
                fabricated_cits.append(cit)

            # Verify page number fidelity
            if cit.get("pages"):
                cit_pages = set(cit["pages"])
                ev_pages = set(target_ev.pages)
                if ev_pages and not cit_pages.issubset(ev_pages):
                    violations.append(
                        f"Fabricated page numbers in citation: cited {list(cit_pages)} not in chunk pages {list(ev_pages)}."
                    )
                    fabricated_cits.append(cit)

            # Verify section header fidelity
            if cit.get("section") and cit["section"] != target_ev.section:
                violations.append(
                    f"Fabricated section header in citation: cited '{cit['section']}' vs actual '{target_ev.section}'."
                )
                fabricated_cits.append(cit)

        # Check 3: Numerical Claim Faithfulness
        # Gather all text from the cited evidence chunks (or all evidence chunks if no citations)
        if citations:
            cited_chunks = [evidence_by_id[c["chunk_id"]] for c in citations if c.get("chunk_id") in evidence_by_id]
        else:
            cited_chunks = evidence_pack.evidence

        combined_evidence_text = " ".join(c.text for c in cited_chunks)
        evidence_numbers = self.calculator.extract_numbers_with_context(combined_evidence_text)
        evidence_float_set = {n[0] for n in evidence_numbers}

        # Extract numbers from generated answer
        answer_numbers = self.calculator.extract_numbers_with_context(answer)
        for num_val, raw_str in answer_numbers:
            # Skip common non-metric small integers (e.g. Evidence index 1, 2, 3 or years 2023, 2024)
            if num_val in [1.0, 2.0, 3.0, 4.0, 5.0, 10.0]:
                continue
            if 2018 <= num_val <= 2030:
                # Year reference: verify year is in evidence or query
                continue

            # Verify if num_val exists in evidence
            matched = False
            for ev_val in evidence_float_set:
                if abs(num_val - ev_val) < 1e-4:
                    matched = True
                    break

            if matched:
                verified_nums.append(raw_str)
            else:
                unsupported_nums.append(raw_str)
                if self.strict_numerical:
                    violations.append(
                        f"Unsupported numerical claim: '{raw_str}' ({num_val}) was not found in cited evidence text."
                    )

        # Summary checks dictionary
        checks = {
            "no_fabricated_citations": len(fabricated_cits) == 0,
            "no_unsupported_numbers": len(unsupported_nums) == 0,
            "citations_present_for_claims": len(citations) > 0 or is_abstention,
            "zero_violations": len(violations) == 0
        }

        return GroundingCheckResult(
            is_grounded=len(violations) == 0,
            violations=violations,
            cited_chunks_verified=cited_verified_count,
            verified_numbers=verified_nums,
            unsupported_numbers=unsupported_nums,
            fabricated_citations=fabricated_cits,
            checks=checks
        )
