"""
Benchmark Dataset Loader & Validator (Stage 9)
==============================================
Loads and validates structured evaluation benchmarks:
  - Supports JSONL and JSON formats
  - Validates schema integrity (id, category, query, types)
  - Filtering by category, company, and stage
  - Transparent discovered count reporting (rule: report actual count, never hardcode)
"""

import os
import json
import logging
from typing import List, Dict, Optional, Tuple, Any

try:
    from evaluation.evaluation_types import BenchmarkCase
except ImportError:
    from src.evaluation.evaluation_types import BenchmarkCase

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "evaluation", "benchmark_v1.jsonl")
)


class BenchmarkLoader:
    """
    Robust loader and validator for the Stage 9 Evaluation Benchmark.
    """

    VALID_CATEGORIES = {
        "retrieval",
        "rag_qa",
        "grounding",
        "analytics",
        "intelligence",
        "risk"
    }

    @classmethod
    def validate_case_dict(cls, data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """
        Validates the raw dictionary against the benchmark schema.
        Returns (is_valid, error_reason).
        """
        if not isinstance(data, dict):
            return False, "Case record must be a JSON dictionary."

        # Required fields
        for req in ["id", "category", "query"]:
            if req not in data or not str(data[req]).strip():
                return False, f"Missing or empty required field: '{req}'"

        cat = data["category"].strip().lower()
        if cat not in cls.VALID_CATEGORIES:
            return False, f"Invalid category '{cat}'. Expected one of {cls.VALID_CATEGORIES}."

        # Field type checks
        if "financial_year" in data and data["financial_year"] is not None:
            if not isinstance(data["financial_year"], int):
                return False, f"Field 'financial_year' must be an integer, got {type(data['financial_year'])}."

        if "financial_years" in data and data["financial_years"] is not None:
            if not isinstance(data["financial_years"], list) or not all(isinstance(y, int) for y in data["financial_years"]):
                return False, "Field 'financial_years' must be a list of integers."

        if "companies" in data and data["companies"] is not None:
            if not isinstance(data["companies"], list):
                return False, "Field 'companies' must be a list of strings."

        return True, None

    @classmethod
    def load_benchmark(
        cls,
        filepath: Optional[str] = None,
        categories: Optional[List[str]] = None,
        companies: Optional[List[str]] = None
    ) -> List[BenchmarkCase]:
        """
        Loads and validates all benchmark cases from a file.
        Returns a list of valid BenchmarkCase instances.
        """
        path = filepath or DEFAULT_BENCHMARK_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Evaluation benchmark file not found at: {path}")

        cases: List[BenchmarkCase] = []
        target_cats = set(c.lower() for c in categories) if categories else None
        target_companies = set(c.lower() for c in companies) if companies else None

        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, start=1):
                    line_str = line.strip()
                    if not line_str or line_str.startswith("#"):
                        continue
                    try:
                        record = json.loads(line_str)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"Malformed JSON on line {line_idx} in {path}: {e}")

                    is_valid, err = cls.validate_case_dict(record)
                    if not is_valid:
                        raise ValueError(f"Schema validation error on line {line_idx}: {err}")

                    case = BenchmarkCase.from_dict(record)

                    # Filters
                    if target_cats and case.category.lower() not in target_cats:
                        continue
                    if target_companies:
                        comp_match = False
                        if case.company and case.company.lower() in target_companies:
                            comp_match = True
                        if case.companies and any(c.lower() in target_companies for c in case.companies):
                            comp_match = True
                        if not comp_match:
                            continue

                    cases.append(case)

        elif path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                records = json.load(f)
            if not isinstance(records, list):
                raise ValueError(f"Expected a JSON list of records in {path}, got {type(records)}")
            for idx, record in enumerate(records, start=1):
                is_valid, err = cls.validate_case_dict(record)
                if not is_valid:
                    raise ValueError(f"Schema validation error at index {idx}: {err}")
                case = BenchmarkCase.from_dict(record)
                if target_cats and case.category.lower() not in target_cats:
                    continue
                if target_companies and case.company and case.company.lower() not in target_companies:
                    continue
                cases.append(case)
        else:
            raise ValueError(f"Unsupported benchmark file extension for: {path}. Expected .jsonl or .json")

        logger.info(f"Loaded {len(cases)} benchmark cases from {path}")
        return cases

    @classmethod
    def get_category_counts(cls, cases: List[BenchmarkCase]) -> Dict[str, int]:
        """Returns distribution of cases by category."""
        counts: Dict[str, int] = {}
        for c in cases:
            counts[c.category] = counts.get(c.category, 0) + 1
        return counts
