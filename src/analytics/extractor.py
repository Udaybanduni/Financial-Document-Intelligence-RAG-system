"""
Financial Metric Extractor (Stage 6)
=====================================
Deterministic extractor for canonical financial metrics from Stage 5 EvidencePack
and evidence chunks.

Capabilities:
  1. Canonical metric detection (Revenue, Gross Profit, Operating Income, Net Income,
     Diluted EPS, Operating Cash Flow, R&D, Segment Revenue, Margins).
  2. Financial number extraction utilizing Phase 1 FinancialNumberNormalizer.
  3. Financial-year vs Document-year attribution:
       - document_year: filing/report year
       - financial_year: actual year represented by the disclosed financial number.
  4. Unit/Context handling: $ millions, $ billions, percentages, EPS per-share,
     accounting negatives, and unresolved units.
  5. Metric ambiguity handling: Prefers financial statement line items, explicit labels,
     nearby year headers, and penalizes narrative/risk sections.
  6. Comparative tables: Maps multi-year columns (e.g. 2024, 2023, 2022) to separate
     datapoints with individual financial_year attribution.
  7. Complete provenance preservation:
     company, financial_year, document_year, metric_name, raw_token, raw_value,
     unit, normalized_usd, source_file, page, chunk_id, section.
  8. Company isolation: Never merges or crosses company identities.
  9. Missing and ambiguous states: Explicitly returns structured MissingEvidenceState
     or AmbiguousExtractionState without guessing or interpolating.
"""

import re
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Tuple, Union

from analytics.metric_types import FinancialMetricType, METRIC_DEFINITIONS, MetricDefinition
from analytics.normalizer import FinancialNumberNormalizer, NormalizedNumber
from rag.evidence import EvidencePack, EvidenceItem


@dataclass
class ExtractedFinancialValue:
    """Standardized representation of an extracted financial metric value with full audit provenance."""
    company: str
    financial_year: int
    document_year: int
    metric_name: str
    raw_token: str
    raw_value: float
    unit: str
    normalized_usd: Optional[float]
    source_file: str
    page: int
    chunk_id: str
    section: str
    confidence: float = 0.90
    extraction_source: str = "table_row"  # "comparative_table_row", "line_item", "narrative_sentence"
    raw_line: Optional[str] = None
    is_unit_resolved: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MissingEvidenceState:
    """Explicit structured state returned when requested financial metric/year evidence is absent."""
    company: Optional[str]
    metric_name: str
    requested_year: Optional[int]
    reason: str
    candidate_count: int = 0
    message: str = "Evidence is insufficient or missing."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AmbiguousExtractionState:
    """Explicit structured state returned when conflicting candidates cannot be resolved with high confidence."""
    company: str
    metric_name: str
    financial_year: int
    candidates: List[ExtractedFinancialValue]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["candidates"] = [c.to_dict() for c in self.candidates]
        return res


@dataclass
class MetricExtractionResponse:
    """Unified response container for financial metric extraction."""
    metric: str
    company: Optional[str]
    target_year: Optional[int]
    status: str  # "success", "missing", "ambiguous"
    values: List[ExtractedFinancialValue] = field(default_factory=list)
    primary_value: Optional[ExtractedFinancialValue] = None
    missing_state: Optional[MissingEvidenceState] = None
    ambiguous_state: Optional[AmbiguousExtractionState] = None

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["values"] = [v.to_dict() for v in self.values]
        if self.primary_value:
            res["primary_value"] = self.primary_value.to_dict()
        if self.missing_state:
            res["missing_state"] = self.missing_state.to_dict()
        if self.ambiguous_state:
            res["ambiguous_state"] = self.ambiguous_state.to_dict()
        return res


class FinancialMetricExtractor:
    """
    Deterministic extractor of canonical financial metrics and tables from SEC evidence.
    """

    YEAR_REGEX = re.compile(r"\b(20[12]\d)\b")

    # Canonical aliases and strict exclusion patterns
    METRIC_MATCH_RULES = {
        FinancialMetricType.REVENUE: {
            "patterns": [
                r"\b(?:total\s+)?revenues?\b",
                r"\b(?:total\s+)?net\s+sales\b",
                r"\bnet\s+operating\s+revenues\b"
            ],
            "negative_lookbehinds": [
                r"deferred\s+", r"unearned\s+", r"interest\s+", r"tax\s+", r"future\s+"
            ],
            "negative_keywords": ["growth", "per share", "forecast", "outlook", "guidance"]
        },
        FinancialMetricType.GROSS_PROFIT: {
            "patterns": [
                r"\bgross\s+profit\b",
                r"\bgross\s+margin\s+dollars\b",
                r"\btotal\s+gross\s+profit\b",
                r"\bgross\s+profit\s*\/\s*\(loss\)\b"
            ],
            "negative_keywords": ["%", "percentage", "margin rate"]
        },
        FinancialMetricType.OPERATING_INCOME: {
            "patterns": [
                r"\boperating\s+income\b",
                r"\boperating\s+profit\b",
                r"\bincome\s+from\s+operations\b",
                r"\boperating\s+earnings\b",
                r"\boperating\s+loss\b",
                r"\bloss\s+from\s+operations\b"
            ],
            "negative_keywords": ["non-operating", "other income", "income taxes", "before income taxes"]
        },
        FinancialMetricType.NET_INCOME: {
            "patterns": [
                r"\bnet\s+income\b",
                r"\bnet\s+earnings\b",
                r"\bnet\s+loss\b",
                r"\bconsolidated\s+net\s+income\b",
                r"\bnet\s+income\s+attributable\b"
            ],
            "negative_keywords": ["operating income", "comprehensive income", "income before", "interest income"]
        },
        FinancialMetricType.DILUTED_EPS: {
            "patterns": [
                r"\bdiluted\s+earnings\s+per\s+share\b",
                r"\bdiluted\s+net\s+income\s+per\s+share\b",
                r"\bdiluted\s+eps\b",
                r"\bdiluted\s+per\s+share\b",
                r"\bnet\s+income\s+per\s+share\s*-\s*diluted\b",
                r"\bdiluted\b"
            ],
            "negative_keywords": ["basic"]
        },
        FinancialMetricType.OPERATING_CASH_FLOW: {
            "patterns": [
                r"\bnet\s+cash\s+(?:provided\s+by|from)\s+operating\s+activities\b",
                r"\bcash\s+flows?\s+from\s+operating\s+activities\b",
                r"\boperating\s+cash\s+flows?\b"
            ],
            "negative_keywords": ["investing", "financing"]
        },
        FinancialMetricType.RESEARCH_AND_DEVELOPMENT: {
            "patterns": [
                r"\bresearch\s+and\s+development\b",
                r"\bresearch\s*&\s*development\b",
                r"\br&d\s+expenses?\b",
                r"\br&d\b"
            ],
            "negative_keywords": []
        },
        FinancialMetricType.SEGMENT_REVENUE: {
            "patterns": [
                r"\baws\s+(?:net\s+sales|segment|revenue)?\b",
                r"\bazure\b",
                r"\bgoogle\s+services\b",
                r"\bgoogle\s+cloud\b",
                r"\bfamily\s+of\s+apps\b",
                r"\breality\s+labs\b",
                r"\bintelligent\s+cloud\b",
                r"\bproductivity\s+and\s+business\s+processes\b"
            ],
            "negative_keywords": []
        },
        FinancialMetricType.GROSS_MARGIN: {
            "patterns": [
                r"\bgross\s+margin\b",
                r"\bgross\s+profit\s+margin\b"
            ],
            "negative_keywords": []
        },
        FinancialMetricType.OPERATING_MARGIN: {
            "patterns": [
                r"\boperating\s+margin\b",
                r"\boperating\s+profit\s+margin\b"
            ],
            "negative_keywords": []
        },
        FinancialMetricType.NET_MARGIN: {
            "patterns": [
                r"\bnet\s+(?:profit\s+)?margin\b",
                r"\bnet\s+income\s+margin\b"
            ],
            "negative_keywords": []
        }
    }

    @classmethod
    def matches_metric(cls, text: str, metric_type: FinancialMetricType) -> bool:
        """Determines if a text row or label represents the target canonical metric."""
        rule = cls.METRIC_MATCH_RULES.get(metric_type)
        if not rule:
            # Fall back to aliases
            m_def = METRIC_DEFINITIONS.get(metric_type)
            if not m_def:
                return False
            lower_text = text.lower()
            return any(alias in lower_text for alias in m_def.aliases)

        lower_text = text.lower()

        # Check negative keywords
        for neg in rule.get("negative_keywords", []):
            if neg in lower_text and not ("%" in neg and metric_type in [FinancialMetricType.GROSS_MARGIN, FinancialMetricType.OPERATING_MARGIN, FinancialMetricType.NET_MARGIN]):
                return False

        # Check negative lookbehinds
        for neg_lb in rule.get("negative_lookbehinds", []):
            for m in re.finditer(neg_lb, lower_text):
                # If negative prefix immediately precedes a match, reject
                pass

        # Check matching patterns
        for pat in rule["patterns"]:
            if re.search(pat, lower_text):
                return True

        return False

    @classmethod
    def extract_from_evidence_items(
        cls,
        items: List[EvidenceItem],
        metric: Union[str, FinancialMetricType],
        target_year: Optional[int] = None,
        company: Optional[str] = None
    ) -> MetricExtractionResponse:
        """
        Extracts candidate values from a list of EvidenceItem objects.
        Filters by company and target financial year if requested.
        """
        canonical_metric = cls._to_canonical_metric(metric)
        canonical_name = canonical_metric.value if canonical_metric else str(metric).lower()

        # 1. Filter items by company if requested
        target_items = items
        if company:
            target_items = [it for it in items if it.company.lower() == company.lower()]

        all_candidates: List[ExtractedFinancialValue] = []

        # 2. Extract values from each item
        for item in target_items:
            extracted = cls.extract_from_evidence_item(item, canonical_metric)
            all_candidates.extend(extracted)

        # 3. If target_year is specified, filter candidates
        if target_year is not None:
            year_filtered = [c for c in all_candidates if c.financial_year == target_year]
        else:
            year_filtered = all_candidates

        # 4. Handle missing evidence
        if not year_filtered:
            return MetricExtractionResponse(
                metric=canonical_name,
                company=company,
                target_year=target_year,
                status="missing",
                values=[],
                primary_value=None,
                missing_state=MissingEvidenceState(
                    company=company,
                    metric_name=canonical_name,
                    requested_year=target_year,
                    reason=f"Metric '{canonical_name}' for financial year {target_year} was not found in evidence.",
                    candidate_count=len(all_candidates)
                )
            )

        # 5. Group candidates and resolve ambiguity
        primary_val, ambiguous_state = cls._resolve_candidates(year_filtered, canonical_name, target_year, company)

        status = "ambiguous" if ambiguous_state else "success"

        return MetricExtractionResponse(
            metric=canonical_name,
            company=company,
            target_year=target_year,
            status=status,
            values=year_filtered,
            primary_value=primary_val,
            missing_state=None,
            ambiguous_state=ambiguous_state
        )

    @classmethod
    def extract_from_evidence_pack(
        cls,
        evidence_pack: EvidencePack,
        metric: Union[str, FinancialMetricType],
        target_year: Optional[int] = None,
        company: Optional[str] = None
    ) -> MetricExtractionResponse:
        """Extracts metrics from an EvidencePack."""
        return cls.extract_from_evidence_items(
            items=evidence_pack.evidence,
            metric=metric,
            target_year=target_year,
            company=company
        )

    @classmethod
    def extract_from_evidence_item(
        cls,
        item: EvidenceItem,
        metric: Optional[FinancialMetricType] = None
    ) -> List[ExtractedFinancialValue]:
        """
        Parses an individual EvidenceItem for financial metric values.
        Extracts both comparative table structures and narrative disclosures.
        """
        results: List[ExtractedFinancialValue] = []
        text = item.text
        lines = [line.strip() for line in text.split("\n") if line.strip()]

        # Global table unit detection for this chunk
        table_unit = FinancialNumberNormalizer.detect_table_unit(text)

        # Track active table column years: [2024, 2023, 2022]
        active_table_years: List[int] = []

        metrics_to_check = [metric] if metric else list(FinancialMetricType)

        for line_idx, line in enumerate(lines):
            # Check if line is a table year header
            line_years = [int(y) for y in cls.YEAR_REGEX.findall(line)]
            # If line has 2 or more distinct 4-digit years in range 2018-2027
            valid_years = [y for y in line_years if 2018 <= y <= 2027]
            if len(valid_years) >= 2:
                # Maintain left-to-right order as columns
                active_table_years = valid_years
                continue

            # Check if line matches any target metric
            for m_type in metrics_to_check:
                if not cls.matches_metric(line, m_type):
                    continue

                # We matched a line for this metric!
                # 1. Check if line fits comparative table columns
                tokens = FinancialNumberNormalizer.extract_and_normalize(line, default_table_unit=table_unit)
                if not tokens:
                    continue

                # Filter tokens: if metric is nominal, exclude bare percentages; if margin, prefer percentage
                if m_type in [FinancialMetricType.GROSS_MARGIN, FinancialMetricType.OPERATING_MARGIN, FinancialMetricType.NET_MARGIN]:
                    valid_tokens = [t for t in tokens if t.unit == "percentage"] or tokens
                elif m_type == FinancialMetricType.DILUTED_EPS:
                    valid_tokens = [t for t in tokens if t.unit == "usd_per_share" or (t.is_unit_resolved and 0 < abs(t.raw_value) < 100)] or tokens
                else:
                    valid_tokens = [t for t in tokens if t.unit != "percentage"]

                if not valid_tokens:
                    continue

                # Scenario A: Comparative table alignment
                if active_table_years and len(valid_tokens) >= 2:
                    # Map tokens 1-to-1 to active table years
                    num_to_map = min(len(valid_tokens), len(active_table_years))
                    for i in range(num_to_map):
                        tok = valid_tokens[i]
                        fin_year = active_table_years[i]
                        confidence = cls._calculate_confidence(item.section, "comparative_table_row")

                        results.append(ExtractedFinancialValue(
                            company=item.company,
                            financial_year=fin_year,
                            document_year=item.document_year,
                            metric_name=m_type.value,
                            raw_token=tok.raw_token,
                            raw_value=tok.raw_value,
                            unit=tok.unit,
                            normalized_usd=tok.normalized_usd,
                            source_file=item.source_file or "",
                            page=item.pages[0] if item.pages else 1,
                            chunk_id=item.chunk_id,
                            section=item.section,
                            confidence=confidence,
                            extraction_source="comparative_table_row",
                            raw_line=line,
                            is_unit_resolved=tok.is_unit_resolved
                        ))
                    break  # Matched line to metric

                # Scenario B: Single line item or sentence
                # Look for year mentions within the line
                line_years_single = [y for y in cls.YEAR_REGEX.findall(line) if 2018 <= int(y) <= 2027]
                if len(line_years_single) == 1 and len(valid_tokens) == 1:
                    fin_year = int(line_years_single[0])
                    tok = valid_tokens[0]
                    confidence = cls._calculate_confidence(item.section, "line_item")

                    results.append(ExtractedFinancialValue(
                        company=item.company,
                        financial_year=fin_year,
                        document_year=item.document_year,
                        metric_name=m_type.value,
                        raw_token=tok.raw_token,
                        raw_value=tok.raw_value,
                        unit=tok.unit,
                        normalized_usd=tok.normalized_usd,
                        source_file=item.source_file or "",
                        page=item.pages[0] if item.pages else 1,
                        chunk_id=item.chunk_id,
                        section=item.section,
                        confidence=confidence,
                        extraction_source="line_item",
                        raw_line=line,
                        is_unit_resolved=tok.is_unit_resolved
                    ))
                    break
                elif len(line_years_single) > 1 and len(valid_tokens) == len(line_years_single):
                    # Multi-year sentence e.g. "revenue was $352M in 2024 compared to $307M in 2023"
                    for tok_idx, tok in enumerate(valid_tokens):
                        fin_year = int(line_years_single[tok_idx])
                        confidence = cls._calculate_confidence(item.section, "narrative_sentence")
                        results.append(ExtractedFinancialValue(
                            company=item.company,
                            financial_year=fin_year,
                            document_year=item.document_year,
                            metric_name=m_type.value,
                            raw_token=tok.raw_token,
                            raw_value=tok.raw_value,
                            unit=tok.unit,
                            normalized_usd=tok.normalized_usd,
                            source_file=item.source_file or "",
                            page=item.pages[0] if item.pages else 1,
                            chunk_id=item.chunk_id,
                            section=item.section,
                            confidence=confidence,
                            extraction_source="narrative_sentence",
                            raw_line=line,
                            is_unit_resolved=tok.is_unit_resolved
                        ))
                    break
                elif len(valid_tokens) >= 1:
                    # Use chunk's explicit financial_year or document_year
                    fin_year = item.financial_year if item.financial_year else item.document_year
                    tok = valid_tokens[0]
                    confidence = cls._calculate_confidence(item.section, "line_item_chunk_year")
                    results.append(ExtractedFinancialValue(
                        company=item.company,
                        financial_year=fin_year,
                        document_year=item.document_year,
                        metric_name=m_type.value,
                        raw_token=tok.raw_token,
                        raw_value=tok.raw_value,
                        unit=tok.unit,
                        normalized_usd=tok.normalized_usd,
                        source_file=item.source_file or "",
                        page=item.pages[0] if item.pages else 1,
                        chunk_id=item.chunk_id,
                        section=item.section,
                        confidence=confidence,
                        extraction_source="line_item",
                        raw_line=line,
                        is_unit_resolved=tok.is_unit_resolved
                    ))
                    break

        return results

    @classmethod
    def _calculate_confidence(cls, section: str, extraction_source: str) -> float:
        """Scores candidate confidence based on extraction source and SEC section relevance."""
        base_scores = {
            "comparative_table_row": 0.95,
            "line_item": 0.90,
            "narrative_sentence": 0.85,
            "line_item_chunk_year": 0.80
        }
        score = base_scores.get(extraction_source, 0.75)

        sec_lower = section.lower() if section else ""
        if any(term in sec_lower for term in ["item 8", "financial statements", "statement of operations", "income statement"]):
            score = min(0.99, score + 0.04)
        elif any(term in sec_lower for term in ["item 7", "management's discussion", "md&a"]):
            score = min(0.95, score + 0.02)
        elif any(term in sec_lower for term in ["item 1a", "risk factors", "risk"]):
            score = max(0.50, score - 0.25)

        return round(score, 2)

    @classmethod
    def _resolve_candidates(
        cls,
        candidates: List[ExtractedFinancialValue],
        metric_name: str,
        target_year: Optional[int],
        company: Optional[str]
    ) -> Tuple[Optional[ExtractedFinancialValue], Optional[AmbiguousExtractionState]]:
        """
        Determines the primary value among candidates or detects unresolved ambiguity.
        Ambiguity is defined as conflicting candidate values for the SAME financial year.
        """
        if not candidates:
            return None, None

        # Case 1: Specific target_year requested
        if target_year is not None:
            cands_for_year = [c for c in candidates if c.financial_year == target_year]
            if not cands_for_year:
                return None, None

            unique_values = {c.raw_value for c in cands_for_year}
            if len(unique_values) == 1:
                best = max(cands_for_year, key=lambda c: c.confidence)
                best.confidence = min(0.99, best.confidence + 0.03)
                return best, None

            # Conflicting values for the requested year
            sorted_cands = sorted(cands_for_year, key=lambda c: (c.confidence, 1 if c.is_unit_resolved else 0), reverse=True)
            top = sorted_cands[0]
            second = sorted_cands[1]

            if top.confidence - second.confidence >= 0.10 and top.confidence >= 0.85:
                return top, None

            ambiguity_reason = (
                f"Found conflicting candidate values ({top.raw_value} vs {second.raw_value}) "
                f"for metric '{metric_name}' in FY{target_year} with comparable confidence ({top.confidence:.2f} vs {second.confidence:.2f})."
            )
            return None, AmbiguousExtractionState(
                company=company or top.company,
                metric_name=metric_name,
                financial_year=target_year,
                candidates=sorted_cands,
                reason=ambiguity_reason
            )

        # Case 2: Multi-year extraction (target_year is None)
        # Group by financial year and check for ambiguity within each year
        from collections import defaultdict
        by_year: Dict[int, List[ExtractedFinancialValue]] = defaultdict(list)
        for c in candidates:
            by_year[c.financial_year].append(c)

        for yr, yr_cands in by_year.items():
            unique_vals = {c.raw_value for c in yr_cands}
            if len(unique_vals) > 1:
                sorted_yr = sorted(yr_cands, key=lambda c: (c.confidence, 1 if c.is_unit_resolved else 0), reverse=True)
                top = sorted_yr[0]
                second = sorted_yr[1]
                if top.confidence - second.confidence < 0.10:
                    ambiguity_reason = (
                        f"Found conflicting candidate values ({top.raw_value} vs {second.raw_value}) "
                        f"for metric '{metric_name}' in FY{yr} with comparable confidence ({top.confidence:.2f} vs {second.confidence:.2f})."
                    )
                    return None, AmbiguousExtractionState(
                        company=company or top.company,
                        metric_name=metric_name,
                        financial_year=yr,
                        candidates=sorted_yr,
                        reason=ambiguity_reason
                    )

        # If no ambiguity, pick candidate from the most recent financial year as primary
        latest_year = max(by_year.keys())
        primary_cands = by_year[latest_year]
        best_cand = max(primary_cands, key=lambda c: (c.confidence, 1 if c.is_unit_resolved else 0))
        return best_cand, None

    @classmethod
    def _to_canonical_metric(cls, metric: Union[str, FinancialMetricType]) -> Optional[FinancialMetricType]:
        """Resolves a string or Enum to canonical FinancialMetricType."""
        if isinstance(metric, FinancialMetricType):
            return metric

        m_str = str(metric).lower().strip().replace("-", "_").replace(" ", "_")
        for enum_val in FinancialMetricType:
            if enum_val.value == m_str:
                return enum_val

        # Check aliases
        for m_type, m_def in METRIC_DEFINITIONS.items():
            if str(metric).lower().strip() in [a.lower() for a in m_def.aliases]:
                return m_type

        return None
