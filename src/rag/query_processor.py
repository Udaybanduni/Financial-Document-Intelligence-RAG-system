"""
Query Understanding & Processing Module for Financial RAG (Stage 5)
===================================================================
Performs deterministic, rule-based parsing of user financial questions
to extract:
  - Target Company (canonical name from the 11-company corpus)
  - Financial Year (FY / performance year)
  - Document Year (SEC filing year)
  - Multi-year lists for comparison intents
  - SEC Section / Note / Item references
  - Primary Financial Metric / Topic
  - Query Intent (numerical_fact, comparison, calculation, risk_analysis, segment_info, general_qa)
  - Comparison / Calculation flags

Rules:
  - Strictly deterministic; does NOT invoke an LLM for simple entity extraction.
  - Distinguishes document_year vs financial_year.
  - Normalizes company aliases to canonical corpus names.
"""

import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any


# Canonical corpus company names mapped from various aliases
COMPANY_ALIASES: Dict[str, List[str]] = {
    "Apple": ["apple inc.", "apple inc", "apple", "aapl"],
    "Microsoft": ["microsoft corporation", "microsoft corp.", "microsoft corp", "microsoft", "msft"],
    "Amazon": ["amazon.com, inc.", "amazon.com inc.", "amazon.com", "amazon", "amzn", "aws"],
    "Nvidia": ["nvidia corporation", "nvidia corp.", "nvidia corp", "nvidia", "nvda"],
    "Tesla": ["tesla, inc.", "tesla inc.", "tesla inc", "tesla motors", "tesla", "tsla"],
    "Alphabet": ["alphabet inc.", "alphabet inc", "alphabet", "google services", "google cloud", "google", "googl", "goog"],
    "jpMorgan": ["jpmorgan chase & co.", "jpmorgan chase", "jp morgan chase", "jp morgan", "jpmorgan", "jpm", "chase"],
    "Walmart": ["walmart inc.", "wal-mart stores, inc.", "wal-mart stores", "walmart", "wal-mart", "wmt"],
    "Meta": ["meta platforms, inc.", "meta platforms", "meta", "facebook, inc.", "facebook", "family of apps", "foa"],
    "CocaCola": ["the coca-cola company", "coca-cola company", "coca-cola", "coca cola", "coke", "ko"],
    "Berkshire": ["berkshire hathaway inc.", "berkshire hathaway", "berkshire", "brk.a", "brk.b", "brk"]
}

# Known SEC Section and Note Patterns
SECTION_PATTERNS: List[Dict[str, Any]] = [
    {"pattern": r"\bitem\s*1a\b|\brisk\s*factors\b", "name": "Item 1A. Risk Factors"},
    {"pattern": r"\bitem\s*1\b|\bbusiness\b", "name": "Item 1. Business"},
    {"pattern": r"\bitem\s*7\b|\bmd&a\b|\bmanagement['’]?s\s*discussion\b", "name": "Item 7. Management's Discussion and Analysis"},
    {"pattern": r"\bitem\s*8\b|\bfinancial\s*statements\b", "name": "Item 8. Financial Statements and Supplementary Data"},
    {"pattern": r"\bnote\s*(\d+)\b", "name_template": "Note {0}"},
    {"pattern": r"\bcash\s*flows?\b|\bstatement\s*of\s*cash\s*flows?\b", "name": "Consolidated Statements of Cash Flows"},
    {"pattern": r"\bbalance\s*sheets?\b", "name": "Consolidated Balance Sheets"},
    {"pattern": r"\bstatements?\s*of\s*(?:operations|income|earnings)\b", "name": "Consolidated Statements of Operations"},
    {"pattern": r"\bincome\s*taxes\b", "name": "Income Taxes"},
    {"pattern": r"\bsegment\s*(?:information|data|reporting)\b", "name": "Segment Information"},
    {"pattern": r"\bearnings\s*per\s*share\b", "name": "Earnings Per Share"}
]

# Financial Metrics recognition (ordered from most specific to general)
METRIC_PATTERNS: List[Dict[str, str]] = [
    {"pattern": r"\baws\s*net\s*sales\b|\bcloud\s*revenue\b|\bazure\s*revenue\b", "metric": "cloud revenue"},
    {"pattern": r"\becommerce\s*(?:net\s*)?sales\b", "metric": "eCommerce sales"},
    {"pattern": r"\bprovision\s*for\s*credit\s*losses\b", "metric": "provision for credit losses"},
    {"pattern": r"\bnet\s*interest\s*income\b|\bnii\b", "metric": "net interest income"},
    {"pattern": r"\beffective\s*tax\s*rate\b", "metric": "effective tax rate"},
    {"pattern": r"\bresearch\s*and\s*development\b|\br&d\b", "metric": "research and development"},
    {"pattern": r"\boperating\s*cash\s*flows?\b|\bcash\s*flow\s*from\s*operations\b", "metric": "operating cash flows"},
    {"pattern": r"\boperating\s*income\b|\boperating\s*profit\b", "metric": "operating income"},
    {"pattern": r"\boperating\s*margin\b", "metric": "operating margin"},
    {"pattern": r"\bgross\s*margin\b|\bgross\s*profit\b", "metric": "gross margin"},
    {"pattern": r"\bdiluted\s*eps\b|\bearnings\s*per\s*share\b|\beps\b", "metric": "diluted EPS"},
    {"pattern": r"\bnet\s*income\b", "metric": "net income"},
    {"pattern": r"\btotal\s*net\s*sales\b|\bnet\s*sales\b", "metric": "net sales"},
    {"pattern": r"\btotal\s*revenue\b|\brevenue\b", "metric": "revenue"}
]

# Calculation intent keywords
CALCULATION_KEYWORDS = [
    "percentage increase", "percentage decrease", "percentage change",
    "growth rate", "calculate", "how much did", "difference between",
    "growth", "change in", "increased by", "decreased by", "ratio", "margin change"
]

# Comparison intent keywords
COMPARISON_KEYWORDS = [
    "compare", "versus", "vs", "vs.", "difference", "between",
    "both", "year-over-year", "yoy"
]


@dataclass
class ParsedQuery:
    """Structured representation of an analyzed user financial question."""
    raw_query: str
    company: Optional[str] = None
    unknown_company: Optional[str] = None
    financial_year: Optional[int] = None
    document_year: Optional[int] = None
    years: List[int] = field(default_factory=list)
    section: Optional[str] = None
    metric: Optional[str] = None
    intent: str = "general_qa"
    is_comparison: bool = False
    requires_calculation: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FinancialQueryProcessor:
    """
    Deterministic rule-based parser that maps natural language financial
    questions into structured retrieval targets.
    """

    def __init__(self):
        # Precompile aliases sorted by descending length to prevent partial prefix clashes
        self.alias_map: List[tuple[str, str]] = []
        for canonical, aliases in COMPANY_ALIASES.items():
            for alias in aliases:
                self.alias_map.append((alias, canonical))
        self.alias_map.sort(key=lambda x: len(x[0]), reverse=True)

    def parse(self, query: str) -> ParsedQuery:
        """
        Parse user query string into a structured ParsedQuery object.
        """
        if not query or not query.strip():
            return ParsedQuery(raw_query=query or "")

        cleaned = query.strip()
        lower_q = cleaned.lower()

        # 1. Company Detection
        company = self._extract_company(lower_q)
        unknown_company = None
        if not company:
            unknown_company = self._extract_unknown_company(cleaned)

        # 2. Year Detection (document_year vs financial_year)
        doc_year, fin_year, all_years = self._extract_years(cleaned, lower_q)

        # 3. Section / Item / Note Detection
        section = self._extract_section(lower_q)

        # 4. Metric Detection
        metric = self._extract_metric(lower_q)

        # 5. Calculation & Comparison Detection
        requires_calc = any(kw in lower_q for kw in CALCULATION_KEYWORDS)
        is_comp = len(all_years) > 1 or any(kw in lower_q for kw in COMPARISON_KEYWORDS)

        # 6. Intent Classification
        intent = self._classify_intent(
            lower_q=lower_q,
            metric=metric,
            section=section,
            is_comp=is_comp,
            requires_calc=requires_calc
        )

        return ParsedQuery(
            raw_query=cleaned,
            company=company,
            unknown_company=unknown_company,
            financial_year=fin_year,
            document_year=doc_year,
            years=all_years,
            section=section,
            metric=metric,
            intent=intent,
            is_comparison=is_comp,
            requires_calculation=requires_calc
        )

    def _extract_unknown_company(self, text: str) -> Optional[str]:
        # Match patterns like: "What was Netflix's...", "Netflix revenue", "Netflix Inc"
        m = re.search(r"\b([A-Z][a-zA-Z0-9]+)(?:'s|\b\s+(?:revenue|net\s*sales|sales|income|operating|earnings|gross\s*margin|eps|cash\s*flow|profit|debt|total|streaming))\b", text)
        if m:
            cand = m.group(1).strip()
            stopwords = {"What", "Compare", "How", "Under", "According", "Item", "Note", "Consolidated", "Annual", "Report", "Form", "Table", "The", "In", "For", "Total"}
            if cand not in stopwords and cand.lower() not in [a[0] for a in self.alias_map]:
                return cand
        return None

    def _extract_company(self, lower_q: str) -> Optional[str]:
        for alias, canonical in self.alias_map:
            # Word boundary check
            pattern = r"(?:\b|^)" + re.escape(alias) + r"(?:\b|$)"
            if re.search(pattern, lower_q):
                return canonical
        return None

    def _extract_years(self, raw_q: str, lower_q: str) -> tuple[Optional[int], Optional[int], List[int]]:
        # Match 4-digit years between 2018 and 2030
        year_matches = [int(y) for y in re.findall(r"\b(20[1-2][0-9])\b", raw_q)]
        # Also match shorthand FY23, FY24, FY25
        fy_shorthand = re.findall(r"\bfy\s*'?([1-2][0-9])\b", lower_q)
        for fy in fy_shorthand:
            full_year = 2000 + int(fy)
            if full_year not in year_matches:
                year_matches.append(full_year)

        all_years = sorted(list(set(year_matches)))

        doc_year: Optional[int] = None
        fin_year: Optional[int] = None

        # Check explicit document_year patterns: "2024 Form 10-K", "2024 10-K", "in the 2024 filing", "2024 annual report"
        doc_pattern = re.search(r"\b(20[1-2][0-9])\s*(?:form\s*10-k|10-k|filing|annual\s*report)\b", lower_q)
        if doc_pattern:
            doc_year = int(doc_pattern.group(1))

        # Check explicit financial_year patterns: "fiscal 2023", "fiscal year 2024", "fy24", "for 2023", "in 2023"
        fin_pattern = re.search(r"(?:fiscal\s*(?:year)?|fy)\s*(20[1-2][0-9])", lower_q)
        if fin_pattern:
            fin_year = int(fin_pattern.group(1))
        elif fy_shorthand:
            fin_year = 2000 + int(fy_shorthand[0])
        elif all_years:
            # If a single year appears and it wasn't strictly a document indicator, default to financial_year
            if len(all_years) == 1:
                if doc_year is not None:
                    # User said "2024 Form 10-K"
                    fin_year = doc_year
                else:
                    fin_year = all_years[0]
            else:
                # Multiple years: set fin_year to the primary or most recent year, keep all in `years`
                fin_year = all_years[-1]

        return doc_year, fin_year, all_years

    def _extract_section(self, lower_q: str) -> Optional[str]:
        for entry in SECTION_PATTERNS:
            match = re.search(entry["pattern"], lower_q)
            if match:
                if "name_template" in entry:
                    return entry["name_template"].format(match.group(1))
                return entry["name"]
        return None

    def _extract_metric(self, lower_q: str) -> Optional[str]:
        for entry in METRIC_PATTERNS:
            if re.search(entry["pattern"], lower_q):
                return entry["metric"]
        return None

    def _classify_intent(
        self,
        lower_q: str,
        metric: Optional[str],
        section: Optional[str],
        is_comp: bool,
        requires_calc: bool
    ) -> str:
        if requires_calc:
            return "calculation"
        if is_comp:
            return "comparison"
        if section and ("Risk Factors" in section or "Item 1A" in section):
            return "risk_analysis"
        if "risk" in lower_q or "threat" in lower_q or "uncertainty" in lower_q:
            return "risk_analysis"
        if metric in ["cloud revenue", "net sales", "eCommerce sales"] or any(s in lower_q for s in ["segment", "division", "aws", "azure", "google services", "family of apps"]):
            return "segment_info"
        if metric is not None or any(char in lower_q for char in ["$", "%"]):
            return "numerical_fact"
        return "general_qa"
