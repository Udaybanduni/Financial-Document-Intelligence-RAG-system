"""
Centralized Evidence & Sources Service (Stage 10 - Phase 6)
============================================================
Presentation facade unifying multi-source SEC audit evidence and provenance records
across RAG (Ask Documents), Financial Analysis, Company Comparison, Stage 7 Intelligence,
and Stage 8 Risk Intelligence.

Guarantees:
  - Zero duplication of evidence extraction or provenance calculation logic.
  - Consumes existing backend response objects and provenance dataclasses.
  - Strictly preserves original chunk IDs, filing names, SEC sections, and page anchors.
  - Displays "Not available" only when the backend genuinely does not provide a field.
"""

import logging
from typing import Dict, Any, List, Optional, Union

try:
    from rag.evidence import EvidenceItem, EvidencePack
    from analytics.calculator import CalculationRecord
    from app.services.analytics_service import get_audited_reference_evidence, load_company_corpus_chunks
    from app.state.session_state import AppState
except ImportError:
    from src.rag.evidence import EvidenceItem, EvidencePack
    from src.analytics.calculator import CalculationRecord
    from src.app.services.analytics_service import get_audited_reference_evidence, load_company_corpus_chunks
    from src.app.state.session_state import AppState

logger = logging.getLogger(__name__)


class EvidenceRecord(dict):
    """Dictionary supporting both dict-key and attribute access for UI and formatters."""
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            if name == "page":
                pages = self.get("pages", [])
                return pages[0] if (isinstance(pages, list) and pages) else self.get("page", "N/A")
            if name == "normalized_value":
                norm_usd = self.get("normalized_usd")
                return f"${norm_usd:,.0f}" if norm_usd is not None else "N/A"
            if name == "evidence_text":
                return self.get("text", "")
            if name == "calculation_formula":
                calcs = self.get("calculation_records", [])
                if calcs and isinstance(calcs, list) and isinstance(calcs[0], dict):
                    return calcs[0].get("formula", "Direct line item")
                return "Direct line item"
            return None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class EvidenceService:
    """
    Facade aggregating provenance traces from all active Stage 10 modules
    into a standardized audit format for interactive inspection.
    """

    @staticmethod
    def normalize_record(item: Any, source_engine: str = "Corpus Audit") -> EvidenceRecord:
        """
        Normalizes disparate provenance structures (EvidenceItem, ProvenanceRecord,
        CalculationRecord, or plain dict) into a unified 14-field audit dictionary.
        """
        if isinstance(item, dict):
            raw_dict = item
        elif hasattr(item, "to_dict"):
            raw_dict = item.to_dict()
        else:
            raw_dict = getattr(item, "__dict__", {})

        # Extract company
        comp = raw_dict.get("company") or raw_dict.get("company_name") or "Unknown"

        # Financial & Document Years
        fin_yr = raw_dict.get("financial_year")
        doc_yr = raw_dict.get("document_year")
        if fin_yr is None and doc_yr is not None:
            fin_yr = doc_yr
        elif doc_yr is None and fin_yr is not None:
            doc_yr = fin_yr

        # Financial values & tokens
        metric = raw_dict.get("metric_name") or raw_dict.get("metric") or "Not available"
        raw_token = raw_dict.get("raw_token") or "Not available"
        raw_val = raw_dict.get("raw_value")
        unit = raw_dict.get("unit") or "Not available"
        norm_usd = raw_dict.get("normalized_usd") or raw_dict.get("normalized_value")

        # Source anchors
        src_file = raw_dict.get("source_file") or raw_dict.get("filename") or "Not available"
        section = raw_dict.get("section") or raw_dict.get("sec_item") or "Not available"
        pages = raw_dict.get("pages")
        if pages is None:
            p = raw_dict.get("page")
            pages = [p] if p is not None else []
        elif not isinstance(pages, list):
            pages = [pages]

        cid = raw_dict.get("chunk_id") or "Not available"
        text = raw_dict.get("text") or raw_dict.get("snippet") or raw_dict.get("evidence_text") or ""

        # Calculations
        calc_recs = raw_dict.get("calculation_records") or []
        formula = raw_dict.get("formula")
        calc_result = raw_dict.get("result_value") or raw_dict.get("calc_result")
        if formula and not calc_recs:
            calc_recs = [{
                "formula": formula,
                "result_value": calc_result,
                "result_unit": raw_dict.get("result_unit", unit),
                "formatted_explanation": raw_dict.get("formatted_explanation", f"Formula: {formula}")
            }]

        # Retrieval scores
        rerank_score = raw_dict.get("rerank_score")
        dense_score = raw_dict.get("dense_score")
        bm25_score = raw_dict.get("bm25_score")
        rank = raw_dict.get("rank")

        return EvidenceRecord({
            "source_engine": source_engine,
            "company": comp,
            "financial_year": fin_yr if fin_yr is not None else "Not available",
            "document_year": doc_yr if doc_yr is not None else "Not available",
            "metric": metric,
            "raw_token": raw_token,
            "raw_value": raw_val,
            "unit": unit,
            "normalized_usd": norm_usd,
            "source_file": src_file,
            "section": section,
            "pages": pages,
            "chunk_id": cid,
            "text": text,
            "calculation_records": calc_recs,
            "rank": rank,
            "rerank_score": rerank_score,
            "dense_score": dense_score,
            "bm25_score": bm25_score,
            "confidence": raw_dict.get("confidence")
        })

    @classmethod
    def extract_from_rag_response(cls, rag_result: Any) -> List[Dict[str, Any]]:
        """Extracts provenance chunks from Ask Documents / RAG responses."""
        if not rag_result:
            return []
        items = []
        # If response has evidence_pack
        pack = getattr(rag_result, "evidence_pack", None) or (rag_result.get("evidence_pack") if isinstance(rag_result, dict) else None)
        if pack:
            raw_items = (
                getattr(pack, "evidence", None) or
                getattr(pack, "items", None) or
                (pack.get("evidence", []) if isinstance(pack, dict) else pack.get("items", []))
            )
            if raw_items:
                for it in raw_items:
                    items.append(cls.normalize_record(it, source_engine="Ask Documents (RAG)"))

        # Citations list if separate
        citations = getattr(rag_result, "citations", []) or (rag_result.get("citations", []) if isinstance(rag_result, dict) else [])
        if citations and not items:
            for c in citations:
                items.append(cls.normalize_record(c, source_engine="Ask Documents (RAG)"))

        return items

    @classmethod
    def extract_from_analytics_result(cls, analytics_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extracts provenance and calculation records from Financial Analysis results."""
        if not analytics_result or not isinstance(analytics_result, dict):
            return []
        items = []
        prov_list = analytics_result.get("provenance", [])
        for p in prov_list:
            rec = cls.normalize_record(p, source_engine="Financial Analysis")
            # Attach calculation record if available
            if "calculation_record" in analytics_result and analytics_result["calculation_record"]:
                rec["calculation_records"] = [analytics_result["calculation_record"]]
            items.append(rec)
        return items

    @classmethod
    def extract_from_comparison_result(cls, comparison_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extracts provenance items from Company Comparison results."""
        if not comparison_result or not isinstance(comparison_result, dict):
            return []
        items = []
        prov_list = comparison_result.get("provenance", [])
        for p in prov_list:
            items.append(cls.normalize_record(p, source_engine="Company Comparison"))
        return items

    @classmethod
    def extract_from_intelligence_result(cls, intel_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extracts multi-year trend and pattern provenance from Stage 7 Intelligence results."""
        if not intel_result or not isinstance(intel_result, dict):
            return []
        items = []
        # Check trend results
        for comp, metrics in intel_result.get("trend_results", {}).items():
            for m_name, t_data in metrics.items():
                prov_list = t_data.get("provenance", [])
                calc_recs = t_data.get("calculation_records", [])
                for p in prov_list:
                    rec = cls.normalize_record(p, source_engine="Risk & Trends (Intelligence)")
                    rec["calculation_records"] = calc_recs
                    items.append(rec)
        return items

    @classmethod
    def extract_from_risk_result(cls, risk_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extracts atomic deterioration and composite pattern provenance from Stage 8 Risk results."""
        if not risk_result or not isinstance(risk_result, dict):
            return []
        items = []
        for comp, prof in risk_result.get("company_profiles", {}).items():
            # Active signals
            for s in prof.get("active_signals", []):
                prov_list = s.get("provenance", [])
                calc_recs = s.get("calculation_records", [])
                for p in prov_list:
                    rec = cls.normalize_record(p, source_engine="Risk & Trends (Risk)")
                    rec["calculation_records"] = calc_recs
                    items.append(rec)
        return items

    @classmethod
    def get_session_evidence_catalog(cls) -> Dict[str, List[Dict[str, Any]]]:
        """
        Collects all available provenance records across recent queries in session state.
        Returns dictionary grouped by module source.
        """
        catalog: Dict[str, List[Dict[str, Any]]] = {}

        # 1. Ask Documents / RAG
        rag_res = AppState.get_last_query_result()
        if rag_res:
            rag_items = cls.extract_from_rag_response(rag_res)
            if rag_items:
                catalog["Ask Documents (RAG)"] = rag_items

        # 2. Financial Analysis
        ana_res = AppState.get_last_analysis_result()
        if ana_res:
            ana_items = cls.extract_from_analytics_result(ana_res)
            if ana_items:
                catalog["Financial Analysis"] = ana_items

        # 3. Company Comparison
        comp_res = AppState.get_last_comparison_result()
        if comp_res:
            comp_items = cls.extract_from_comparison_result(comp_res)
            if comp_items:
                catalog["Company Comparison"] = comp_items

        # 4. Stage 7 Intelligence
        intel_res = AppState.get_last_intelligence_result()
        if intel_res:
            intel_items = cls.extract_from_intelligence_result(intel_res)
            if intel_items:
                catalog["Risk & Trends (Intelligence)"] = intel_items

        # 5. Stage 8 Risk Intelligence
        risk_res = AppState.get_last_risk_result()
        if risk_res:
            risk_items = cls.extract_from_risk_result(risk_res)
            if risk_items:
                catalog["Risk & Trends (Risk)"] = risk_items

        return catalog

    @classmethod
    def get_corpus_evidence(cls, company: str, year: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Directly loads audited disclosures and corpus chunks for target enterprise and year.
        """
        items: List[Dict[str, Any]] = []
        audited = get_audited_reference_evidence(company)
        for a in audited:
            rec = cls.normalize_record(a, source_engine="Audited Reference Disclosures")
            if year is None or rec.get("financial_year") == year or rec.get("document_year") == year:
                items.append(rec)

        corpus_chunks = load_company_corpus_chunks(company)
        for c in corpus_chunks:
            rec = cls.normalize_record(c, source_engine="Form 10-K Filing Corpus")
            if year is None or rec.get("financial_year") == year or rec.get("document_year") == year:
                items.append(rec)

        return items

    @classmethod
    def filter_evidence(
        cls,
        source_origin: Optional[str] = None,
        company: Optional[str] = None,
        financial_year: Optional[Union[int, str]] = None,
        search_query: Optional[str] = None
    ) -> List[EvidenceRecord]:
        """Filters evidence items across session queries and corpus."""
        session_catalog = cls.get_session_evidence_catalog()

        # Determine base candidate items
        raw_items: List[EvidenceRecord] = []
        if source_origin == "Direct Corpus Audit":
            target_comp = company if company and company != "All Companies" else "Apple"
            raw_items = [cls.normalize_record(x) for x in cls.get_corpus_evidence(target_comp)]
        elif source_origin and source_origin in session_catalog:
            raw_items = [cls.normalize_record(x) for x in session_catalog[source_origin]]
        else:
            # All Modules or unspecified
            for mod_items in session_catalog.values():
                raw_items.extend([cls.normalize_record(x) for x in mod_items])
            # If session catalog is empty, populate from corpus so initial audit center is populated
            if not raw_items:
                target_comp = company if company and company != "All Companies" else "Apple"
                raw_items = [cls.normalize_record(x) for x in cls.get_corpus_evidence(target_comp)]

        results: List[EvidenceRecord] = []
        q = search_query.strip().lower() if search_query and search_query.strip() else None
        target_yr = None
        if financial_year and str(financial_year).strip() not in ("All Years", "", "None"):
            try:
                target_yr = int(str(financial_year).strip())
            except ValueError:
                target_yr = None

        for item in raw_items:
            rec = EvidenceRecord(item)

            # Filter by company
            if company and company != "All Companies":
                rec_comp = str(rec.get("company", "")).strip().lower()
                if rec_comp != company.strip().lower():
                    continue

            # Filter by financial year
            if target_yr is not None:
                item_fy = rec.get("financial_year")
                item_dy = rec.get("document_year")
                match_yr = False
                try:
                    if int(item_fy) == target_yr:
                        match_yr = True
                except (ValueError, TypeError):
                    pass
                try:
                    if int(item_dy) == target_yr:
                        match_yr = True
                except (ValueError, TypeError):
                    pass
                if not match_yr:
                    continue

            # Filter by search query
            if q:
                searchable = " ".join([
                    str(rec.get("company", "")),
                    str(rec.get("metric", "")),
                    str(rec.get("raw_token", "")),
                    str(rec.get("section", "")),
                    str(rec.get("source_file", "")),
                    str(rec.get("chunk_id", "")),
                    str(rec.get("text", ""))
                ]).lower()
                if q not in searchable:
                    continue

            results.append(rec)

        return results

