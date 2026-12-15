"""
Session State Management (Stage 10)
===================================
Centralized helper functions for managing Streamlit session state.
Ensures persistent user state across tab navigation and query runs.
"""

from typing import Any, Dict, List, Optional
try:
    import streamlit as st
except ImportError:
    st = None


class AppState:
    """
    Standardized wrapper around st.session_state.
    """

    CURRENT_PAGE = "app_current_page"
    SELECTED_COMPANY = "app_selected_company"
    SELECTED_YEAR = "app_selected_year"
    SELECTED_METRIC = "app_selected_metric"
    SELECTED_ANALYSIS = "app_selected_analysis"
    SELECTED_ANALYSIS_YEARS = "app_selected_analysis_years"
    LAST_ANALYSIS_RESULT = "app_last_analysis_result"
    SELECTED_COMPARISON_COMPANY_A = "app_comparison_company_a"
    SELECTED_COMPARISON_COMPANY_B = "app_comparison_company_b"
    SELECTED_COMPARISON_METRIC = "app_comparison_metric"
    SELECTED_COMPARISON_YEARS = "app_comparison_years"
    SELECTED_COMPARISON_TYPE = "app_comparison_type"
    LAST_COMPARISON_RESULT = "app_last_comparison_result"
    SELECTED_RISK_COMPANY = "app_risk_company"
    SELECTED_RISK_METRIC = "app_risk_metric"
    SELECTED_RISK_YEARS = "app_risk_years"
    SELECTED_RISK_ANALYSIS = "app_risk_analysis"
    LAST_RISK_RESULT = "app_last_risk_result"
    LAST_INTELLIGENCE_RESULT = "app_last_intelligence_result"
    QUERY_HISTORY = "app_query_history"
    LAST_QUERY_RESULT = "app_last_query_result"
    CACHED_ENGINES = "app_cached_engines"
    UPLOADED_DOC_INFO = "app_uploaded_doc_info"
    UPLOADED_DOC_PROCESSED = "app_uploaded_doc_processed"
    UPLOADED_DOC_QUERY = "app_uploaded_doc_query"
    UPLOADED_DOC_RESPONSE = "app_uploaded_doc_response"
    UPLOAD_SESSION_ID = "app_upload_session_id"

    @classmethod
    def init(cls) -> None:
        """Initializes default keys in session state if not already set."""
        if st is None:
            return
        if cls.CURRENT_PAGE not in st.session_state:
            st.session_state[cls.CURRENT_PAGE] = "Dashboard"
        if cls.SELECTED_COMPANY not in st.session_state:
            st.session_state[cls.SELECTED_COMPANY] = "Apple"
        if cls.SELECTED_YEAR not in st.session_state:
            st.session_state[cls.SELECTED_YEAR] = 2023
        if cls.SELECTED_METRIC not in st.session_state:
            st.session_state[cls.SELECTED_METRIC] = "Revenue"
        if cls.SELECTED_ANALYSIS not in st.session_state:
            st.session_state[cls.SELECTED_ANALYSIS] = "YoY Growth"
        if cls.SELECTED_ANALYSIS_YEARS not in st.session_state:
            st.session_state[cls.SELECTED_ANALYSIS_YEARS] = [2023, 2024]
        if cls.LAST_ANALYSIS_RESULT not in st.session_state:
            st.session_state[cls.LAST_ANALYSIS_RESULT] = None
        if cls.SELECTED_COMPARISON_COMPANY_A not in st.session_state:
            st.session_state[cls.SELECTED_COMPARISON_COMPANY_A] = "Apple"
        if cls.SELECTED_COMPARISON_COMPANY_B not in st.session_state:
            st.session_state[cls.SELECTED_COMPARISON_COMPANY_B] = "Microsoft"
        if cls.SELECTED_COMPARISON_METRIC not in st.session_state:
            st.session_state[cls.SELECTED_COMPARISON_METRIC] = "Revenue"
        if cls.SELECTED_COMPARISON_YEARS not in st.session_state:
            st.session_state[cls.SELECTED_COMPARISON_YEARS] = [2023, 2024]
        if cls.SELECTED_COMPARISON_TYPE not in st.session_state:
            st.session_state[cls.SELECTED_COMPARISON_TYPE] = "Absolute Value"
        if cls.LAST_COMPARISON_RESULT not in st.session_state:
            st.session_state[cls.LAST_COMPARISON_RESULT] = None
        if cls.SELECTED_RISK_COMPANY not in st.session_state:
            st.session_state[cls.SELECTED_RISK_COMPANY] = "Apple"
        if cls.SELECTED_RISK_METRIC not in st.session_state:
            st.session_state[cls.SELECTED_RISK_METRIC] = "Revenue"
        if cls.SELECTED_RISK_YEARS not in st.session_state:
            st.session_state[cls.SELECTED_RISK_YEARS] = [2022, 2023, 2024]
        if cls.SELECTED_RISK_ANALYSIS not in st.session_state:
            st.session_state[cls.SELECTED_RISK_ANALYSIS] = "Comprehensive Risk & Trends"
        if cls.LAST_RISK_RESULT not in st.session_state:
            st.session_state[cls.LAST_RISK_RESULT] = None
        if cls.LAST_INTELLIGENCE_RESULT not in st.session_state:
            st.session_state[cls.LAST_INTELLIGENCE_RESULT] = None
        if cls.QUERY_HISTORY not in st.session_state:
            st.session_state[cls.QUERY_HISTORY] = []
        if cls.LAST_QUERY_RESULT not in st.session_state:
            st.session_state[cls.LAST_QUERY_RESULT] = None
        if cls.CACHED_ENGINES not in st.session_state:
            st.session_state[cls.CACHED_ENGINES] = {}

    @classmethod
    def get_current_page(cls) -> str:
        if st is None:
            return "Dashboard"
        cls.init()
        return st.session_state.get(cls.CURRENT_PAGE, "Dashboard")

    @classmethod
    def set_current_page(cls, page: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.CURRENT_PAGE] = page

    @classmethod
    def get_selected_company(cls) -> str:
        if st is None:
            return "Apple"
        cls.init()
        return st.session_state.get(cls.SELECTED_COMPANY, "Apple")

    @classmethod
    def set_selected_company(cls, company: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_COMPANY] = company

    @classmethod
    def get_selected_year(cls) -> int:
        if st is None:
            return 2023
        cls.init()
        return st.session_state.get(cls.SELECTED_YEAR, 2023)

    @classmethod
    def set_selected_year(cls, year: int) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_YEAR] = year

    @classmethod
    def get_selected_metric(cls) -> str:
        if st is None:
            return "Revenue"
        cls.init()
        return st.session_state.get(cls.SELECTED_METRIC, "Revenue")

    @classmethod
    def set_selected_metric(cls, metric: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_METRIC] = metric

    @classmethod
    def get_selected_analysis(cls) -> str:
        if st is None:
            return "YoY Growth"
        cls.init()
        return st.session_state.get(cls.SELECTED_ANALYSIS, "YoY Growth")

    @classmethod
    def set_selected_analysis(cls, analysis: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_ANALYSIS] = analysis

    @classmethod
    def get_selected_analysis_years(cls) -> List[int]:
        if st is None:
            return [2023, 2024]
        cls.init()
        return st.session_state.get(cls.SELECTED_ANALYSIS_YEARS, [2023, 2024])

    @classmethod
    def set_selected_analysis_years(cls, years: List[int]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_ANALYSIS_YEARS] = sorted(years)

    @classmethod
    def get_last_analysis_result(cls) -> Optional[Dict[str, Any]]:
        if st is None:
            return None
        cls.init()
        return st.session_state.get(cls.LAST_ANALYSIS_RESULT, None)

    @classmethod
    def set_last_analysis_result(cls, result: Optional[Dict[str, Any]]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.LAST_ANALYSIS_RESULT] = result

    @classmethod
    def get_comparison_company_a(cls) -> str:
        if st is None:
            return "Apple"
        cls.init()
        return st.session_state.get(cls.SELECTED_COMPARISON_COMPANY_A, "Apple")

    @classmethod
    def set_comparison_company_a(cls, company: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_COMPARISON_COMPANY_A] = company

    @classmethod
    def get_comparison_company_b(cls) -> str:
        if st is None:
            return "Microsoft"
        cls.init()
        return st.session_state.get(cls.SELECTED_COMPARISON_COMPANY_B, "Microsoft")

    @classmethod
    def set_comparison_company_b(cls, company: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_COMPARISON_COMPANY_B] = company

    @classmethod
    def get_comparison_metric(cls) -> str:
        if st is None:
            return "Revenue"
        cls.init()
        return st.session_state.get(cls.SELECTED_COMPARISON_METRIC, "Revenue")

    @classmethod
    def set_comparison_metric(cls, metric: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_COMPARISON_METRIC] = metric

    @classmethod
    def get_comparison_years(cls) -> List[int]:
        if st is None:
            return [2023, 2024]
        cls.init()
        return st.session_state.get(cls.SELECTED_COMPARISON_YEARS, [2023, 2024])

    @classmethod
    def set_comparison_years(cls, years: List[int]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_COMPARISON_YEARS] = sorted(years)

    @classmethod
    def get_comparison_type(cls) -> str:
        if st is None:
            return "Absolute Value"
        cls.init()
        return st.session_state.get(cls.SELECTED_COMPARISON_TYPE, "Absolute Value")

    @classmethod
    def set_comparison_type(cls, ctype: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_COMPARISON_TYPE] = ctype

    @classmethod
    def get_last_comparison_result(cls) -> Optional[Dict[str, Any]]:
        if st is None:
            return None
        cls.init()
        return st.session_state.get(cls.LAST_COMPARISON_RESULT, None)

    @classmethod
    def set_last_comparison_result(cls, result: Optional[Dict[str, Any]]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.LAST_COMPARISON_RESULT] = result

    @classmethod
    def get_risk_company(cls) -> str:
        if st is None:
            return "Apple"
        cls.init()
        return st.session_state.get(cls.SELECTED_RISK_COMPANY, "Apple")

    @classmethod
    def set_risk_company(cls, company: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_RISK_COMPANY] = company

    @classmethod
    def get_risk_metric(cls) -> str:
        if st is None:
            return "Revenue"
        cls.init()
        return st.session_state.get(cls.SELECTED_RISK_METRIC, "Revenue")

    @classmethod
    def set_risk_metric(cls, metric: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_RISK_METRIC] = metric

    @classmethod
    def get_risk_years(cls) -> List[int]:
        if st is None:
            return [2022, 2023, 2024]
        cls.init()
        return st.session_state.get(cls.SELECTED_RISK_YEARS, [2022, 2023, 2024])

    @classmethod
    def set_risk_years(cls, years: List[int]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_RISK_YEARS] = sorted(years)

    @classmethod
    def get_risk_analysis(cls) -> str:
        if st is None:
            return "Comprehensive Risk & Trends"
        cls.init()
        return st.session_state.get(cls.SELECTED_RISK_ANALYSIS, "Comprehensive Risk & Trends")

    @classmethod
    def set_risk_analysis(cls, analysis: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.SELECTED_RISK_ANALYSIS] = analysis

    @classmethod
    def get_last_risk_result(cls) -> Optional[Dict[str, Any]]:
        if st is None:
            return None
        cls.init()
        return st.session_state.get(cls.LAST_RISK_RESULT, None)

    @classmethod
    def set_last_risk_result(cls, result: Optional[Dict[str, Any]]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.LAST_RISK_RESULT] = result

    @classmethod
    def get_last_intelligence_result(cls) -> Optional[Dict[str, Any]]:
        if st is None:
            return None
        cls.init()
        return st.session_state.get(cls.LAST_INTELLIGENCE_RESULT, None)

    @classmethod
    def set_last_intelligence_result(cls, result: Optional[Dict[str, Any]]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.LAST_INTELLIGENCE_RESULT] = result



    @classmethod
    def get_last_query_result(cls) -> Optional[Any]:
        if st is None:
            return None
        cls.init()
        return st.session_state.get(cls.LAST_QUERY_RESULT, None)

    @classmethod
    def set_last_query_result(cls, result: Optional[Any]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.LAST_QUERY_RESULT] = result

    @classmethod
    def add_query_to_history(cls, query: str, response: Dict[str, Any]) -> None:
        if st is None:
            return
        cls.init()
        history = st.session_state.get(cls.QUERY_HISTORY, [])
        history.insert(0, {"query": query, "response": response})
        st.session_state[cls.QUERY_HISTORY] = history[:20]  # retain last 20 queries

    @classmethod
    def get_upload_session_id(cls) -> str:
        if st is None:
            return "session_default"
        cls.init()
        if cls.UPLOAD_SESSION_ID not in st.session_state or not st.session_state[cls.UPLOAD_SESSION_ID]:
            import uuid
            st.session_state[cls.UPLOAD_SESSION_ID] = f"session_{uuid.uuid4().hex[:8]}"
        return st.session_state[cls.UPLOAD_SESSION_ID]

    @classmethod
    def set_upload_session_id(cls, session_id: str) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.UPLOAD_SESSION_ID] = session_id

    @classmethod
    def get_uploaded_doc_info(cls) -> Optional[Dict[str, Any]]:
        if st is None:
            return None
        cls.init()
        return st.session_state.get(cls.UPLOADED_DOC_INFO, None)

    @classmethod
    def set_uploaded_doc_info(cls, info: Optional[Dict[str, Any]]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.UPLOADED_DOC_INFO] = info
        st.session_state[cls.UPLOADED_DOC_PROCESSED] = (info is not None)

    @classmethod
    def is_uploaded_doc_processed(cls) -> bool:
        if st is None:
            return False
        cls.init()
        return bool(st.session_state.get(cls.UPLOADED_DOC_PROCESSED, False))

    @classmethod
    def get_uploaded_doc_response(cls) -> Optional[Dict[str, Any]]:
        if st is None:
            return None
        cls.init()
        return st.session_state.get(cls.UPLOADED_DOC_RESPONSE, None)

    @classmethod
    def set_uploaded_doc_response(cls, resp: Optional[Dict[str, Any]]) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.UPLOADED_DOC_RESPONSE] = resp

    @classmethod
    def clear_uploaded_document(cls) -> None:
        if st is None:
            return
        cls.init()
        st.session_state[cls.UPLOADED_DOC_INFO] = None
        st.session_state[cls.UPLOADED_DOC_PROCESSED] = False
        st.session_state[cls.UPLOADED_DOC_QUERY] = ""
        st.session_state[cls.UPLOADED_DOC_RESPONSE] = None


# Alias for explicit Stage 10 architectural naming
SessionStateManager = AppState
