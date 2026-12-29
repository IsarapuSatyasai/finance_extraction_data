"""Graph state for financial spreading"""

from typing import Any, Dict, List, Optional
from langchain_openai import AzureChatOpenAI
from typing_extensions import TypedDict


class Metric(TypedDict, total=False):
    worksheet: str
    row_id: Any
    variable: str
    description: Optional[str]
    formula: Optional[str]
    remarks: Optional[str]
    additional_rules: Optional[str]


class FinancialGraphState(TypedDict, total=False):
    # Input
    excel_path: str
    pdf_source: str
    output_path: str
    pdf_file_name: str

    # Parsed document and template
    excel_data: List[Metric]
    pdf_pages: List[Dict[str, Any]]
    source_language: str

    # Page selection
    selected_pages: List[Dict[str, Any]]
    categorized_pages: Dict[str, List[int]]
    llm_page_decisions: List[Dict[str, Any]]
    review_pages: List[Dict[str, Any]]

    # LLM
    llm: Optional[AzureChatOpenAI]

    # Extraction results
    original_answers: List[Dict[str, Any]]
    refined_answers: List[Dict[str, Any]]
    answers: List[Dict[str, Any]]
    years: List[Optional[int]]
    answers_by_year: Dict[Optional[int], List[Dict[str, Any]]]

    # RAG
    rag_collection_name: Optional[str]
    use_rag: bool

    # Workflow control
    refinement_attempt: int
    extraction_completed: bool
    errors: List[str]
