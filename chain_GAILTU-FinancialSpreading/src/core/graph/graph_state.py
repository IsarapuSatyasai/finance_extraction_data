
"""Graph state for financial spreading."""

from typing import Any, Optional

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


class RetrievedChunk(TypedDict, total=False):
    content: str
    page_number: int
    chunk_type: str
    similarity_score: float


class FinancialAnswer(TypedDict, total=False):
    worksheet: str
    variable: str
    answer: str
    page_number: int
    source_fields: list[str]
    formula: Optional[str]
    source_text: str
    source_link: str
    retrieved_chunks: list[RetrievedChunk]


class FinancialGraphState(TypedDict, total=False):
    """State shared across the financial spreading workflow."""
    
    # Input files
    excel_path: str
    pdf_source: str
    output_path: str
    output_excel: str
    pdf_file_name: str
    
    # Parsed document and template
    excel_data: list[Metric]
    pdf_pages: list[Any]
    source_language: str
    generated_report_language: str
    
    # Page selection
    selected_pages: list[dict[str, Any]]
    categorized_pages: dict[str, list[int]]
    
    # LLM used for page selection
    llm: Optional[AzureChatOpenAI]
    
    # RAG extraction results
    years: list[Optional[int]]
    answers_by_year: dict[ Optional[int], list[FinancialAnswer]]
    rag_collection_name: Optional[str]
    
    # Workflow status
    extraction_completed: bool
    errors: list[str]