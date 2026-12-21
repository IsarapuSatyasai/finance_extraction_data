
"""State schema for experimental LLM page selection."""

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict
from langchain_openai import AzureChatOpenAI


class LLMPageSelectionState(TypedDict, total=False):
    """State shared by the experimental page selection graph."""

    # Inputs
    excel_path: str
    pdf_source: str
    output_path: str
    pdf_file_name: str

    # Shared processing results
    excel_data: List[Dict[str, Any]]
    pdf_pages: List[Any]
    source_language: str
    llm: Optional[AzureChatOpenAI]
    errors: List[str]

    # Existing selector outputs
    selected_pages: List[Dict[str, Any]]
    baseline_selected_pages: List[Dict[str, Any]]
    categorized_pages: Dict[str, List[int]]

    # LLM selector outputs
    llm_selected_pages: List[Dict[str, Any]]
    llm_page_decisions: List[Dict[str, Any]]
    llm_selection_errors: List[str]

    # Comparison output
    page_selection_comparison: Dict[str, Any]
