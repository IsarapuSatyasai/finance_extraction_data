"""Select relevant annual report pages using an LLM in batches."""

from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


BATCH_SIZE = 8
MAX_PAGE_CHARACTERS = 12000
CONFIDENCE_THRESHOLD = 0.80


class PageDecision(BaseModel):
    """Structured decision for one annual report page."""

    page_number: int = Field(
        description="Original physical PDF page number."
    )
    is_relevant: bool = Field(
        description="Whether the page is relevant to financial spreading."
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description="Confidence in the page selection decision."
    )
    categories: List[str] = Field(
        default_factory=list,
        description=(
            "Relevant categories such as income_statement, "
            "balance_sheet, cash_flow, notes, accounting_policies, "
            "auditor_report, or company_metadata."
        )
    )
    matched_metrics: List[str] = Field(
        default_factory=list,
        description="CreditLens template variables supported by this page."
    )
    reason: str = Field(
        description="Explanation based on the actual page content."
    )


class BatchPageSelectionDecision(BaseModel):
    """Structured decisions for a batch of PDF pages."""

    decisions: List[PageDecision] = Field(
        description="One independent decision for every supplied PDF page."
    )


def _get_page_number(page_record: Dict[str, Any], index: int) -> int:
    """Get the original physical PDF page number."""

    page_number = page_record.get("page_number")
    if page_number is not None:
        try:
            return int(page_number)
        except (TypeError, ValueError):
            pass

    metadata = page_record.get("metadata") or {}
    if isinstance(metadata, dict):
        metadata_number = metadata.get("page_number")
        if metadata_number is not None:
            try:
                return int(metadata_number)
            except (TypeError, ValueError):
                pass

        metadata_page = metadata.get("page")
        if metadata_page is not None:
            try:
                return int(metadata_page) + 1
            except (TypeError, ValueError):
                pass

    return index + 1


def _get_page_record(page: Any) -> tuple[Dict[str, Any], str]:
    """Normalize a LangChain Document or dictionary page."""

    if isinstance(page, dict):
        page_record = dict(page)
        page_text = (
            page.get("text")
            or page.get("page_content")
            or page.get("content")
            or ""
        )
    else:
        metadata = getattr(page, "metadata", {}) or {}
        page_record = {"metadata": metadata}
        page_text = getattr(page, "page_content", "") or ""

    return page_record, str(page_text).strip()


def _build_template_context(excel_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prepare CreditLens metrics for the LLM."""

    metrics = []

    for metric in excel_data:
        variable = str(metric.get("variable") or "").strip()
        if not variable:
            continue

        metrics.append({
            "worksheet": metric.get("worksheet", ""),
            "variable": variable,
            "description": metric.get("description", ""),
            "formula": metric.get("formula", ""),
            "remarks": metric.get("remarks", ""),
        })

    return metrics


def _build_messages(
    batch_content: List[Dict[str, Any]],
    template_metrics: List[Dict[str, Any]],
) -> List[Any]:
    """Build the LLM prompt for a batch of PDF pages."""

    system_prompt = """
You are an expert financial document analyst.

Determine whether each annual report PDF page is relevant
to extracting information for a CreditLens financial spreading
template.

Evaluate every page independently using the supplied
CreditLens metrics and the actual page content.

Consider:
- Income statements and profit and loss information
- Balance sheets and financial position
- Cash flow statements
- Changes in equity
- Financial statement notes
- Accounting policies relevant to financial figures
- Auditor reports
- Company information relevant to the financial report

Consider tables, financial figures, explanatory notes, and
continuation pages.

Do not select a page merely because it contains generic
financial terminology.

A page can be relevant even when its terminology differs
from the CreditLens variable names, provided its context
supports the financial information required.

Do not invent information that is absent from the page.
If evidence is unclear, do not confidently classify it as relevant.

Evaluate each supplied page separately. Do not combine
the decisions of multiple pages.

Return exactly one decision for each supplied page.
Preserve the original PDF page number in every decision.
"""

    pages_text = "\n\n".join(
        f"""
PDF PAGE NUMBER: {item["page_number"]}

PAGE CONTENT:
{item["text"]}
"""
        for item in batch_content
    )

    human_prompt = f"""
CreditLens template metrics:
{template_metrics}

Evaluate the following PDF pages independently:

{pages_text}
"""

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Select relevant PDF pages using the connected LLM in batches."""

    llm = state.get("llm")
    pdf_pages = state.get("pdf_pages", []) or []
    excel_data = state.get("excel_data", []) or []
    errors = list(state.get("errors", []) or [])

    if llm is None:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["LLM is not available. Run connect_llm first."],
        }

    if not pdf_pages:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No parsed PDF pages were provided."],
        }

    if not excel_data:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No CreditLens template metrics were provided."],
        }

    template_metrics = _build_template_context(excel_data)
    if not template_metrics:
        return {
            "selected_pages": [],
            "llm_page_decisions": [],
            "errors": errors + ["No usable CreditLens template metrics were provided."],
        }

    structured_llm = (
        llm.with_structured_output(BatchPageSelectionDecision)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )

    selected_pages = []
    page_decisions = []

    for start in range(0, len(pdf_pages), BATCH_SIZE):
        batch_pages = pdf_pages[start:start + BATCH_SIZE]
        batch_content = []

        for index, page in enumerate(batch_pages, start=start):
            page_record, full_text = _get_page_record(page)
            page_number = _get_page_number(page_record, index)

            if not full_text:
                errors.append(
                    f"Page {page_number}: No text available for evaluation."
                )
                continue

            batch_content.append({
                "page_number": page_number,
                "text": full_text[:MAX_PAGE_CHARACTERS],
                "full_text": full_text,
                "page_record": page_record,
            })

        if not batch_content:
            continue

        try:
            response = structured_llm.invoke(
                _build_messages(batch_content, template_metrics)
            )
            decisions = response.decisions

            decision_map = {
                decision.page_number: decision
                for decision in decisions
            }
            expected_page_numbers = {
                item["page_number"] for item in batch_content
            }
            returned_page_numbers = set(decision_map)

            missing_pages = expected_page_numbers - returned_page_numbers
            unexpected_pages = returned_page_numbers - expected_page_numbers

            if missing_pages:
                errors.append(
                    f"Batch starting at page {batch_content[0]['page_number']}: "
                    f"Missing decisions for pages {sorted(missing_pages)}."
                )

            if unexpected_pages:
                errors.append(
                    f"Batch starting at page {batch_content[0]['page_number']}: "
                    f"Unexpected page numbers {sorted(unexpected_pages)}."
                )

            for item in batch_content:
                page_number = item["page_number"]
                decision = decision_map.get(page_number)
                if decision is None:
                    continue

                decision_data = decision.model_dump()
                page_record = item["page_record"]
                categories = decision.categories or []
                matched_metrics = decision.matched_metrics or []

                page_record.update({
                    "page_number": page_number,
                    "text": item["full_text"],
                    "page_content": item["full_text"],
                    "categories": categories,
                    "matched_metrics": matched_metrics,
                    "llm_selected": decision.is_relevant,
                    "llm_confidence": decision.confidence,
                    "llm_categories": categories,
                    "llm_matched_metrics": matched_metrics,
                    "llm_selection_reason": decision.reason,
                })

                page_decisions.append(decision_data)

                if (
                    decision.is_relevant
                    and decision.confidence >= CONFIDENCE_THRESHOLD
                ):
                    selected_pages.append(page_record)

                print(
                    f"Page {page_number}: "
                    f"selected={decision.is_relevant}, "
                    f"confidence={decision.confidence}"
                )

        except Exception as exc:
            errors.append(
                f"Batch starting at page {batch_content[0]['page_number']} "
                f"failed: {exc}"
            )

    selected_pages.sort(key=lambda page: page["page_number"])
    page_decisions.sort(key=lambda decision: decision["page_number"])

    print("Batch size:", BATCH_SIZE)
    print("Total PDF pages:", len(pdf_pages))
    print("LLM requests:", (len(pdf_pages) + BATCH_SIZE - 1) // BATCH_SIZE)
    print("LLM evaluated pages:", len(page_decisions))
    print("LLM selected page count:", len(selected_pages))
    print(
        "LLM selected page numbers:",
        [page["page_number"] for page in selected_pages],
    )

    return {
        "selected_pages": selected_pages,
        "llm_page_decisions": page_decisions,
        "errors": errors,
    }


# """Select relevant annual report pages using an LLM in batches."""

# from typing import List

# from langchain_core.messages import HumanMessage, SystemMessage
# from pydantic import BaseModel, Field

# from graph.llm_page_selection_state import LLMPageSelectionState


# BATCH_SIZE = 4
# MAX_PAGE_CHARACTERS = 12000
# CONFIDENCE_THRESHOLD = 0.70


# class PageDecision(BaseModel):
#     """Structured decision for one annual report page."""

#     page_number: int = Field(
#         description="Original physical PDF page number."
#     )
#     is_relevant: bool = Field(
#         description="Whether the page is relevant to financial spreading."
#     )
#     confidence: float = Field(
#         ge=0,
#         le=1,
#         description="Confidence in the page selection decision."
#     )
#     categories: List[str] = Field(
#         default_factory=list,
#         description=(
#             "Relevant categories such as income_statement, "
#             "balance_sheet, cash_flow, notes, accounting_policies, "
#             "auditor_report, or company_metadata."
#         )
#     )
#     matched_metrics: List[str] = Field(
#         default_factory=list,
#         description="CreditLens template variables supported by this page."
#     )
#     reason: str = Field(
#         description="Explanation based on the actual page content."
#     )


# class BatchPageSelectionDecision(BaseModel):
#     """Structured decisions for a batch of PDF pages."""

#     decisions: List[PageDecision] = Field(
#         description="One independent decision for every supplied PDF page."
#     )


# def _get_page_number(page, index):
#     """Get the physical PDF page number."""

#     if page.get("page_number") is not None:
#         try:
#             return int(page["page_number"])
#         except (TypeError, ValueError):
#             pass

#     metadata = page.get("metadata", {})

#     if isinstance(metadata, dict):
#         page_number = metadata.get("page_number")

#         if page_number is not None:
#             try:
#                 return int(page_number)
#             except (TypeError, ValueError):
#                 pass

#         metadata_page = metadata.get("page")

#         if metadata_page is not None:
#             try:
#                 return int(metadata_page) + 1
#             except (TypeError, ValueError):
#                 pass

#     return index + 1


# def _build_template_context(excel_data):
#     """Prepare CreditLens metrics for the LLM."""

#     metrics = []

#     for metric in excel_data:
#         variable = str(metric.get("variable") or "").strip()

#         if not variable:
#             continue

#         metrics.append({
#             "worksheet": metric.get("worksheet", ""),
#             "variable": variable,
#             "description": metric.get("description", ""),
#             "formula": metric.get("formula", ""),
#             "remarks": metric.get("remarks", ""),
#         })

#     return metrics


# def _build_messages(batch_content, template_metrics):
#     """Build the LLM prompt for a batch of PDF pages."""

#     system_prompt = """
# You are an expert financial document analyst.

# Determine whether each annual report PDF page is relevant
# to extracting information for a CreditLens financial spreading
# template.

# Evaluate every page independently using the supplied
# CreditLens metrics and the actual page content.

# Consider:
# - Income statements and profit and loss information
# - Balance sheets and financial position
# - Cash flow statements
# - Changes in equity
# - Financial statement notes
# - Accounting policies relevant to financial figures
# - Auditor reports
# - Company information relevant to the financial report

# Consider tables, financial figures, explanatory notes, and
# continuation pages.

# Do not select a page merely because it contains generic
# financial terminology.

# A page can be relevant even when its terminology differs
# from the CreditLens variable names, provided its context
# supports the financial information required.

# Do not invent information that is absent from the page.
# If evidence is unclear, do not confidently classify it as relevant.

# Evaluate each supplied page separately. Do not combine
# the decisions of multiple pages.

# Return exactly one decision for each supplied page.
# Preserve the original PDF page number in every decision.
# """

#     pages_text = "\n\n".join(
#         f"""
# PDF PAGE NUMBER: {item["page_number"]}

# PAGE CONTENT:
# {item["text"]}
# """
#         for item in batch_content
#     )

#     human_prompt = f"""
# CreditLens template metrics:
# {template_metrics}

# Evaluate the following PDF pages independently:

# {pages_text}
# """

#     return [
#         SystemMessage(content=system_prompt),
#         HumanMessage(content=human_prompt),
#     ]


# def select_pages_llm(state: LLMPageSelectionState) -> dict:
#     """Select relevant PDF pages using the connected LLM in batches."""

#     llm = state.get("llm")
#     pdf_pages = state.get("pdf_pages", [])
#     excel_data = state.get("excel_data", [])
#     errors = []

#     if llm is None:
#         return {
#             "llm_selected_pages": [],
#             "llm_page_decisions": [],
#             "llm_selection_errors": [
#                 "LLM is not available. Run connect_llm first."
#             ],
#         }

#     if not pdf_pages:
#         return {
#             "llm_selected_pages": [],
#             "llm_page_decisions": [],
#             "llm_selection_errors": [
#                 "No parsed PDF pages were provided."
#             ],
#         }

#     if not excel_data:
#         return {
#             "llm_selected_pages": [],
#             "llm_page_decisions": [],
#             "llm_selection_errors": [
#                 "No CreditLens template metrics were provided."
#             ],
#         }

#     template_metrics = _build_template_context(excel_data)

#     structured_llm = llm.with_structured_output(
#         BatchPageSelectionDecision
#     )

#     selected_pages = []
#     page_decisions = []

#     for start in range(0, len(pdf_pages), BATCH_SIZE):
#         batch_pages = pdf_pages[start:start + BATCH_SIZE]
#         batch_content = []

#         for index, page in enumerate(batch_pages, start=start):
#             if isinstance(page, dict):
#                 page_record = dict(page)
#                 page_text = (
#                     page.get("text")
#                     or page.get("page_content")
#                     or ""
#                 )
#             else:
#                 page_record = {
#                     "metadata": getattr(page, "metadata", {}) or {}
#                 }
#                 page_text = getattr(page, "page_content", "") or ""

#             page_number = _get_page_number(page_record, index)
#             page_text = str(page_text).strip()

#             if not page_text:
#                 errors.append(
#                     f"Page {page_number}: No text available for evaluation."
#                 )
#                 continue

#             batch_content.append({
#                 "page_number": page_number,
#                 "text": page_text[:MAX_PAGE_CHARACTERS],
#                 "page_record": page_record,
#             })

#         if not batch_content:
#             continue

#         try:
#             response = structured_llm.invoke(
#                 _build_messages(batch_content, template_metrics)
#             )

#             decisions = response.decisions

#             decision_map = {
#                 decision.page_number: decision
#                 for decision in decisions
#             }

#             expected_page_numbers = {
#                 item["page_number"]
#                 for item in batch_content
#             }

#             returned_page_numbers = set(decision_map)

#             missing_pages = (
#                 expected_page_numbers - returned_page_numbers
#             )
#             unexpected_pages = (
#                 returned_page_numbers - expected_page_numbers
#             )

#             if missing_pages:
#                 errors.append(
#                     f"Batch starting at page "
#                     f"{batch_content[0]['page_number']}: "
#                     f"Missing decisions for pages "
#                     f"{sorted(missing_pages)}."
#                 )

#             if unexpected_pages:
#                 errors.append(
#                     f"Batch starting at page "
#                     f"{batch_content[0]['page_number']}: "
#                     f"Unexpected page numbers "
#                     f"{sorted(unexpected_pages)}."
#                 )

#             for item in batch_content:
#                 page_number = item["page_number"]
#                 page_record = item["page_record"]
#                 decision = decision_map.get(page_number)

#                 if decision is None:
#                     continue

#                 decision_data = decision.model_dump()

#                 page_record.update({
#                     "page_number": page_number,
#                     "text": item["text"],
#                     "page_content": item["text"],
#                     "llm_selected": decision.is_relevant,
#                     "llm_confidence": decision.confidence,
#                     "llm_categories": decision.categories,
#                     "llm_matched_metrics": decision.matched_metrics,
#                     "llm_selection_reason": decision.reason,
#                 })

#                 page_decisions.append(decision_data)

#                 if (
#                     decision.is_relevant
#                     and decision.confidence >= CONFIDENCE_THRESHOLD
#                 ):
#                     selected_pages.append(page_record)

#                 print(
#                     f"Page {page_number}: "
#                     f"selected={decision.is_relevant}, "
#                     f"confidence={decision.confidence}"
#                 )

#         except Exception as exc:
#             errors.append(
#                 f"Batch starting at page "
#                 f"{batch_content[0]['page_number']} failed: {exc}"
#             )

#     selected_pages.sort(key=lambda page: page["page_number"])
#     page_decisions.sort(key=lambda decision: decision["page_number"])

#     print("Batch size:", BATCH_SIZE)
#     print("Total PDF pages:", len(pdf_pages))
#     print("LLM requests:", (len(pdf_pages) + BATCH_SIZE - 1) // BATCH_SIZE)
#     print("LLM evaluated pages:", len(page_decisions))
#     print("LLM selected page count:", len(selected_pages))
#     print(
#         "LLM selected page numbers:",
#         [page["page_number"] for page in selected_pages],
#     )

#     return {
#         "llm_selected_pages": selected_pages,
#         "llm_page_decisions": page_decisions,
#         "llm_selection_errors": errors,
#     }
