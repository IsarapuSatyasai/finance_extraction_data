"""Select relevant annual-report pages and group them by financial category.

Use the CreditLens template and an LLM to identify pages containing
information needed for financial spreading.
"""

from collections.abc import Mapping
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


CATEGORY_ORDER = [
    "company_metadata",
    "auditor_report",
    "income_statement",
    "balance_sheet",
    "cash_flow",
    "changes_in_equity",
    "notes_income_statement",
    "notes_balance_sheet",
    "notes_cash_flow",
    "accounting_policies",
    "financial_summary",
    "other_financial_notes",
    "financial_continuation",
]

VALID_CATEGORIES = set(CATEGORY_ORDER)
BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 10000
CONFIDENCE_THRESHOLD = 0.80


class PageDecision(BaseModel):
    """Classification for one physical PDF page."""

    page_number: int = Field(
        description="Original physical PDF page number."
    )
    is_relevant: bool = Field(
        description=(
            "Whether this page contains information useful for "
            "CreditLens financial spreading."
        )
    )
    confidence: float = Field(ge=0, le=1)
    categories: List[str] = Field(
        default_factory=list,
        description=(
            "One or more categories from the supplied category list. "
            "Use financial_continuation for continuation pages."
        ),
    )
    matched_metrics: List[str] = Field(default_factory=list)
    reason: str = Field(
        description="Brief explanation grounded in the page content."
    )


class BatchPageDecision(BaseModel):
    """LLM classifications for a batch of PDF pages."""

    decisions: List[PageDecision] = Field(default_factory=list)


def _to_page_record(page, index):
    """Normalize parser output and preserve its physical page number."""

    if isinstance(page, Mapping):
        record = dict(page)
        metadata = record.get("metadata")
        text = record.get("text")
        if text is None:
            text = record.get("page_content", "")
    else:
        record = {}
        metadata = getattr(page, "metadata", None)
        text = getattr(page, "page_content", "")

    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}

    def to_int(value):
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    page_number = to_int(record.get("page_number"))
    metadata_page = to_int(metadata.get("page"))
    metadata_page_number = to_int(metadata.get("page_number"))

    if page_number is not None and page_number >= 1:
        pass
    elif metadata_page is not None and metadata_page >= 0:
        page_number = metadata_page + 1
    elif metadata_page_number is not None and metadata_page_number >= 1:
        page_number = metadata_page_number
    else:
        page_number = index + 1

    text = str(text or "")
    metadata["page_number"] = page_number
    record.update({
        "text": text,
        "page_content": text,
        "metadata": metadata,
        "page_number": page_number,
    })
    return record


def _build_template_context(excel_data):
    """Create concise template context for page classification."""

    return [
        {
            "worksheet": str(metric.get("worksheet") or ""),
            "variable": str(metric.get("variable") or ""),
            "description": str(metric.get("description") or ""),
            "remarks": str(metric.get("remarks") or ""),
        }
        for metric in excel_data
        if str(metric.get("variable") or "").strip()
    ]


def _build_messages(batch, template_context):
    """Build the page classification prompt."""

    system_prompt = f"""
You are a financial-report analyst selecting pages for a CreditLens
financial spreading workflow.

Classify every supplied PDF page using the page text, its headings,
table structure, financial years, and the CreditLens template context.
Do not rely only on exact keyword matches. A page can be relevant even
when it uses different terminology from the template.

For each page:
- Decide whether it contains information useful for financial spreading.
- Assign every applicable category from this exact list:
  {", ".join(CATEGORY_ORDER)}
- Identify template metrics that are clearly supported by the page.
- Explain the decision briefly using evidence visible in the page text.
- Preserve the original physical PDF page number.
- Return exactly one decision for each supplied page.

Category guidance:
- income_statement: primary profit/loss or comprehensive-income statements.
- balance_sheet: primary statement of financial position.
- cash_flow: primary cash-flow statements.
- changes_in_equity: statements of changes in equity.
- notes_income_statement, notes_balance_sheet, notes_cash_flow:
  supporting notes and breakdowns related to those statements.
- accounting_policies: policies and accounting bases relevant to reported
  financial figures.
- financial_summary: selected financial information and multi-year summaries.
- company_metadata: company identity and reporting-entity information.
- auditor_report: independent auditor's report and opinion.
- other_financial_notes: other material financial disclosures.
- financial_continuation: a page continuing a relevant statement or table.

Do not classify generic management commentary, marketing, governance,
or unrelated narrative as financial spreading evidence merely because
it contains financial words. Do retain relevant notes, numeric tables,
supporting schedules, and continuation pages even when they do not
repeat a statement title.

Use confidence consistently:
- 0.90-1.00: direct and strong evidence.
- 0.80-0.89: sufficient evidence.
- 0.60-0.79: uncertain; send for review.
- 0.00-0.59: weak evidence; send for review.

Do not invent categories, metrics, or evidence. If the page is not useful,
return is_relevant=false and an empty categories list.
"""

    page_blocks = []
    for page in batch:
        page_blocks.append(
            f"PDF PAGE: {page['page_number']}\n"
            f"PREVIOUS PAGE: {page.get('previous_page_text', '')}\n"
            f"NEXT PAGE: {page.get('next_page_text', '')}\n"
            f"PAGE TEXT:\n{page['text'][:MAX_PAGE_CHARACTERS]}"
        )

    human_prompt = (
        "CREDITLENS TEMPLATE METRICS:\n"
        f"{template_context}\n\n"
        "PAGES TO CLASSIFY:\n\n"
        + "\n\n".join(page_blocks)
    )
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def _normalize_categories(categories):
    """Keep only supported category names and remove duplicates."""

    normalized = []
    for category in categories or []:
        value = str(category).strip().lower()
        if value in VALID_CATEGORIES and value not in normalized:
            normalized.append(value)
    return normalized


def _build_category_index(selected_pages):
    """Return category-to-page-number mapping for downstream nodes."""

    categorized_pages = {
        category: [] for category in CATEGORY_ORDER
    }
    for page in selected_pages:
        for category in page.get("categories", []):
            page_numbers = categorized_pages.setdefault(category, [])
            page_number = page["page_number"]
            if page_number not in page_numbers:
                page_numbers.append(page_number)
    return categorized_pages


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Classify report pages and organize relevant pages by category."""

    errors = list(state.get("errors", []))
    raw_pages = state.get("pdf_pages", [])
    excel_data = state.get("excel_data", []) or []
    llm = state.get("llm")

    pages = [
        _to_page_record(page, index)
        for index, page in enumerate(raw_pages)
    ]
    empty_categories = {
        category: [] for category in CATEGORY_ORDER
    }

    if not pages:
        errors.append("Page selection received no PDF pages.")
        return {
            "pdf_pages": [],
            "selected_pages": [],
            "categorized_pages": empty_categories,
            "llm_page_decisions": [],
            "review_pages": [],
            "errors": errors,
        }

    if not excel_data:
        errors.append(
            "Page selection requires CreditLens template metrics "
            "in excel_data."
        )
        return {
            "pdf_pages": pages,
            "selected_pages": [],
            "categorized_pages": empty_categories,
            "llm_page_decisions": [],
            "review_pages": pages,
            "errors": errors,
        }

    if llm is None:
        errors.append(
            "Page classification could not run because the LLM is unavailable."
        )
        return {
            "pdf_pages": pages,
            "selected_pages": [],
            "categorized_pages": empty_categories,
            "llm_page_decisions": [],
            "review_pages": pages,
            "errors": errors,
        }

    template_context = _build_template_context(excel_data)
    if not template_context:
        errors.append(
            "Page classification found no usable template variables."
        )
        return {
            "pdf_pages": pages,
            "selected_pages": [],
            "categorized_pages": empty_categories,
            "llm_page_decisions": [],
            "review_pages": pages,
            "errors": errors,
        }

    deterministic_llm = (
        llm.bind(temperature=0)
        if callable(getattr(llm, "bind", None))
        else llm
    )
    structured_llm = (
        deterministic_llm.with_structured_output(BatchPageDecision)
        .with_retry(
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )
    )

    selected_pages = []
    review_pages = []
    page_decisions = []

    for start in range(0, len(pages), BATCH_SIZE):
        batch_pages = pages[start:start + BATCH_SIZE]
        batch = []

        for page_index, page in enumerate(batch_pages, start=start):
            page_text = page["text"].strip()
            if not page_text:
                page["selected"] = False
                page["selection_status"] = "review"
                review_pages.append(page)
                errors.append(
                    f"Page {page['page_number']} has no extracted text."
                )
                continue

            previous_text = (
                pages[page_index - 1]["text"][:1500]
                if page_index > 0 else ""
            )
            next_text = (
                pages[page_index + 1]["text"][:1500]
                if page_index + 1 < len(pages) else ""
            )
            batch.append({
                "page_number": page["page_number"],
                "text": page_text,
                "previous_page_text": previous_text,
                "next_page_text": next_text,
                "page_record": page,
            })

        if not batch:
            continue

        try:
            response = structured_llm.invoke(
                _build_messages(batch, template_context)
            )
            expected_numbers = {
                item["page_number"] for item in batch
            }
            counts = {}
            decision_map = {}

            for decision in response.decisions:
                number = decision.page_number
                counts[number] = counts.get(number, 0) + 1
                if number in expected_numbers:
                    decision_map[number] = decision

            for item in batch:
                page = item["page_record"]
                number = item["page_number"]
                decision = decision_map.get(number)

                if decision is None or counts.get(number) != 1:
                    page["selected"] = False
                    page["selection_status"] = "review"
                    review_pages.append(page)
                    errors.append(
                        f"Page {number}: no unique valid LLM decision returned."
                    )
                    continue

                categories = _normalize_categories(decision.categories)
                decision_data = decision.model_dump()
                decision_data["categories"] = categories
                page_decisions.append(decision_data)

                page.update({
                    "selected": False,
                    "categories": categories,
                    "matched_metrics": decision.matched_metrics,
                    "selection_reason": decision.reason,
                    "llm_confidence": decision.confidence,
                })

                if decision.confidence < CONFIDENCE_THRESHOLD:
                    page["selection_status"] = "review"
                    review_pages.append(page)
                elif decision.is_relevant and categories:
                    page["selected"] = True
                    page["selection_status"] = "selected"
                    selected_pages.append(page)
                else:
                    page["selection_status"] = "not_relevant"

        except Exception as exc:
            errors.append(
                f"Page classification failed for batch beginning at "
                f"page {batch[0]['page_number']}: {exc}"
            )
            for item in batch:
                page = item["page_record"]
                page["selected"] = False
                page["selection_status"] = "review"
                review_pages.append(page)

    selected_pages.sort(key=lambda page: page["page_number"])
    review_pages.sort(key=lambda page: page["page_number"])
    page_decisions.sort(key=lambda item: item["page_number"])
    categorized_pages = _build_category_index(selected_pages)

    print("Pages received:", len(pages))
    print("Pages selected:", len(selected_pages))
    print("Pages requiring review:", len(review_pages))
    print(
        "Selected page numbers:",
        [page["page_number"] for page in selected_pages],
    )
    print("Categorized pages:", categorized_pages)

    return {
        "pdf_pages": pages,
        "selected_pages": selected_pages,
        "categorized_pages": categorized_pages,
        "llm_page_decisions": page_decisions,
        "review_pages": review_pages,
        "errors": errors,
    }


def select_pages(state: FinancialGraphState) -> dict:
    """Compatibility entry point used by the existing graph workflow."""

    return select_pages_llm(state)
