
"""Select relevant annual-report pages for financial spreading."""

from collections.abc import Mapping
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState


CATEGORIES = [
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

BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 10000
MAX_LAYOUT_CHARACTERS = 12000
MAX_CONTEXT_CHARACTERS = 1500


class PageDecision(BaseModel):
    """Classification result for one PDF page."""

    page_number: int = Field(description="Original physical PDF page number.")
    is_relevant: bool = Field(description="Whether the page is useful for financial spreading.")
    categories: List[str] = Field(default_factory=list)
    matched_metrics: List[str] = Field(default_factory=list)
    reason: str = Field(description="Reason for the classification.")


class BatchPageDecision(BaseModel):
    """Classification results for a batch of PDF pages."""

    decisions: List[PageDecision] = Field(default_factory=list)


def _normalize_page(page, index):
    """Normalize PDF page data and preserve available layout."""

    if isinstance(page, Mapping):
        record = dict(page)
        metadata = record.get("metadata") or {}
        text = record.get("text") or record.get("page_content", "")
    else:
        record = {}
        metadata = getattr(page, "metadata", {}) or {}
        text = getattr(page, "page_content", "")

    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}

    try:
        page_number = int(record.get("page_number") or metadata.get("page_number"))
    except (TypeError, ValueError):
        try:
            page_number = int(metadata.get("page", index)) + 1
        except (TypeError, ValueError):
            page_number = index + 1

    record.update({
        "page_number": page_number,
        "text": str(text or ""),
        "page_content": str(text or ""),
        "metadata": {**metadata, "page_number": page_number},
        "layout": record.get("layout") or {},
    })
    return record


def _format_layout(page):
    """Format headings, tables, and blocks for page classification."""

    layout = page.get("layout") or {}
    sections = []

    for heading in layout.get("headings", []):
        if isinstance(heading, Mapping):
            heading = heading.get("text", "")
        if heading:
            sections.append(f"HEADING: {heading}")

    for table_index, table in enumerate(layout.get("tables", []), 1):
        if not isinstance(table, Mapping):
            continue

        sections.append(f"TABLE {table_index}")

        if table.get("title"):
            sections.append(f"TITLE: {table['title']}")

        if table.get("headers"):
            sections.append("COLUMNS: " + " | ".join(map(str, table["headers"])))

        for row in table.get("rows", []):
            if isinstance(row, Mapping):
                row = [f"{key}: {value}" for key, value in row.items()]
            sections.append("ROW: " + " | ".join(map(str, row)))

    for block in layout.get("blocks", []):
        if isinstance(block, Mapping):
            text = str(block.get("text") or "").strip()
            block_type = str(block.get("type") or "text").upper()
            bbox = block.get("bbox")

            if text:
                position = f" [POSITION: {bbox}]" if bbox else ""
                sections.append(f"{block_type}: {text}{position}")

    return "\n".join(sections)[:MAX_LAYOUT_CHARACTERS]


def _build_template_context(excel_data):
    return [
        {
            "worksheet": metric.get("worksheet", ""),
            "variable": metric.get("variable", ""),
            "description": metric.get("description", ""),
            "remarks": metric.get("remarks", ""),
        }
        for metric in excel_data
        if str(metric.get("variable") or "").strip()
    ]


def _build_messages(batch, template_context):
    system_prompt = f"""
You are a financial-report analyst selecting pages for CreditLens
financial spreading.

Classify each PDF page using extracted text, headings, table structure,
financial years, block positions, adjacent page context, and template metrics.

Do not rely only on exact keyword matches.

For every page:
- Determine whether it is relevant to financial spreading.
- Assign applicable categories from: {", ".join(CATEGORIES)}.
- Identify clearly supported template metrics.
- Explain the decision using page evidence.
- Preserve the original physical page number.
- Return exactly one decision per page.

Layout interpretation:
- Use headings to identify statement and note sections.
- Interpret table headers, financial years, row labels, and numeric values together.
- Identify comparative financial information.
- Use block positions when available to understand reading order.
- Identify tables continuing from adjacent pages.
- Do not classify isolated numbers without context.

Retain relevant financial statements, supporting notes, numeric tables,
accounting policies, and continuation pages.

Do not classify unrelated management commentary, marketing, or governance
content merely because it contains financial terminology.

Do not invent categories, metrics, or evidence. If a page is irrelevant,
return is_relevant=false and an empty categories list.

Category guidance:
- income_statement: profit/loss and comprehensive-income statements.
- balance_sheet: statement of financial position.
- cash_flow: cash-flow statements.
- changes_in_equity: statements of changes in equity.
- notes_income_statement, notes_balance_sheet, notes_cash_flow:
  supporting financial statement notes.
- accounting_policies: accounting policies relevant to financial figures.
- financial_summary: selected financial information and multi-year summaries.
- company_metadata: reporting entity information.
- auditor_report: independent auditor's report.
- other_financial_notes: other material financial disclosures.
- financial_continuation: continuation of relevant statements or tables.
"""

    page_blocks = []

    for item in batch:
        page = item["page"]
        layout = _format_layout(page) or "No structured layout available."

        page_blocks.append(
            f"PAGE {page['page_number']}\n"
            f"PREVIOUS PAGE:\n{item['previous']}\n"
            f"NEXT PAGE:\n{item['next']}\n"
            f"PAGE TEXT:\n{page['text'][:MAX_PAGE_CHARACTERS]}\n"
            f"PAGE LAYOUT:\n{layout}"
        )

    human_prompt = (
        f"CREDITLENS TEMPLATE METRICS:\n{template_context}\n\n"
        "PAGES TO CLASSIFY:\n\n" + "\n\n".join(page_blocks)
    )

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def select_pages_llm(state: FinancialGraphState) -> dict:
    """Classify PDF pages and organize relevant pages by category."""

    errors = list(state.get("errors", []))
    pages = [
        _normalize_page(page, index)
        for index, page in enumerate(state.get("pdf_pages", []))
    ]
    excel_data = state.get("excel_data", []) or []
    llm = state.get("llm")

    empty_categories = {category: [] for category in CATEGORIES}

    if not pages or not excel_data or llm is None:
        if not pages:
            errors.append("Page selection received no PDF pages.")
        elif not excel_data:
            errors.append("CreditLens template metrics are missing.")
        else:
            errors.append("Page classification LLM is unavailable.")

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
        errors.append("No usable CreditLens template variables found.")
        return {
            "pdf_pages": pages,
            "selected_pages": [],
            "categorized_pages": empty_categories,
            "llm_page_decisions": [],
            "review_pages": pages,
            "errors": errors,
        }

    structured_llm = (
        llm.bind(temperature=0)
        .with_structured_output(BatchPageDecision)
        .with_retry(wait_exponential_jitter=True, stop_after_attempt=3)
    )

    selected_pages = []
    review_pages = []
    page_decisions = []

    for start in range(0, len(pages), BATCH_SIZE):
        batch = []

        for index in range(start, min(start + BATCH_SIZE, len(pages))):
            page = pages[index]

            if not page["text"].strip():
                page.update({"selected": False, "selection_status": "review"})
                review_pages.append(page)
                errors.append(f"Page {page['page_number']} has no extracted text.")
                continue

            batch.append({
                "page": page,
                "previous": pages[index - 1]["text"][:MAX_CONTEXT_CHARACTERS] if index else "",
                "next": pages[index + 1]["text"][:MAX_CONTEXT_CHARACTERS] if index + 1 < len(pages) else "",
            })

        if not batch:
            continue

        try:
            response = structured_llm.invoke(
                _build_messages(batch, template_context)
            )

            expected = {item["page"]["page_number"] for item in batch}
            decisions = {}

            for decision in response.decisions:
                number = decision.page_number
                decisions.setdefault(number, []).append(decision)

            for item in batch:
                page = item["page"]
                number = page["page_number"]
                matches = decisions.get(number, [])

                if len(matches) != 1 or number not in expected:
                    page.update({"selected": False, "selection_status": "review"})
                    review_pages.append(page)
                    errors.append(f"Page {number}: invalid or missing LLM decision.")
                    continue

                decision = matches[0]
                categories = list(dict.fromkeys(
                    category.strip().lower()
                    for category in decision.categories
                    if category.strip().lower() in CATEGORIES
                ))

                decision_data = decision.model_dump()
                decision_data["categories"] = categories
                page_decisions.append(decision_data)

                page.update({
                    "selected": bool(decision.is_relevant and categories),
                    "categories": categories,
                    "matched_metrics": decision.matched_metrics,
                    "selection_reason": decision.reason,
                })

                if page["selected"]:
                    page["selection_status"] = "selected"
                    selected_pages.append(page)
                else:
                    page["selection_status"] = "not_relevant"

        except Exception as exc:
            errors.append(
                f"Page classification failed for batch beginning at "
                f"page {batch[0]['page']['page_number']}: {exc}"
            )

            for item in batch:
                page = item["page"]
                page.update({"selected": False, "selection_status": "review"})
                review_pages.append(page)

    selected_pages.sort(key=lambda page: page["page_number"])
    review_pages.sort(key=lambda page: page["page_number"])
    page_decisions.sort(key=lambda item: item["page_number"])

    categorized_pages = {category: [] for category in CATEGORIES}

    for page in selected_pages:
        for category in page["categories"]:
            if page["page_number"] not in categorized_pages[category]:
                categorized_pages[category].append(page["page_number"])

    print("Pages received:", len(pages))
    print("Pages selected:", len(selected_pages))
    print("Pages requiring review:", len(review_pages))
    print("Pages with layout data:", sum(bool(page["layout"]) for page in pages))
    print("Categorized pages:", categorized_pages)

    return {
        "pdf_pages": pages,
        "selected_pages": selected_pages,
        "categorized_pages": categorized_pages,
    }


def select_pages(state: FinancialGraphState) -> dict:
    return select_pages_llm(state)
