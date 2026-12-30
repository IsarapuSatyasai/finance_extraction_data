"""Select relevant annual-report pages for financial spreading."""

import logging
from collections.abc import Mapping

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState
from nodes.utils.financial_helpers import CATEGORIES

logger = logging.getLogger(__name__)

BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 10000
MAX_LAYOUT_CHARACTERS = 12000
MAX_CONTEXT_CHARACTERS = 1500
FALLBACK_CATEGORY = "other_financial_notes"


class PageDecision(BaseModel):
    """Classification result for an individual PDF page."""

    page_number: int = Field(
        description="Original physical PDF page number."
    )
    is_relevant: bool = Field(
        description="Whether the page is useful for financial spreading."
    )
    categories: list[str] = Field(default_factory=list)
    matched_metrics: list[str] = Field(default_factory=list)
    reason: str = Field(
        description="Evidence supporting the classification."
    )


class BatchPageDecision(BaseModel):
    """Classification results for a batch of PDF pages."""

    decisions: list[PageDecision] = Field(default_factory=list)


def _normalize_page(page, index):
    """Convert a PDF page into a consistent dictionary structure."""
    if isinstance(page, Mapping):
        record = dict(page)
        metadata = record.get("metadata") or {}
        text = record.get("text") or record.get("page_content", "")
    else:
        record = {}
        metadata = getattr(page, "metadata", {}) or {}
        text = getattr(page, "page_content", "")

    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}

    page_number = (
        record.get("page_number")
        or metadata.get("page_number")
    )

    try:
        page_number = int(page_number)
    except (TypeError, ValueError):
        try:
            page_number = int(metadata.get("page", index)) + 1
        except (TypeError, ValueError):
            page_number = index + 1

    text = str(text or "")
    record.update({
        "page_number": page_number,
        "text": text,
        "page_content": text,
        "metadata": {
            **metadata,
            "page_number": page_number,
        },
        "layout": record.get("layout") or {},
    })
    return record


def _format_layout(page):
    """Format headings, tables, and text blocks for classification."""
    layout = page.get("layout") or {}
    sections = []

    for heading in layout.get("headings", []):
        if isinstance(heading, Mapping):
            heading = heading.get("text", "")
        if heading:
            sections.append(f"HEADING: {heading}")

    for index, table in enumerate(layout.get("tables", []), start=1):
        if not isinstance(table, Mapping):
            continue

        sections.append(f"TABLE {index}")

        if table.get("title"):
            sections.append(f"TITLE: {table['title']}")

        if table.get("headers"):
            sections.append(
                "COLUMNS: " + " | ".join(map(str, table["headers"]))
            )

        for row in table.get("rows", []):
            if isinstance(row, Mapping):
                row = [f"{key}: {value}" for key, value in row.items()]
            sections.append("ROW: " + " | ".join(map(str, row)))

    for block in layout.get("blocks", []):
        if not isinstance(block, Mapping):
            continue

        text = str(block.get("text") or "").strip()
        if not text:
            continue

        block_type = str(block.get("type") or "text").upper()
        bbox = block.get("bbox")
        position = f" [POSITION: {bbox}]" if bbox else ""
        sections.append(f"{block_type}: {text}{position}")

    return "\n".join(sections)[:MAX_LAYOUT_CHARACTERS]


def _build_template_context(excel_data):
    """Prepare template metrics to guide page classification."""
    fields = (
        "worksheet",
        "variable",
        "description",
        "formula",
        "remarks",
        "additional_rules",
    )
    return [
        {field: metric.get(field, "") for field in fields}
        for metric in excel_data
        if isinstance(metric, Mapping)
        and str(metric.get("variable") or "").strip()
    ]


def _build_messages(batch, template_context):
    """Build classification instructions and page context."""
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
- Interpret table headers, financial years, row labels, and numeric values.
- Identify comparative financial information.
- Use block positions to understand reading order.
- Identify tables continuing from adjacent pages.
- Do not classify isolated numbers without context.

Retain relevant financial statements, supporting notes, numeric tables,
accounting policies, and continuation pages.

Do not classify unrelated management commentary, marketing, or governance
content merely because it contains financial terminology.

Use template additional_rules and formulas to identify relevant supporting
pages. Do not interpret a rule as evidence that a metric appears on a page.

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
        "PAGES TO CLASSIFY:\n\n"
        + "\n\n".join(page_blocks)
    )
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]



def select_pages_llm(state: FinancialGraphState) -> dict:
    """Classify report pages and return relevant page collections."""
    pages = [
        _normalize_page(page, index)
        for index, page in enumerate(state.get("pdf_pages") or [])
    ]
    excel_data = state.get("excel_data") or []
    llm = state.get("llm")
    errors = list(state.get("errors") or [])
    categorized_pages = {category: [] for category in CATEGORIES}

    if not pages or not excel_data or llm is None:
        if not pages:
            reason = "no PDF pages supplied."
        elif not excel_data:
            reason = "no template metrics supplied."
        else:
            reason = "LLM is unavailable."

        errors.append(f"Page selection skipped: {reason}")
        print(f"Page selection skipped: {reason}")

        return {
            "pdf_pages": pages,
            "selected_pages": [],
            "categorized_pages": categorized_pages,
            "errors": errors,
        }

    template_context = _build_template_context(excel_data)
    if not template_context:
        errors.append(
            "Page selection skipped: no usable template metrics supplied."
        )
        print("Page selection skipped: no usable template metrics supplied.")

        return {
            "pdf_pages": pages,
            "selected_pages": [],
            "categorized_pages": categorized_pages,
            "errors": errors,
        }

    structured_llm = (
        llm.bind(temperature=0)
        .with_structured_output(BatchPageDecision)
        .with_retry(
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )
    )

    selected_pages = []

    for start in range(0, len(pages), BATCH_SIZE):
        batch = []

        for index in range(start, min(start + BATCH_SIZE, len(pages))):
            page = pages[index]
            if not page["text"].strip():
                continue

            batch.append({
                "page": page,
                "previous": (
                    pages[index - 1]["text"][:MAX_CONTEXT_CHARACTERS]
                    if index else ""
                ),
                "next": (
                    pages[index + 1]["text"][:MAX_CONTEXT_CHARACTERS]
                    if index + 1 < len(pages) else ""
                ),
            })

        if not batch:
            continue

        try:
            response = structured_llm.invoke(
                _build_messages(batch, template_context)
            )
            decisions = {}

            for decision in response.decisions:
                decisions.setdefault(decision.page_number, []).append(
                    decision
                )

            for item in batch:
                page = item["page"]
                page_number = page["page_number"]
                matches = decisions.get(page_number, [])

                if len(matches) != 1:
                    errors.append(
                        f"Page {page_number}: expected one classification, "
                        f"received {len(matches)}."
                    )
                    continue

                decision = matches[0]
                categories = list(dict.fromkeys(
                    category.strip().lower()
                    for category in decision.categories
                    if isinstance(category, str)
                    and category.strip().lower() in CATEGORIES
                ))

                if not decision.is_relevant:
                    categories = []
                elif not categories:
                    categories = [FALLBACK_CATEGORY]

                page.update({
                    "selected": bool(decision.is_relevant),
                    "categories": categories,
                    "matched_metrics": decision.matched_metrics,
                    "selection_reason": decision.reason,
                })

                if decision.is_relevant:
                    selected_pages.append(page)

        except Exception as exc:
            logger.exception(
                "Page classification failed for batch starting at index %s.",
                start,
            )
            errors.append(
                f"Page classification failed for batch "
                f"starting at index {start}: {exc}"
            )

    selected_pages.sort(key=lambda page: page["page_number"])

    print("\n" + "=" * 60)
    print("PAGE SELECTION RESULTS")
    print("=" * 60)
    print(f"Total PDF pages: {len(pages)}")
    print(f"Total selected pages: {len(selected_pages)}")

    for page in selected_pages:
        print(
            f"Page {page['page_number']} | "
            f"Categories: {page['categories']} | "
            f"Matched metrics: {page['matched_metrics']}"
        )

    print("\nCategorized pages:")
    for category, page_numbers in categorized_pages.items():
        page_numbers.extend(
            page["page_number"]
            for page in selected_pages
            if category in page["categories"]
        )
        if page_numbers:
            print(f"{category}: {page_numbers}")

    print("=" * 60 + "\n")

    return {
        "pdf_pages": pages,
        "selected_pages": selected_pages,
        "categorized_pages": categorized_pages,
        "errors": errors,
    }

def select_pages(state: FinancialGraphState) -> dict:
    """Run annual-report page classification."""
    return select_pages_llm(state)
