
"""Select relevant annual-report pages for financial spreading."""

from collections.abc import Mapping

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from graph.graph_state import FinancialGraphState
from nodes.utils.financial_helpers import CATEGORIES

BATCH_SIZE = 4
MAX_PAGE_CHARACTERS = 10000
MAX_LAYOUT_CHARACTERS = 12000
MAX_CONTEXT_CHARACTERS = 1500


class PageDecision(BaseModel):
    """Classification result for an individual PDF page."""

    page_number: int = Field(
        description="Original physical PDF page number."
    )
    is_relevant: bool = Field(
        description="Whether the page supports CreditLens financial spreading."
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
    page_number = record.get("page_number") or metadata.get("page_number")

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
        "metadata": {**metadata, "page_number": page_number},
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
        if text:
            block_type = str(block.get("type") or "text").upper()
            bbox = block.get("bbox")
            position = f" [POSITION: {bbox}]" if bbox else ""
            sections.append(f"{block_type}: {text}{position}")

    return "\n".join(sections)[:MAX_LAYOUT_CHARACTERS]


def _build_template_context(excel_data):
    """Prepare CreditLens template metrics for page classification."""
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
    """Build the LLM classification prompt and page context."""
    system_prompt = f"""
You are an expert financial-report analyst selecting PDF pages
for CreditLens financial spreading.

Classify each page using its text, headings, table structure,
financial years, numeric values, layout, adjacent page context,
and CreditLens template metrics. Do not rely only on keywords.

AVAILABLE CATEGORIES:
{", ".join(CATEGORIES)}

CATEGORY DEFINITIONS:
- report_metadata: Company details, reporting period, currency,
  reporting basis, and general report information.
- fixed_and_non_current_assets: Property, plant and equipment,
  intangible assets, investments, and other non-current assets.
- current_assets: Cash, receivables, inventories, and other
  short-term assets.
- net_worth: Share capital, reserves, retained earnings,
  and other equity components.
- other_risk_bearing_capital: Subordinated debt and other
  capital instruments bearing financial risk.
- provisions: Employee benefit provisions, tax provisions,
  and other provisions.
- long_term_liabilities: Borrowings and other non-current liabilities.
- current_liabilities: Trade payables, short-term borrowings,
  and other current liabilities.
- off_balance_sheet_liabilities: Guarantees, commitments,
  contingent liabilities, and other off-balance-sheet exposures.
- income_statement: Revenue, expenses, operating results,
  profit or loss, and related income statement disclosures.

CLASSIFICATION RULES:
1. Return exactly one decision for every supplied page.
2. Preserve the original physical PDF page number.
3. Assign one or more categories from the available category list.
4. Use the worksheet categories to classify both financial statements
   and their supporting notes. Do not create separate note categories.
5. A page may belong to multiple categories when its content
   supports multiple CreditLens worksheets.
6. Identify template metrics only when supported by page evidence.
7. Use table headers, row labels, financial years, and numeric
   values together when interpreting financial information.
8. Use adjacent pages to identify continued tables and sections.
9. Use template formulas and additional_rules to recognize
   supporting disclosures, but do not treat them as evidence
   that a metric appears on the page.
10. Retain relevant financial statements, supporting notes,
    accounting policies, financial tables, and continuation pages.
11. Exclude unrelated marketing, general commentary, and governance
    content unless it contains material financial information.
12. Do not infer financial values, metrics, or categories.
13. If a page is irrelevant, return is_relevant=false and
    an empty categories list.
14. If a page is relevant, provide at least one valid category.
15. Use only the exact category names provided above.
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


def select_pages(state: FinancialGraphState) -> dict:
    """Classify report pages and return relevant page collections."""
    pages = [
        _normalize_page(page, index)
        for index, page in enumerate(state.get("pdf_pages") or [])
    ]
    excel_data = state.get("excel_data") or []
    llm = state.get("llm")
    errors = list(state.get("errors") or [])
    categorized_pages = {category: [] for category in CATEGORIES}
    selected_pages = []

    if not pages or not excel_data or llm is None:
        errors.append("Page selection skipped: missing pages, template metrics, or LLM.")
        return {
            "pdf_pages": pages,
            "selected_pages": selected_pages,
            "categorized_pages": categorized_pages,
            "errors": errors,
        }

    template_context = _build_template_context(excel_data)
    if not template_context:
        errors.append("Page selection skipped: no usable template metrics.")
        return {
            "pdf_pages": pages,
            "selected_pages": selected_pages,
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
                decisions.setdefault(decision.page_number, []).append(decision)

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
                    errors.append(
                        f"Page {page_number}: relevant page returned no valid category."
                    )
                    continue

                page.update({
                    "selected": bool(decision.is_relevant),
                    "categories": categories,
                    "matched_metrics": decision.matched_metrics,
                    "selection_reason": decision.reason,
                })

                if decision.is_relevant:
                    selected_pages.append(page)

        except Exception as exc:
            errors.append(
                f"Page classification failed for batch starting at "
                f"index {start}: {exc}"
            )

    selected_pages.sort(key=lambda page: page["page_number"])

    for page in selected_pages:
        for category in page["categories"]:
            categorized_pages[category].append(page["page_number"])

    print("Selected pages:", selected_pages)
    print("Category list:", categorized_pages)

    return {
        "pdf_pages": pages,
        "selected_pages": selected_pages,
        "categorized_pages": categorized_pages,
        "errors": errors,
    }