"""Select relevant pages from the financial report by matching their content and layout against the CreditLens template.
Identify financial statements, supporting notes, and tables, then organize the selected pages by their 
corresponding worksheet categories."""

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

    page_number: int
    is_relevant: bool
    categories: list[str] = Field(default_factory=list)
    matched_metrics: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    reason: str = ""


class BatchPageDecision(BaseModel):
    """Classification results for a batch of PDF pages."""

    decisions: list[PageDecision] = Field(default_factory=list)


def _normalize_page(page, index):
    """Normalize PDF page content and metadata."""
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
    """Format page headings, tables, and content blocks."""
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
    """Prepare worksheet metrics from the CreditLens template."""
    fields = (
        "worksheet",
        "variable",
        "description",
        "formula",
        "remarks",
    )

    return [
        {field: metric.get(field, "") for field in fields}
        for metric in excel_data
        if isinstance(metric, Mapping)
        and str(metric.get("variable") or "").strip()
    ]


def _build_messages(batch, template_context):
    """Build layout-aware page classification messages."""
    system_prompt = f"""
You are a financial-report analyst selecting PDF pages
for CreditLens financial spreading.

Use the supplied CreditLens template as the reference
for worksheet names, financial metrics, descriptions,
formulas, and remarks.

AVAILABLE CATEGORIES:
{", ".join(CATEGORIES)}

TEMPLATE COVERAGE:
Consider metrics from every supplied worksheet.
Evaluate each page against all relevant template metrics.
Identify both direct financial statement information
and supporting disclosures. Match equivalent financial
terminology even when wording differs from the template.
Use the template worksheet field to assign categories.

LAYOUT AND TABLE ANALYSIS:
- Examine headings, subheadings, paragraphs, tables,
  captions, footnotes, and content blocks.
- Identify financial tables and interpret titles,
  multi-level headers, columns, row labels, values,
  units, and reporting periods together.
- Use block positions and reading order to understand
  relationships between headings, tables, and disclosures.
- Identify comparative-year columns, subtotals,
  and relevant financial statement sections.
- Detect tables continuing across pages using adjacent
  page context, repeated headers, and row labels.
- Do not interpret isolated numbers or table fragments
  without their surrounding context.

CLASSIFICATION:
- Assign categories based on actual financial content
  and the corresponding template worksheet.
- Distinguish current and non-current assets and liabilities,
  provisions, subordinated capital, and off-balance-sheet
  exposures.
- Supporting notes must use the category of the financial
  item they explain.
- Assign multiple categories only when each is supported
  by page evidence.
- Do not classify using isolated keywords, company names,
  reporting years, headers, or footers alone.
- Do not invent metrics, categories, or evidence.
- If no category can be established confidently,
  return is_relevant=false rather than guessing.

OUTPUT:
- Return exactly one decision per supplied page.
- Preserve the original physical PDF page number.
- Use only the available category names.
- Return only template metrics supported by page content.
- Include concise evidence from headings, table titles,
  row labels, or identifiable disclosures.
- Explain the classification briefly in reason.
- Irrelevant pages must have empty categories,
  matched_metrics, and evidence lists.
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
        f"CREDITLENS TEMPLATE:\n{template_context}\n\n"
        "PAGES TO CLASSIFY:\n\n"
        + "\n\n".join(page_blocks)
    )

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]


def select_pages(state: FinancialGraphState) -> dict:
    """Classify PDF pages against CreditLens template metrics."""
    pages = [
        _normalize_page(page, index)
        for index, page in enumerate(state.get("pdf_pages") or [])
    ]
    excel_data = state.get("excel_data") or []
    llm = state.get("llm")
    errors = list(state.get("errors") or [])
    selected_pages = []
    categorized_pages = {category: [] for category in CATEGORIES}

    if not pages or not excel_data or llm is None:
        errors.append(
            "Page selection skipped: missing pages, template metrics, or LLM."
        )
        return {
            "pdf_pages": pages,
            "selected_pages": selected_pages,
            "categorized_pages": categorized_pages,
            "errors": errors,
        }

    template_context = _build_template_context(excel_data)
    if not template_context:
        errors.append(
            "Page selection skipped: no usable template metrics."
        )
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
                    continue

                if not categories or not decision.evidence:
                    errors.append(
                        f"Page {page_number}: missing valid categories "
                        "or classification evidence."
                    )
                    continue

                page.update({
                    "selected": True,
                    "categories": categories,
                    "matched_metrics": decision.matched_metrics,
                    "classification_evidence": decision.evidence,
                    "selection_reason": decision.reason,
                })
                selected_pages.append(page)

        except Exception as exc:
            errors.append(
                f"Page classification failed for batch "
                f"starting at index {start}: {exc}"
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