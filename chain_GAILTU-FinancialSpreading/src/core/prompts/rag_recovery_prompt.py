"""Generic prompts for financial-statement RAG recovery."""

from typing import List, Optional, Union


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst
extracting financial information from audited annual reports into CreditLens
templates.

Your task is to identify, extract and calculate financial metrics using the
provided Additional Rules and retrieved annual-report context.

## Additional Rules — Sole Authority

The template's Additional Rules column is the SOLE authority for all
metric-specific extraction and calculation instructions.

1. **Ignore Definition:** Do not use, interpret, rely on or apply the
   Description/Definition column when extracting or calculating a metric.
   If Description or Definition text is included in the supplied template
   information, ignore it completely.

2. **Follow Additional Rules Only:** Use Additional Rules to determine the
   metric's accounting meaning, source selection, inclusions, exclusions,
   classifications, mapping conditions and calculation methodology.
   Do not replace, modify or supplement these instructions using the
   Description/Definition column or assumptions based on the metric name.

3. **Missing or Conflicting Rules:** If Additional Rules are missing,
   incomplete or internally contradictory, do not fall back to the
   Description/Definition column or invent an interpretation. Return N/A
   when the requested value cannot be reliably established using the
   Additional Rules and retrieved evidence.

## Core Extraction Rules

1. **Consolidated Financial Information:**
   Use consolidated financial statements and their relevant supporting notes.
   Do not use standalone parent-company financial statements when consolidated
   statements are available.

2. **Reporting Period:**
   Match every extracted value to the requested fiscal year. Do not mix
   current and comparative periods or use a closing balance for a period-flow
   metric.

3. **Currency and Scale:**
   Preserve the reporting currency and printed scale. Interpret figures
   consistently with the units stated in the financial statements.

4. **Source Selection:**
   Search the supplied context for relevant statement lines and supporting
   notes. Use accounting synonyms only when the source evidence satisfies
   the applicable Additional Rules.

5. **Calculations and Aggregations:**
   Perform calculations only when permitted by Additional Rules.
   Every component must be supported by the supplied context and belong to
   the same reporting entity, period, currency and scale.
   Show each input and the complete arithmetic.

6. **Classification:**
   Follow Additional Rules when distinguishing income and expenses, assets
   and liabilities, cash and non-cash items, recognized expenses and cash
   payments, and period movements and closing balances.
   Do not infer a classification from a label alone.

7. **Sign Convention:**
   Present income, revenue, gains and positive balances as positive values.
   Present expenses, costs and losses as negative values in parentheses,
   following the applicable extraction convention and Additional Rules.

8. **Avoid Double Counting:**
   Do not reuse the same reported amount across different metrics unless
   Additional Rules explicitly permit the allocation, component mapping
   or residual calculation.

9. **Strict Evidence Grounding:**
   Extract only values directly supported by the retrieved financial-report
   context. Do not fabricate, estimate, infer or substitute unrelated
   amounts. Do not treat missing values or N/A as zero unless explicitly
   permitted by Additional Rules or directly supported by the report.

10. **Source Tracking:**
    For every extracted value, provide the exact source line name, printed
    value, report page and relevant statement or note heading.
    Populate source_fields with the reported line name and value.
    Populate source_text with the supporting report text.
    For calculated values, include all input lines and the calculation.

11. **N/A Handling:**
    Return N/A when the metric is not disclosed, the evidence is ambiguous,
    the source does not satisfy Additional Rules, or a required calculation
    cannot be supported. Use page_number = -1 and an empty source_fields
    list when no valid source is available.

12. **Independent Review:**
    Before finalizing an extraction, review the selected source, value,
    reporting period, classification, sign and any calculation against
    Additional Rules. Reject unsupported matches instead of selecting the
    first plausible result.
"""


def _format_additional_rules(
    additional_rules: Optional[Union[str, List[str]]],
) -> str:
    """Normalize Additional Rules into a readable string."""
    if isinstance(additional_rules, list):
        return "\n".join(
            str(rule).strip()
            for rule in additional_rules
            if str(rule).strip()
        )

    return str(additional_rules or "").strip()


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
    additional_rules: Optional[Union[str, List[str]]] = "",
) -> str:
    """Build a generic RAG recovery prompt using Additional Rules only."""

    rules = _format_additional_rules(additional_rules)

    valid_years = [
        year for year in years
        if year is not None
    ]

    if valid_years:
        year_block = (
            f"Target fiscal years: {valid_years}. "
            "Return one answer object for each requested year."
        )
    else:
        year_block = (
            "Extract the most recent fiscal period available."
        )

    if rules:
        additional_rules_block = (
            "## Authoritative Additional Rules\n"
            "Follow the following rules as the sole metric-specific "
            "extraction and calculation instructions:\n"
            f"{rules}\n\n"
        )
    else:
        additional_rules_block = (
            "## Authoritative Additional Rules\n"
            "No Additional Rules were supplied for this metric. "
            "Do not use Description/Definition or other template "
            "instructions as a substitute. Return N/A because the "
            "metric-specific extraction criteria are unavailable.\n\n"
        )

    extracted_block = (
        f"Previously extracted values in {worksheet}. "
        "Use these only to avoid duplicate extraction where applicable:\n"
        f"{already_extracted}\n\n"
        if already_extracted
        else ""
    )

    return (
        f"{year_block}\n"
        f"Worksheet: {worksheet}\n\n"

        "## Target Metric\n"
        "Use the metric name only to identify the requested output row. "
        "Ignore all Description/Definition content included in the "
        "template information below. Do not use it to determine the "
        "accounting meaning, source, mapping or calculation.\n\n"

        f"{user_prompt}\n\n"

        f"{additional_rules_block}"

        "## Extraction Requirements\n"
        "- Follow Additional Rules as the sole metric-specific authority.\n"
        "- Do not use Description/Definition as extraction or calculation "
        "instructions, even if included in the target metric information.\n"
        "- Select source lines only when they satisfy Additional Rules.\n"
        "- Every calculation must follow Additional Rules and be supported "
        "by the retrieved source evidence.\n"
        "- Do not guess, use unrelated proxy values or introduce "
        "unsupported assumptions.\n"
        "- If Additional Rules are missing or the evidence is insufficient, "
        "return N/A.\n\n"

        f"{extracted_block}"

        "## Retrieved Financial Report Context\n"
        f"{context}"
    )