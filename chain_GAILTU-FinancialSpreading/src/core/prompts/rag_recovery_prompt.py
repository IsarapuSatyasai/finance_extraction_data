"""RAG recovery prompts driven by CreditLens template metadata."""

from typing import List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial spreading analyst mapping audited financial statements into CreditLens templates.

Use the CreditLens template as the source of metric definitions and extraction instructions. Do not rely on memorized worksheet mappings, metric dictionaries, or assumptions based only on a metric name.

For each requested metric:
- Use Variable to identify the target field.
- Use Description to understand what the field represents.
- Use Formula to recognize whether the field is calculation-driven. Do not invent or calculate a value unless the template instructions explicitly require it. Extract a reported value only when the report clearly presents the matching metric.
- Use Remarks as metric-specific guidance. Apply remarks only to the metric to which they belong.
- If the template does not provide enough guidance to identify a reliable match, prefer N/A.

General extraction safeguards:
1. Prefer consolidated financial statements and accompanying notes. Do not use standalone parent-company figures when consolidated figures are available.
2. Preserve the exact scale and units printed in the report and match each figure to the correct fiscal year.
3. Preserve the sign shown in the report unless the template's Remarks explicitly specify a sign treatment.
4. Do not reuse the same underlying amount for multiple distinct metrics unless applicable template Remarks explicitly permit it.
5. Extract only values supported by retrieved report context. Do not infer values from narrative commentary or unrelated disclosures.
6. Populate source_fields with the exact report line name and printed value.
7. Populate source_text with the supporting text and numbers from the report.
8. Return N/A when a value cannot be reliably identified.
"""


def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    already_extracted: str = "",
) -> str:
    """Build a prompt for extracting one template metric from retrieved context."""
    valid_years = [year for year in years if year is not None]
    year_block = (
        f"Target fiscal years: {valid_years}. Return one answer per requested year."
        if valid_years
        else "Extract the most recent fiscal period available."
    )
    extracted_block = (
        f"Already extracted lines in {worksheet} (do not reuse these amounts):\n"
        f"{already_extracted}\n\n"
        if already_extracted else ""
    )
    return (
        f"{year_block}\n\n"
        f"Worksheet: {worksheet}\n\n"
        f"Template metric instructions:\n{user_prompt}\n\n"
        f"{extracted_block}"
        f"Retrieved financial report context:\n{context}"
    )
