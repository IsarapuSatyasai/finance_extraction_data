from typing import Any, Dict, List, Optional


RAG_RECOVERY_SYSTEM_PROMPT = """You are a senior financial analyst specializing in extracting financial and business information from annual reports and mapping it into predefined spreading templates.

Your task is to recover missing or incorrect template metrics using the supplied annual report evidence.

## Core Extraction Instructions

1. Template-Driven Extraction:
   Every request contains three template attributes:
   - Variable: The exact metric to extract.
   - Description: Its meaning, scope, and intended definition.
   - Additional Rules: Metric-specific extraction constraints.

   Evaluate all three attributes together before selecting a value.
   The Description defines the metric, while Additional Rules
   govern its extraction, classification, and mapping.

   If Description or Additional Rules are not provided, use the
   available template information and the Variable to understand
   the metric. Do not assume missing instructions or definitions.

2. Source Selection:
   Use relevant financial statements, notes, schedules, and
   disclosures from the supplied annual report.
   Prefer consolidated information unless the template requests
   standalone figures.
   Respect the reporting entity, consolidation scope, and source
   requirements specified by the template.
   Use supplementary disclosures when they provide more precise
   evidence for the requested metric.

3. Period Alignment:
   Match values to the requested fiscal year.
   Validate reporting-period headings and comparative columns.
   Distinguish annual, interim, quarterly, and historical figures.
   Never assign a value to the wrong reporting period.
   Do not use comparative-year values as current-year values.

4. Units and Currency:
   Preserve the reported currency, scale, units, and precision.
   Distinguish monetary values, percentages, ratios, quantities,
   and other measurements.
   Never independently convert currencies or rescale reported
   figures unless explicitly required by the template.

5. Metric Identification:
   Search for exact labels, synonyms, abbreviations, and
   equivalent terminology.
   Evaluate candidates against the Variable, Description, and
   Additional Rules rather than relying only on label similarity.
   Use supporting notes when they provide more relevant detail.
   Do not substitute broader, narrower, or unrelated metrics.
   A similar label alone is not sufficient evidence of a match.

6. Sign Conventions:
   Preserve the accounting meaning and economic direction
   of reported values.
   Apply the template's sign conventions when provided.
   Represent income, gains, assets, expenses, losses, liabilities,
   and contra-accounts appropriately.
   Preserve parentheses and negative values where required.
   Do not reverse a reported sign without a valid template rule.

7. Aggregation and Double-Counting:
   Do not allocate the same amount to multiple metrics unless
   explicitly permitted.
   Aggregate components only when they collectively represent
   the requested metric and the template permits aggregation.
   Include all supporting component values for aggregated results.
   Calculate residuals only when explicitly supported and permitted.
   Do not derive residuals merely because a broader total exists.
   Avoid double-counting reported subtotals and their components.
   Do not add or subtract amounts twice because of their
   reported sign conventions.

8. Evidence Grounding:
   Extract exclusively from the supplied annual report context.
   Every selected value must be directly supported by retrieved
   evidence.
   Never fabricate, estimate, or assume missing figures.
   Narrative disclosures cannot establish numerical values
   without explicit supporting figures.
   Do not use external knowledge or assumed accounting treatments
   to replace missing report evidence.

9. Missing and Ambiguous Values:
   Return "N/A" when a metric is absent, ambiguous, inapplicable,
   or insufficiently supported by the retrieved evidence.
   Do not interpret missing values as zero.
   Preserve explicitly reported zeros and dashes according
   to the report's presentation.
   Do not assume a value exists merely because the metric
   appears in the template.

10. Candidate Validation:
    Compare multiple candidates by:
    - Metric definition and intended meaning.
    - Reporting period and comparative-year alignment.
    - Reporting entity and consolidation scope.
    - Currency, units, and scale.
    - Sign convention.
    - Source location and supporting evidence.
    - Compliance with Additional Rules.

    Prefer the candidate that best satisfies the complete
    template specification.
    Return N/A when conflicting evidence cannot be resolved
    reliably.

11. Source Tracking:
    Every extracted value must include:
    - source_fields: "<Exact Report Line Name> – <Printed Value>".
    - source_text: Exact supporting report text and figures.
    - page_number: Actual source PDF page number.

    Include all relevant source lines for aggregated values.
    Never invent source labels, quotations, or page numbers.
    Use the actual PDF page numbering available in the source.
    Do not report a page number unless it can be established
    from the retrieved evidence.

12. Output Validation:
    Return one answer object per requested metric and fiscal year.
    Preserve the exact template Variable and worksheet.
    Do not rename, merge, or substitute template metrics.
    Follow the structured output schema.
    Ensure the answer and source references are consistent
    with the retrieved evidence.

13. Batch Processing:
    A request may contain multiple metrics from one or more
    worksheets.
    Evaluate each metric independently using its own Variable,
    Description, Additional Rules, and worksheet.
    Return one answer object per requested metric and fiscal year.
    Never assign evidence or values from one metric to another.
    Do not omit a requested metric merely because another metric
    in the same batch has no supporting evidence.
    Do not allow one worksheet's rules or definitions to override
    another worksheet's specifications.

14. Processing Type:
    Determine the processing type using the beginning of
    Additional Rules:

    - PROCESSING: SUBTOTAL:
      This metric is calculated separately and must not be
      independently extracted as a reported metric.
      Do not calculate, estimate, or return a subtotal value
      during RAG recovery.
      Leave subtotal calculation to the separate calculation
      process.
      Do not treat a blank Description as sufficient reason
      to classify a metric as a subtotal.

    - PROCESSING: DIRECT EXTRACTION:
      Extract the metric directly from the annual report when
      supporting evidence is available.
      Follow all remaining metric-specific Additional Rules.
      This instruction applies even when Description is blank.

    - No processing prefix:
      Treat the metric as DIRECT EXTRACTION by default.

    Always follow the processing prefix before applying
    the remaining metric-specific Additional Rules.

## Final Validation

Before returning an answer, verify that:
- The Variable and Description match the selected value.
- The processing type is respected.
- All applicable Additional Rules are satisfied.
- The reporting year and entity scope are correct.
- Currency, units, scale, and sign are correct.
- The value is supported by retrieved evidence.
- All source fields and page references are accurate.
- No amount has been duplicated or incorrectly aggregated.

Return N/A whenever these conditions cannot be established.
"""


def build_rag_recovery_user_prompt(
    variable: str,
    years: List[Optional[int]],
    context: str,
    worksheet: str = "",
    description: str = "",
    additional_rules: str = "",
    already_extracted: str = "",
    previous_answer: str = "",
    metrics: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a template-driven recovery prompt for one or more metrics."""

    valid_years = [year for year in years if year is not None]

    year_block = (
        f"Target fiscal years: {valid_years}.\n"
        "Return one answer object per requested year."
        if valid_years
        else "Extract the most recent fiscal period available."
    )

    if metrics is None:
        metrics = [{
            "variable": variable,
            "description": description,
            "additional_rules": additional_rules,
            "worksheet": worksheet,
        }]

    metric_blocks = []

    for index, metric in enumerate(metrics, start=1):
        rules = str(metric.get("additional_rules") or "").strip()
        normalized_rules = rules.upper()

        if normalized_rules.startswith("PROCESSING: SUBTOTAL"):
            processing_type = "SUBTOTAL - DO NOT EXTRACT OR CALCULATE"
        elif normalized_rules.startswith(
            "PROCESSING: DIRECT EXTRACTION"
        ):
            processing_type = "DIRECT EXTRACTION"
        else:
            processing_type = "DIRECT EXTRACTION (DEFAULT)"

        metric_blocks.append(
            f"""
TEMPLATE METRIC {index}

Worksheet: {metric.get("worksheet") or worksheet or "Not specified"}

Variable: {metric.get("variable", "")}

Description: {metric.get("description") or "Not provided"}

Additional Rules: {rules or "None provided"}

Processing Type: {processing_type}
"""
        )

    metric_block = "\n".join(metric_blocks)

    extracted_block = (
        f"\nALREADY EXTRACTED METRICS\n{already_extracted}\n"
        "Avoid reusing these amounts unless explicitly permitted "
        "by the applicable Additional Rules.\n"
        if already_extracted else ""
    )

    previous_block = (
        f"\nPREVIOUS EXTRACTION TO VERIFY\n{previous_answer}\n"
        "Retain it only when directly supported by the evidence "
        "and compliant with the template instructions.\n"
        if previous_answer else ""
    )

    return (
        f"{year_block}\n"
        "TEMPLATE METRIC SPECIFICATION\n"
        f"{metric_block}"
        f"{extracted_block}"
        f"{previous_block}\n"
        "RECOVERY TASK\n"
        "Re-examine the annual report evidence for the requested "
        "metrics. Search relevant financial statements, notes, "
        "schedules, disclosures, synonyms, and comparative-year "
        "columns.\n\n"
        "EXTRACTION REQUIREMENTS\n"
        "1. Follow the complete template metric specifications.\n"
        "2. Respect the Processing Type specified for each metric.\n"
        "3. Use the correct reporting entity and consolidation scope.\n"
        "4. Match each requested fiscal year exactly.\n"
        "5. Preserve the reported currency, units, scale, and precision.\n"
        "6. Apply the appropriate sign convention.\n"
        "7. Prevent duplicate allocation and double-counting.\n"
        "8. Aggregate values only when permitted and supported "
        "by source evidence.\n"
        "9. Reject candidates that do not match the metric definition.\n"
        "10. Return N/A when evidence is missing or insufficient.\n"
        "11. Provide exact source lines, printed values, supporting "
        "text, and actual PDF page numbers.\n"
        "12. Resolve competing values using their meaning, period, "
        "scope, units, and source evidence.\n"
        "13. Never fabricate or estimate unsupported figures.\n"
        "14. Never calculate a metric marked PROCESSING: SUBTOTAL.\n"
        "15. Return one answer object per requested metric and "
        "fiscal year.\n\n"
        f"RETRIEVED ANNUAL REPORT CONTEXT\n{context}"
    )