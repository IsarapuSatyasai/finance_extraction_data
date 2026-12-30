"""Create template-aligned financial spreading Excel output."""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_writer import excel_write


def _safe_source_fields(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [str(value)]


def _safe_text(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def _format_rag_chunks(chunks):
    """Format retrieved evidence for the Excel output."""
    if not isinstance(chunks, (list, tuple)):
        return ""

    parts = []

    for index, chunk in enumerate(chunks, 1):
        if not isinstance(chunk, dict):
            continue

        page = chunk.get("page_number", "?")
        content = str(chunk.get("content") or "").strip()

        if not content:
            continue

        if len(content) > 1500:
            content = content[:1500] + "..."

        parts.append(f"[Chunk {index} | Page {page}]\n{content}")

    return "\n\n---\n\n".join(parts)


def _get_metric_answer(answers, worksheet, variable):
    """Find the extracted answer for a template metric."""
    return next(
        (
            answer
            for answer in answers
            if answer.get("worksheet") == worksheet
            and answer.get("variable") == variable
        ),
        {},
    )


def create_excel_output(state: FinancialGraphState):
    """Write extracted financial metrics to the output workbook."""
    excel_data = state.get("excel_data", []) or []
    answers_by_year = state.get("answers_by_year", {}) or {}
    output_path = state.get("output_path", "")
    pdf_file_name = state.get("pdf_file_name", "")
    errors = list(state.get("errors", []) or [])

    if not excel_data:
        return {
            "output_excel": "",
            "errors": errors + [
                "No template metrics available for Excel output."
            ],
        }

    output_name = (
        pdf_file_name.removeprefix("InputData").removesuffix(".pdf")
        + ".xlsx"
    )
    output_excel = output_path.rstrip("/") + "/" + output_name

    years = sorted(
        [year for year in state.get("years", []) if year is not None],
        reverse=True,
    )

    if not years:
        years = sorted(
            [year for year in answers_by_year if year is not None],
            reverse=True,
        )

    if not years and None in answers_by_year:
        years = [None]

    worksheet_dict = {}

    for metric in excel_data:
        worksheet = metric.get("worksheet")
        variable = metric.get("variable")

        if not worksheet or not variable:
            continue

        row = {"variable": variable}

        for year in years:
            year_answers = answers_by_year.get(year, [])
            match = _get_metric_answer(
                year_answers,
                worksheet,
                variable,
            )

            prefix = f"{year}_" if year is not None else ""
            chunks = match.get("retrieved_chunks", [])

            row[f"{prefix}answer"] = match.get("answer", "N/A")
            row[f"{prefix}page_number"] = match.get("page_number", -1)
            row[f"{prefix}source_fields"] = _safe_source_fields(
                match.get("source_fields")
            )
            row[f"{prefix}formula"] = _safe_text(
                match.get("formula")
            )
            row[f"{prefix}source_link"] = _safe_text(
                match.get("source_link") or "N/A"
            )
            row[f"{prefix}rag_chunk"] = _format_rag_chunks(chunks)
            row[f"{prefix}source_text"] = _safe_text(
                match.get("source_text")
            )

        worksheet_dict.setdefault(worksheet, []).append(row)

    worksheet_dict = {
        worksheet: pd.DataFrame(rows)
        for worksheet, rows in worksheet_dict.items()
    }

    try:
        print(f"Creating Excel output: {output_excel}")
        print(f"Template metrics: {len(excel_data)}")
        print(f"Years: {years}")
        print(f"Worksheets: {list(worksheet_dict.keys())}")

        status = excel_write(
            dataframes=worksheet_dict,
            output_path=output_excel,
        )

        return {
            "output_excel": status,
            "errors": errors,
        }

    except Exception as exc:
        error = f"Error writing Excel output: {exc}"
        print(error)

        return {
            "output_excel": "",
            "errors": errors + [error],
        }
