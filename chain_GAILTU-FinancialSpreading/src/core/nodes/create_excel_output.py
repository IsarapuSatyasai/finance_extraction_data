
"""Create template-aligned financial spreading Excel output."""

import posixpath

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_writer import excel_write


def _is_missing(value):
    """Check whether a scalar value is missing."""
    if value is None:
        return True

    try:
        result = pd.isna(value)
        return bool(result) if not hasattr(result, "__len__") else False
    except (TypeError, ValueError):
        return False


def _safe_source_fields(value):
    """Convert source fields into a consistent list."""
    if isinstance(value, (list, tuple)):
        return [
            str(item)
            for item in value
            if not _is_missing(item)
        ]

    if _is_missing(value):
        return []

    return [str(value)]


def _safe_text(value):
    """Convert a value to text while handling missing values."""
    if _is_missing(value):
        return ""

    return str(value)


def _format_rag_chunks(chunks):
    """Format retrieved evidence for the Excel output."""
    if not isinstance(chunks, (list, tuple)):
        return ""

    parts = []

    for index, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            continue

        page = chunk.get("page_number", "?")
        content = _safe_text(chunk.get("content")).strip()

        if not content:
            continue

        if len(content) > 1500:
            content = content[:1500] + "..."

        parts.append(
            f"[Chunk {index} | Page {page}]\n{content}"
        )

    return "\n\n---\n\n".join(parts)


def _get_metric_answer(answers, worksheet, variable):
    """Find the extracted answer for a template metric."""
    if not isinstance(answers, (list, tuple)):
        return {}

    return next(
        (
            answer
            for answer in answers
            if isinstance(answer, dict)
            and answer.get("worksheet") == worksheet
            and answer.get("variable") == variable
        ),
        {},
    )


def _resolve_output_path(output_path, pdf_file_name):
    """Resolve a directory or complete workbook output path."""
    output_path = str(output_path or "").strip()
    pdf_file_name = str(pdf_file_name or "").strip()

    if not output_path:
        raise ValueError("Output path is not configured.")

    if output_path.lower().endswith(".xlsx"):
        return output_path

    pdf_basename = posixpath.basename(
        pdf_file_name.rstrip("/")
    )

    if pdf_basename.lower().endswith(".pdf"):
        pdf_basename = pdf_basename[:-4]

    if pdf_basename.startswith("InputData"):
        pdf_basename = pdf_basename[len("InputData"):]

    output_name = pdf_basename.strip() or "financial_spreading"
    output_name += ".xlsx"

    return posixpath.join(
        output_path.rstrip("/"),
        output_name,
    )


def _get_years(state, answers_by_year):
    """Get reporting years from the graph state or extracted answers."""
    years = state.get("years") or []

    if not years:
        years = [
            year
            for year in answers_by_year
            if year is not None
        ]

    valid_years = set()

    for year in years:
        if year is None:
            continue

        try:
            valid_years.add(int(year))
        except (TypeError, ValueError):
            continue

    if not valid_years and None in answers_by_year:
        return [None]

    return sorted(valid_years, reverse=True)

def create_excel_output(state: FinancialGraphState):
    """Prepare metric answers for the original CreditLens workbook."""
    excel_data = state.get("excel_data") or []
    answers_by_year = state.get("answers_by_year") or {}
    output_path = state.get("output_path", "")
    template_path = state.get("excel_path", "")
    pdf_file_name = state.get("pdf_file_name", "")
    errors = list(state.get("errors") or [])

    if not isinstance(excel_data, (list, tuple)) or not excel_data:
        return {
            "output_excel": "",
            "errors": errors + ["No template metrics available."],
        }

    if not isinstance(answers_by_year, dict):
        return {
            "output_excel": "",
            "errors": errors + [
                "Invalid answers_by_year state."
            ],
        }

    if not template_path:
        return {
            "output_excel": "",
            "errors": errors + [
                "Original CreditLens template path is missing."
            ],
        }

    try:
        resolved_output = _resolve_output_path(
            output_path,
            pdf_file_name,
        )
        years = _get_years(state, answers_by_year)

        metric_rows = []

        for metric in excel_data:
            if not isinstance(metric, dict):
                continue

            worksheet = str(metric.get("worksheet") or "").strip()
            variable = str(metric.get("variable") or "").strip()

            if not worksheet or not variable:
                continue

            row = {
                "worksheet": worksheet,
                "row_id": metric.get("row_id"),
                "variable": variable,
                "answers": {},
            }

            for year in years:
                match = _get_metric_answer(
                    answers_by_year.get(year, []),
                    worksheet,
                    variable,
                )

                row["answers"][year] = {
                    "answer": _safe_text(
                        match.get("answer") or "N/A"
                    ),
                    "page_number": match.get("page_number", -1),
                    "source_fields": _safe_source_fields(
                        match.get("source_fields")
                    ),
                    "source_link": _safe_text(
                        match.get("source_link") or "N/A"
                    ),
                    "source_text": _safe_text(
                        match.get("source_text")
                    ),
                }

            metric_rows.append(row)

        if not metric_rows:
            raise ValueError("No valid metric rows were prepared.")

        print(f"Creating Excel output: {resolved_output}")
        print(f"Template metrics: {len(metric_rows)}")
        print(f"Years: {years}")

        status = excel_write(
            metrics=metric_rows,
            template_path=template_path,
            output_path=resolved_output,
            years=years,
        )

        if not status:
            raise ValueError("Excel writer returned an empty status.")

        print(status)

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