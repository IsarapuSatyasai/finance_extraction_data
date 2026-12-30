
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
    """Write extracted financial metrics to the output workbook."""
    excel_data = state.get("excel_data") or []
    answers_by_year = state.get("answers_by_year") or {}
    output_path = state.get("output_path", "")
    pdf_file_name = state.get("pdf_file_name", "")
    errors = list(state.get("errors") or [])

    if not isinstance(answers_by_year, dict):
        errors.append(
            "Invalid answers_by_year state: expected a dictionary."
        )
        answers_by_year = {}

    if not isinstance(excel_data, (list, tuple)):
        errors.append(
            "Invalid excel_data state: expected a list of metrics."
        )
        excel_data = []

    if not excel_data:
        return {
            "output_excel": "",
            "errors": errors + [
                "No template metrics available for Excel output."
            ],
        }

    try:
        output_excel = _resolve_output_path(
            output_path,
            pdf_file_name,
        )
    except (TypeError, ValueError) as exc:
        return {
            "output_excel": "",
            "errors": errors + [str(exc)],
        }

    years = _get_years(state, answers_by_year)

    worksheet_dict: dict[str, list[dict[str, object]]] = {}

    for metric in excel_data:
        if not isinstance(metric, dict):
            continue

        worksheet = metric.get("worksheet")
        variable = metric.get("variable")

        if _is_missing(worksheet) or _is_missing(variable):
            continue

        worksheet = str(worksheet).strip()
        variable = str(variable).strip()

        if not worksheet or not variable:
            continue

        row: dict[str, object] = {"variable": variable}

        for year in years:
            year_answers = answers_by_year.get(year, [])

            if not year_answers and year is not None:
                year_answers = answers_by_year.get(str(year), [])

            match = _get_metric_answer(
                year_answers,
                worksheet,
                variable,
            )

            prefix = f"{year}_" if year is not None else ""
            chunks = match.get("retrieved_chunks", [])

            row[f"{prefix}answer"] = _safe_text(
                match.get("answer") or "N/A"
            )
            row[f"{prefix}page_number"] = match.get(
                "page_number",
                -1,
            )
            row[f"{prefix}source_fields"] = _safe_source_fields(
                match.get("source_fields")
            )
            row[f"{prefix}formula"] = _safe_text(
                match.get("formula")
            )
            row[f"{prefix}source_link"] = _safe_text(
                match.get("source_link") or "N/A"
            )
            row[f"{prefix}rag_chunk"] = _format_rag_chunks(
                chunks
            )
            row[f"{prefix}source_text"] = _safe_text(
                match.get("source_text")
            )

        worksheet_dict.setdefault(
            worksheet,
            [],
        ).append(row)

    if not worksheet_dict:
        return {
            "output_excel": "",
            "errors": errors + [
                "No valid worksheet metrics were available."
            ],
        }

    try:
        dataframes = {
            worksheet: pd.DataFrame(rows)
            for worksheet, rows in worksheet_dict.items()
        }

        print(f"Creating Excel output: {output_excel}")
        print(f"Template metrics: {len(excel_data)}")
        print(f"Years: {years}")
        print(f"Worksheets: {list(dataframes.keys())}")

        status = excel_write(
            dataframes=dataframes,
            output_path=output_excel,
        )

        if not status:
            raise ValueError(
                "Excel writer did not return a successful output status."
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
