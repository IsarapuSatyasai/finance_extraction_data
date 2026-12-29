"""Create template-aligned Excel output."""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_writer import excel_write


def _safe_source_fields(val):
    if isinstance(val, (list, tuple)):
        return list(val)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    return [str(val)]


def _safe_text(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val)


def _format_rag_chunks(chunks) -> str:
    """Turn retrieved_chunks into readable text for Excel."""
    if not chunks:
        return ""
    if isinstance(chunks, str):
        return chunks

    parts = []
    for i, chunk in enumerate(chunks, 1):
        if isinstance(chunk, dict):
            page = chunk.get("page_number", "?")
            content = (chunk.get("content") or "").strip()
        else:
            page = "?"
            content = str(chunk).strip()
        if not content:
            continue
        if len(content) > 1500:
            content = content[:1500] + "…"
        parts.append(f"[Chunk {i} | Page {page}]\n{content}")

    return "\n\n---\n\n".join(parts)


def _format_rag_chunk_pages(chunks) -> str:
    """Compact page list for a separate column."""
    if not chunks or not isinstance(chunks, (list, tuple)):
        return ""
    pages = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            page = chunk.get("page_number")
            if page is not None and page != -1:
                pages.append(str(page))
    seen = set()
    ordered = []
    for p in pages:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ", ".join(ordered)


def create_excel_output(state: FinancialGraphState):
    excel_data = state.get("excel_data", [])
    answers = state.get("answers", [])
    output_path = state.get("output_path", "")
    pdf_file_name = state.get("pdf_file_name", "")
    errors = list(state.get("errors", []))

    if not excel_data:
        return {
            "output_excel": "",
            "comparison_excel": "",
            "errors": errors + ["No template metrics available for Excel output."],
        }

    output_name = (
        pdf_file_name.removeprefix("InputData").removesuffix(".pdf") + ".xlsx"
    )
    output_excel = output_path.rstrip("/") + "/" + output_name

    comparison_name = (
        pdf_file_name.removeprefix("InputData").removesuffix(".pdf")
        + "-page-selection.xlsx"
    )
    comparison_excel = output_path.rstrip("/") + "/" + comparison_name

    years = sorted(
        [y for y in state.get("years", []) if y is not None],
        reverse=True,
    )
    answers_by_year = state.get("answers_by_year", {})

    if not years and answers:
        years = [None]

    worksheet_dict = {}

    for metric in excel_data:
        worksheet = metric["worksheet"]
        variable = metric["variable"]

        row = {"variable": variable}

        for year in years:
            year_answers = answers_by_year.get(year, [])
            match = next(
                (
                    answer
                    for answer in year_answers
                    if (
                        answer.get("worksheet") == worksheet
                        and answer.get("variable") == variable
                    )
                ),
                {},
            )
            prefix = f"{year}_" if year is not None else ""

            # Prefer retrieved_chunks (from rag_recovery); fall back to legacy rag_chunk
            chunks = match.get("retrieved_chunks")
            if chunks is None:
                chunks = match.get("rag_chunk")

            row[f"{prefix}answer"] = match.get("answer", "N/A")
            row[f"{prefix}confidence"] = match.get("confidence", 0.0)
            row[f"{prefix}page_number"] = match.get("page_number", -1)
            row[f"{prefix}source_fields"] = _safe_source_fields(match.get("source_fields"))
            row[f"{prefix}formula"] = _safe_text(match.get("formula"))
            row[f"{prefix}source_link"] = _safe_text(match.get("source_link") or "N/A")
            row[f"{prefix}RAG_extracted"] = match.get("rag_extracted", "No")
            row[f"{prefix}rag_chunk_pages"] = _format_rag_chunk_pages(chunks)
            row[f"{prefix}rag_chunk"] = _format_rag_chunks(chunks)
            row[f"{prefix}source_text"] = _safe_text(match.get("source_text"))
            row[f"{prefix}source_heading"] = _safe_text(match.get("source_heading"))

        worksheet_dict.setdefault(worksheet, []).append(row)

    worksheet_dict = {
        worksheet: pd.DataFrame(rows)
        for worksheet, rows in worksheet_dict.items()
    }

    selected_numbers = {p.get("page_number") for p in state.get("selected_pages", [])}
    page_rows = []
    for page in state.get("pdf_pages", []):
        page_number = page.get("page_number")
        page_rows.append({
            "Page Number": page_number,
            "Selected": "Selected" if page_number in selected_numbers else "Not Selected",
            "Exact Reason": page.get("selection_reason", "Selection evidence was not recorded."),
        })
    comparison_dict = {
        "Page Selection": pd.DataFrame(
            page_rows, columns=["Page Number", "Selected", "Exact Reason"]
        )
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

        comparison_status = excel_write(
            dataframes=comparison_dict,
            output_path=comparison_excel,
        )

        return {
            "output_excel": status,
            "comparison_excel": comparison_status,
            "errors": errors,
        }

    except Exception as exc:
        error = f"Error writing excel file: {exc}"
        print(error)
        return {
            "output_excel": "",
            "comparison_excel": "",
            "errors": errors + [error],
        }