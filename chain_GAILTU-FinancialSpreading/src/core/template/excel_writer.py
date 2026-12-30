"""Populate the original CreditLens workbook."""

import os
import re
import tempfile

from databricks.sdk.runtime import dbutils
from openpyxl import load_workbook


def _normalise(value):
    """Normalize text for matching template labels."""
    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(value or "").casefold(),
        ).split()
    )


def _find_header_row(worksheet):
    """Find the template header row."""
    for row_index in range(1, min(worksheet.max_row, 12) + 1):
        columns = {
            _normalise(cell.value): cell.column
            for cell in worksheet[row_index]
            if cell.value is not None
        }

        if "variable" in columns:
            return row_index, columns

    return None, {}


def _find_year_columns(worksheet, header_row):
    """Find reporting year columns."""
    year_columns = {}

    for row_index in range(
        max(1, header_row - 2),
        header_row + 1,
    ):
        for cell in worksheet[row_index]:
            if cell.value is None:
                continue

            match = re.search(
                r"\b(?:19|20)\d{2}\b",
                str(cell.value),
            )

            if match:
                year_columns[int(match.group())] = cell.column

    return year_columns


def _find_metric_rows(worksheet, header_row, columns):
    """Index template metric rows."""
    rows_by_name = {}
    rows_by_id = {}

    variable_column = columns["variable"]
    number_column = columns.get("no")

    for row_index in range(header_row + 1, worksheet.max_row + 1):
        variable = worksheet.cell(
            row=row_index,
            column=variable_column,
        ).value

        if variable is None:
            continue

        rows_by_name[_normalise(variable)] = row_index

        if number_column:
            row_id = worksheet.cell(
                row=row_index,
                column=number_column,
            ).value

            if row_id is not None:
                rows_by_id[str(row_id).strip()] = row_index

    return rows_by_name, rows_by_id


def excel_write(metrics, template_path, output_path, years):
    """Write extracted values into a copy of the original template."""
    if not template_path:
        raise ValueError("Template path cannot be empty.")

    if not output_path or not output_path.lower().endswith(".xlsx"):
        raise ValueError("Output path must end with .xlsx.")

    if not metrics:
        raise ValueError("No metric data supplied.")

    with tempfile.TemporaryDirectory(
        prefix="financial_spreading_"
    ) as temp_dir:
        local_template = os.path.join(temp_dir, "template.xlsx")
        local_output = os.path.join(temp_dir, "output.xlsx")

        dbutils.fs.cp(
            template_path,
            f"file:{local_template}",
        )

        workbook = load_workbook(
            local_template,
            data_only=False,
        )

        updated_count = 0

        for metric in metrics:
            worksheet_name = metric.get("worksheet")

            if worksheet_name not in workbook.sheetnames:
                continue

            worksheet = workbook[worksheet_name]
            header_row, columns = _find_header_row(worksheet)

            if header_row is None:
                continue

            rows_by_name, rows_by_id = _find_metric_rows(
                worksheet,
                header_row,
                columns,
            )

            row_id = metric.get("row_id")
            row_index = None

            if row_id is not None:
                row_index = rows_by_id.get(str(row_id).strip())

            if row_index is None:
                row_index = rows_by_name.get(
                    _normalise(metric.get("variable"))
                )

            if row_index is None:
                continue

            year_columns = _find_year_columns(
                worksheet,
                header_row,
            )

            for year in years:
                if year not in year_columns:
                    continue

                answer = metric.get("answers", {}).get(year, {})
                value = answer.get("answer", "N/A")

                if str(value).strip().upper() in {"", "NA", "N/A"}:
                    value = "N/A"

                worksheet.cell(
                    row=row_index,
                    column=year_columns[year],
                    value=value,
                )

                updated_count += 1

        workbook.save(local_output)

        if not os.path.exists(local_output):
            raise RuntimeError("Workbook was not saved.")

        if os.path.getsize(local_output) == 0:
            raise RuntimeError("Generated workbook is empty.")

        dbutils.fs.cp(
            f"file:{local_output}",
            output_path,
        )

        print(f"Metric-year cells updated: {updated_count}")

    return f"Excel file created: {output_path}"