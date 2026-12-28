
"""Read CreditLens template metrics and extraction instructions."""

import pandas as pd

from graph.graph_state import FinancialGraphState
from template.excel_reader import read_xlsx


def _get_cell_value(row: pd.Series, column: str):
    """Return a normalized cell value."""
    value = row.get(column)

    if value is None or pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    return value


def read_creditlens_template(state: FinancialGraphState) -> dict:
    """Read metric definitions and Additional Rules from Excel."""
    excel_path = state["excel_path"]
    creditlens_metrics = []

    try:
        creditlens_dfs = read_xlsx(excel_path)

        for worksheet_name, dataframe in creditlens_dfs.items():
            dataframe.columns = [
                str(column).strip()
                for column in dataframe.columns
            ]

            for _, row in dataframe.iterrows():
                variable = _get_cell_value(row, "Variable")

                if not variable or variable in {
                    "table_name",
                    "table_description",
                }:
                    continue

                metric = {
                    "worksheet": worksheet_name,
                    "row_id": _get_cell_value(row, "No"),
                    "variable": variable,
                    "description": _get_cell_value(
                        row, "Description"
                    ),
                    "formula": _get_cell_value(row, "Formula"),
                    "remarks": _get_cell_value(row, "Remarks"),
                    "additional_rules": _get_cell_value(
                        row, "Additional Rules"
                    ),
                }

                creditlens_metrics.append(metric)

        return {
            "excel_data": creditlens_metrics,
            "errors": [],
        }

    except Exception as exc:
        return {
            "excel_data": [],
            "errors": [
                f"Excel read error: {str(exc)}"
            ],
        }
