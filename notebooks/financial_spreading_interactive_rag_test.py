# Databricks notebook source
# MAGIC %pip install -r ../utils/requirements.txt
# MAGIC

# COMMAND ----------

# MAGIC %run ../utils/databricks_scripts/storage_operations
# MAGIC

# COMMAND ----------

# MAGIC %pip install --upgrade "openpyxl>=3.1.5"
# MAGIC

# COMMAND ----------

# MAGIC %pip install faiss-cpu
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

# MAGIC %load_ext autoreload
# MAGIC %autoreload 2
# MAGIC

# COMMAND ----------

STORAGE_ACCOUNT_NAME = "mscstagailtuprd03"
FOLDER_NAME = "projects"
TENANT_ID = "07751f8b-9617-49d5-9024-85f034f400ec"
DBR_MI = "fa515616-7575-408d-8196-320484b017c7"

storage_host = f"{STORAGE_ACCOUNT_NAME}.dfs.core.windows.net"
folder = "FinancialSpreading"
path = f"abfss://{FOLDER_NAME}@{storage_host}/{folder}"
dbutils.fs.ls(path)


# COMMAND ----------

import json
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, "../utils")
sys.path.insert(0, "../chain_GAILTU-FinancialSpreading/src/core")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.WARNING)


# COMMAND ----------

from config import get_settings

for item in get_settings().paths:
    globals()[item["name"]] = item["reference"]
    print(item["name"], "=", item["reference"])


# COMMAND ----------

dbutils.widgets.text(
    "mnt",
    "/mnt/projects/FinancialSpreading/",
    "Mount path",
)
dbutils.widgets.text(
    "template_path",
    "Test/creditlens_template_with_additional_rules.xlsx",
    "Excel template file path",
)
dbutils.widgets.text(
    "pdf_file_name",
    "/NL/Adyen/Adyenreport.pdf",
    "PDF file name",
)


# COMMAND ----------

mnt = dbutils.widgets.get("mnt")
template_path = dbutils.widgets.get("template_path")
pdf_file_name = dbutils.widgets.get("pdf_file_name")

file_path = (
    f"abfss://{FOLDER_NAME}@{storage_host}/{folder}/{template_path}"
)
pdf_source = input_path.removeprefix("/mnt/") + pdf_file_name


# COMMAND ----------

print("Excel template:", file_path)
print("PDF source:", pdf_source)


# COMMAND ----------

os.environ["AZURE_OPENAI_API_KEY"] = dbutils.secrets.get(
    scope="azure-key-vault-scope",
    key="openai-apim-api-key",
)


# COMMAND ----------

from langgraph.graph import END, START, StateGraph

from graph.graph_state import FinancialGraphState
from nodes.annual_report_parser import annual_report_parser
from nodes.connect_llm import connect_llm
from nodes.read_creditlens_template import read_creditlens_template
from nodes.select_pages_llm import select_pages_llm
from nodes.source_language import source_language


def build_pre_rag_test_graph():
    workflow = StateGraph(FinancialGraphState)

    workflow.add_node(
        "read_creditlens_template",
        read_creditlens_template,
    )
    workflow.add_node("annual_report_parser", annual_report_parser)
    workflow.add_node("source_language", source_language)
    workflow.add_node("connect_llm", connect_llm)
    workflow.add_node("select_pages_llm", select_pages_llm)

    workflow.add_edge(START, "read_creditlens_template")
    workflow.add_edge(
        "read_creditlens_template",
        "annual_report_parser",
    )
    workflow.add_edge("annual_report_parser", "source_language")
    workflow.add_edge("source_language", "connect_llm")
    workflow.add_edge("connect_llm", "select_pages_llm")
    workflow.add_edge("select_pages_llm", END)

    return workflow.compile()


graph = build_pre_rag_test_graph()
print("Pre-RAG test graph compiled successfully.")


# COMMAND ----------

pre_rag_result = graph.invoke({
    "excel_path": file_path,
    "pdf_source": pdf_source,
    "output_path": output_path,
    "pdf_file_name": pdf_file_name,
    "errors": [],
})

selected_pages = pre_rag_result.get("selected_pages", [])
excel_data = pre_rag_result.get("excel_data", [])

print("PDF pages parsed:", len(pre_rag_result.get("pdf_pages", [])))
print("Pages selected for RAG:", len(selected_pages))
print(
    "Selected PDF page numbers:",
    [page.get("page_number") for page in selected_pages],
)
print("Template metrics loaded:", len(excel_data))
print("Workflow errors:", pre_rag_result.get("errors", []))

if not selected_pages:
    raise ValueError(
        "No PDF pages were selected. Check the page-selection results."
    )

if not excel_data:
    raise ValueError(
        "No metrics were loaded. Check the CreditLens Excel template."
    )


# COMMAND ----------

metrics_df = pd.DataFrame([
    {
        "Worksheet": item.get("worksheet"),
        "Row ID": item.get("row_id"),
        "Variable": item.get("variable"),
        "Description": item.get("description"),
        "Formula": item.get("formula"),
        "Remarks": item.get("remarks"),
        "Additional Rules": item.get("additional_rules"),
    }
    for item in excel_data
])

display(metrics_df)


# COMMAND ----------

RULES = """ - Extract the **total number of employees employed by the consolidated reporting entity at the end of the reporting period**.
- Prioritize an explicitly reported year-end employee headcount from the annual report, employee statistics, workforce disclosure, or human-capital section.
- Use the consolidated group employee count rather than parent-company-only or standalone company figures.
- Include employees across all business units, subsidiaries, countries, and operating regions that form part of the consolidated reporting entity.
- Where the report provides a breakdown by geography, business segment, or employee category, use the reported consolidated total. Sum the individual categories only when they are mutually exclusive, cover the full workforce, and reconcile to the reported total.
- Distinguish **employee headcount** from full-time equivalent (FTE) figures. Prefer actual year-end headcount when both are disclosed.
- If actual headcount is unavailable but year-end FTE is explicitly reported, use the year-end FTE figure as a fallback and clearly retain its FTE classification in `source_fields`.
- Exclude average employee numbers, average FTE during the year, and period-average workforce figures when a year-end measure is required. Do not substitute an annual average for the closing employee count.
- Exclude contractors, subcontractors, consultants, outsourced personnel, agency workers, and other external service providers unless the company explicitly classifies them as employees.
- Exclude job applicants, temporary external workers, former employees, and vacant positions.
- Do not add employee counts disclosed for subsidiaries or business segments to a consolidated total when those employees are already included in it.
- Do not derive employee headcount from personnel expenses, salaries, payroll costs, or employee growth percentages.
- Use the employee count corresponding to the correct reporting-date column. Do not mix year-end counts with prior-year averages or FTE figures.
- Retain the original source description, reported employee count, reporting date, workforce classification (headcount or FTE), reporting scope, and supporting page references in `source_fields`.
- Return **N/A** when no reliable consolidated year-end employee count or year-end FTE figure is disclosed. Do not estimate or infer the number of employees.
- Record the employee figure as a **positive whole number**, without applying an expense sign convention."""

# COMMAND ----------

# Enter the worksheet and variable to test.
worksheet = "Income_Statement"
variable = "Other Labour Costs"
row_id = None

matching_metrics = [
    item for item in excel_data
    if str(item.get("worksheet") or "").strip().casefold()
    == worksheet.strip().casefold()
    and str(item.get("variable") or "").strip().casefold()
    == variable.strip().casefold()
]

if row_id is not None:
    matching_metrics = [
        item for item in matching_metrics
        if str(item.get("row_id")) == str(row_id)
    ]

if not matching_metrics:
    raise ValueError(
        f"Metric not found in template: {worksheet} / {variable}"
    )

if len(matching_metrics) > 1:
    raise ValueError(
        "More than one matching metric was found. Set row_id to identify it."
    )

metric = dict(matching_metrics[0])

# Optional test-specific overrides. Leave values as None to use Excel values.
metric_overrides = {
    "description": None,
    "formula": None,
    "remarks": None,
    "priority": None,
    "additional_rules": None,
}
metric.update({
    key: value
    for key, value in metric_overrides.items()
    if value is not None
})

print("Metric prompt passed to RAG:")
print(json.dumps(metric, indent=2, ensure_ascii=False, default=str))
print("\nAdditional Rules:")
print(metric.get("additional_rules") or "No Additional Rules in this template row.")


# COMMAND ----------

from nodes.rag_recovery_interactive import rag_recovery_interactive

rag_result = rag_recovery_interactive(
    selected_pages=selected_pages,
    metric=metric,
    excel_data=excel_data,
    pdf_file_name=pdf_file_name,
)

print(json.dumps(
    rag_result,
    indent=2,
    ensure_ascii=False,
    default=str,
))


# COMMAND ----------

print("RAG status:", rag_result.get("status"))
print("Metric:", rag_result.get("metric", {}).get("variable"))
print("Years detected:", rag_result.get("years"))
print("Errors:", rag_result.get("errors", []))
