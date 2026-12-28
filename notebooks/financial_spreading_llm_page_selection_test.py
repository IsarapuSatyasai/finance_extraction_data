# Databricks notebook source
# MAGIC %pip install -r ../utils/requirements.txt

# COMMAND ----------

# MAGIC %run ../utils/databricks_scripts/storage_operations

# COMMAND ----------

# MAGIC %pip install --upgrade "openpyxl>=3.1.5"
# MAGIC

# COMMAND ----------

# MAGIC %pip install faiss-cpu 
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %load_ext autoreload
# MAGIC # Enable autoreload
# MAGIC %autoreload 2
# MAGIC # disable autoreload
# MAGIC # run %autoreload 0

# COMMAND ----------


STORAGE_ACCOUNT_NAME = "mscstagailtuprd03"
FOLDER_NAME = "projects"
TENANT_ID = "07751f8b-9617-49d5-9024-85f034f400ec"
DBR_MI = "fa515616-7575-408d-8196-320484b017c7"

storage_host = f"{STORAGE_ACCOUNT_NAME}.dfs.core.windows.net"

folder = 'FinancialSpreading'
# List files directly — no mount required
path = f"abfss://{FOLDER_NAME}@{storage_host}/{folder}"
dbutils.fs.ls(path)

# COMMAND ----------

import sys
import os
from datetime import datetime
import logging
import pandas as pd


"""Add path for python dependencies"""
sys.path.insert(0, "../utils")
sys.path.insert(0, "../chain_GAILTU-FinancialSpreading/src/core")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.WARNING)

from langgraph.graph import StateGraph, START, END

from graph.llm_page_selection_state import LLMPageSelectionState
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.connect_llm import connect_llm
from nodes.select_pages import select_pages
from nodes.select_pages_llm import select_pages_llm

# COMMAND ----------


# import mlflow
# mlflow.tracing.disable()

# COMMAND ----------

from config import get_settings

# COMMAND ----------

for item in get_settings().paths:
    globals()[item['name']] = item['reference']
    print(item['name']," = ", item['reference'])

# COMMAND ----------

dbutils.widgets.text("mnt", "/mnt/projects/FinancialSpreading/", "Mount path")
dbutils.widgets.text("template_path", "Test/creditlens_template_for_ai_model.xlsx", "Excel template file path")
# dbutils.widgets.text("template_path", "Test/creditlens_template_with_additional_rules.xlsx", "Excel template file path")
dbutils.widgets.text("pdf_file_name", "/NL/Adyen/Adyenreport.pdf", "PDF file name")

# COMMAND ----------

mnt = dbutils.widgets.get("mnt")
template_path = dbutils.widgets.get("template_path")
pdf_file_name = dbutils.widgets.get("pdf_file_name")

# file_path = "/dbfs" + mnt + template_path
# xlsx template via abfss:// (variables from cell 6)
file_path = f"abfss://{FOLDER_NAME}@{storage_host}/{folder}/{template_path}"
# PDF source stays on /mnt/ for ingest_documents compatibility
pdf_source = input_path.removeprefix("/mnt/")+ pdf_file_name
# Output path is now abfss:// from config
# output_excel = "dbfs:" + output_path + pdf_file_name.removeprefix("InputData").removesuffix(".pdf") + ".xlsx"
output_excel = output_path + pdf_file_name.removeprefix("InputData").removesuffix(".pdf") + "multi_year_extract.xlsx"

# COMMAND ----------

pdf_source

# COMMAND ----------

file_path

# COMMAND ----------

# temporarily set the environment variable
os.environ["AZURE_OPENAI_API_KEY"] = dbutils.secrets.get(scope="azure-key-vault-scope", key="openai-apim-api-key")

# COMMAND ----------

def compare_page_selection(state: LLMPageSelectionState) -> dict:
    """Compare existing and LLM-based page selection."""

    existing_pages = state.get("selected_pages", [])
    llm_pages = state.get("llm_selected_pages", [])

    existing_numbers = {
        int(page["page_number"])
        for page in existing_pages
        if page.get("page_number") is not None
    }

    llm_numbers = {
        int(page["page_number"])
        for page in llm_pages
        if page.get("page_number") is not None
    }

    common_pages = sorted(existing_numbers & llm_numbers)
    existing_only = sorted(existing_numbers - llm_numbers)
    llm_only = sorted(llm_numbers - existing_numbers)

    comparison = {
        "existing_selected_pages": sorted(existing_numbers),
        "llm_selected_pages": sorted(llm_numbers),
        "common_pages": common_pages,
        "existing_only_pages": existing_only,
        "llm_only_pages": llm_only,
        "existing_count": len(existing_numbers),
        "llm_count": len(llm_numbers),
        "common_count": len(common_pages),
    }

    return {"page_selection_comparison": comparison}

# COMMAND ----------

def build_comparison_graph():
    workflow = StateGraph(LLMPageSelectionState)

    workflow.add_node(
        "read_creditlens_template",
        read_creditlens_template
    )
    workflow.add_node("annual_report_parser", annual_report_parser)
    workflow.add_node("source_language", source_language)
    workflow.add_node("connect_llm", connect_llm)
    workflow.add_node("select_pages", select_pages)
    workflow.add_node("select_pages_llm", select_pages_llm)
    workflow.add_node("compare_page_selection", compare_page_selection)

    workflow.add_edge(START, "read_creditlens_template")
    workflow.add_edge(
        "read_creditlens_template",
        "annual_report_parser"
    )
    workflow.add_edge("annual_report_parser", "source_language")
    workflow.add_edge("source_language", "connect_llm")

    workflow.add_edge("connect_llm", "select_pages")
    workflow.add_edge("connect_llm", "select_pages_llm")

    workflow.add_edge(
        ["select_pages", "select_pages_llm"],
        "compare_page_selection"
    )
    workflow.add_edge("compare_page_selection", END)

    return workflow.compile()


graph = build_comparison_graph()
print("Experimental page comparison graph compiled successfully.")

# COMMAND ----------

# PDF source needs to be in this format 'projects/FinancialSpreading/*.pdf'. This is required by ingest document function.

# result = graph.invoke(
#     {"excel_path": file_path, "pdf_source": pdf_source, "output_path": output_path, "pdf_file_name": pdf_file_name}
# )

result = graph.invoke({
    "excel_path": file_path,
    "pdf_source": pdf_source,
    "output_path": output_path,
    "pdf_file_name": pdf_file_name,
    
    "errors": []
})

# COMMAND ----------

result

# COMMAND ----------

len(result['pdf_pages'])

# COMMAND ----------

result.get('source_language')

# COMMAND ----------

existing_pages = result.get("selected_pages", [])
llm_pages = result.get("llm_selected_pages", [])

print("Total PDF pages:", len(result.get("pdf_pages", [])))
print("Existing selector pages:", len(existing_pages))
print("LLM selector pages:", len(llm_pages))

# COMMAND ----------

import pandas as pd

comparison = result["page_selection_comparison"]

comparison_df = pd.DataFrame([
    {
        "Selector": "Existing",
        "Selected Pages": comparison["existing_count"],
        "Page Numbers": comparison["existing_selected_pages"],
    },
    {
        "Selector": "LLM",
        "Selected Pages": comparison["llm_count"],
        "Page Numbers": comparison["llm_selected_pages"],
    },
    {
        "Selector": "Both",
        "Selected Pages": comparison["common_count"],
        "Page Numbers": comparison["common_pages"],
    },
])

display(comparison_df)

# COMMAND ----------

disagreement_df = pd.DataFrame([
    {
        "Page Number": page_number,
        "Selected By": "Existing selector only",
    }
    for page_number in comparison["existing_only_pages"]
] + [
    {
        "Page Number": page_number,
        "Selected By": "LLM selector only",
    }
    for page_number in comparison["llm_only_pages"]
])

display(disagreement_df)

# COMMAND ----------

llm_decisions_df = pd.DataFrame(
    result.get("llm_page_decisions", [])
)

if not llm_decisions_df.empty:
    display(
        llm_decisions_df[
            [
                "page_number",
                "is_relevant",
                "confidence",
                "categories",
                "matched_metrics",
                "reason",
            ]
        ]
    )
else:
    print("No LLM page decisions available.")

print("\nLLM selection errors:")
for error in result.get("llm_selection_errors", []):
    print(error)

print("\nExisting selector errors:")
for error in result.get("errors", []):
    print(error)