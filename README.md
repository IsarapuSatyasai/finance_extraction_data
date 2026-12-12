# Finance Extraction and Analysis

A collection of Databricks-based workflows for extracting, analyzing, and structuring financial information from CreditLens documents and company annual reports. The project uses LangChain, LangGraph, Azure OpenAI, MLflow, and shared document-ingestion and retrieval utilities.

## Workflows

### 1. Credit analysis — `chain_GAILTU-Credit`

Builds a credit-analysis response from a CreditLens PDF and, optionally, a supplementary annual report.

The workflow can:

- Extract country- and product-specific information from a CreditLens report using configured question sets.
- Analyze an additional annual report with retrieval-augmented generation (RAG) and agent-based question answering.
- Add evidence-based explanations to profitability, liquidity/cash-flow, and solvency analysis.
- Incorporate supporting reference data such as financial product descriptions and the Red List.
- Assemble the responses into the supplied Rabobank credit-report Word template.

**Main implementation:** `chain_GAILTU-Credit/src/core/ltu_chain.py`

**Interactive example:** `notebooks/ltu_main.py`

**Inputs**

| Field | Description |
| --- | --- |
| `credit_lens_source` | Storage path to the CreditLens PDF. |
| `additional_report_source` | Optional storage path to an annual report or supplementary PDF. |
| `existing_credit_report` | Optional path to an existing credit report. |
| `country_name` | Country used to select the relevant analysis prompts. |
| `product_name` | Financial product category. |
| `local_product_name` | Country-specific product name. |
| `generated_report_language` | Language for the generated report. |

The production chain returns the populated Word document. In experiment mode it also exposes intermediate responses for inspection.

### 2. Financial spreading — `chain_GAILTU-FinancialSpreading`

Extracts multi-year financial metrics from an annual-report PDF and writes the results into a structured Excel workbook based on a CreditLens-style template.

The LangGraph workflow is defined in `chain_GAILTU-FinancialSpreading/src/core/graph/graph_workflow.py` and consists of these stages:

1. Read metric definitions from the Excel template.
2. Parse the annual-report PDF, including scanned-document/OCR handling provided by the shared ingestion utilities.
3. Detect the source language.
4. Select and categorize relevant pages using financial-section terms and metric synonyms.
5. Initialize and validate the Azure OpenAI connection.
6. Recover and extract requested values using the configured RAG workflow and structured response models.
7. Apply optional confidence refinement.
8. Write the extracted values and page-selection audit data to Excel.

Extracted answers can include the financial year, value, confidence score, source page, source fields, formula, source text, and source heading. The output writer creates:

- A template-aligned Excel workbook containing extracted answers and supporting evidence.
- A separate `-page-selection.xlsx` workbook showing which PDF pages were selected and the recorded reason.

**Main implementation:** `chain_GAILTU-FinancialSpreading/src/core/graph/graph_workflow.py`

**Interactive example:** `notebooks/financial_spreading_test.ipynb.py`

**Inputs**

| Field | Description |
| --- | --- |
| `excel_path` | Path to the Excel template containing worksheets and metric definitions. |
| `pdf_source` | Storage path to the annual-report PDF. |
| `output_path` | Destination directory for generated workbooks. |
| `pdf_file_name` | Source PDF filename, used when constructing output filenames. |

## Repository structure

```text
.
├── chain_GAILTU-Credit/
│   ├── databricks.yml
│   └── src/
│       ├── core/                 # Credit analysis chain, prompts, agents and Word template
│       └── log_chain.py          # MLflow model logging and registration
├── chain_GAILTU-FinancialSpreading/
│   ├── databricks.yml
│   └── src/
│       ├── core/
│       │   ├── graph/            # LangGraph state and workflow
│       │   ├── nodes/            # PDF, extraction, RAG, refinement and Excel nodes
│       │   ├── prompts/          # Extraction and refinement prompts
│       │   ├── rag_poc/          # RAG proof-of-concept utilities
│       │   └── template/         # Excel template reader and output writer
│       └── log_chain.py
├── dab_templates/                # Shared Databricks model and job resources
├── dabs-targets.yml              # Shared deployment targets and environment variables
├── databricks.yml                # Root Databricks bundle configuration
├── monitor_GAILTU-Credit/        # Credit workflow monitoring notebook
├── notebooks/                    # Interactive, data-loading and maintenance notebooks
├── tests/
│   └── regression_tests/         # Baseline JSON fixtures and MLflow regression test
└── utils/
    ├── custom_lcel_components/   # Shared ingestion, chunking, RAG, retrieval and document utilities
    ├── databricks_scripts/       # Storage, model logging and batch inference helpers
    ├── metrics/                  # LLM evaluation metrics
    ├── mlflow_helper/            # LangChain model logging helper
    ├── requirements.txt
    └── full_requirements.txt
```

## Technology stack

- **Python 3.11** (the provided Conda environment definitions specify Python 3.11).
- **Databricks** and Databricks Asset Bundles for workspace deployment and job execution.
- **LangChain / LCEL** for composable chains and document question answering.
- **LangGraph** for the financial-spreading extraction workflow.
- **Azure OpenAI** for chat completions and embeddings.
- **ChromaDB and LlamaIndex** for vector indexing and retrieval.
- **MLflow** for tracing, model logging, model registration, and evaluation.
- **PyMuPDF, pypdf, PyPDF2, OpenCV, and Tesseract** for PDF processing and OCR support.
- **pandas and openpyxl** for reading and writing Excel workbooks.
- **python-docx** for Word report generation.

Pinned Python dependencies are maintained in `utils/requirements.txt` and `utils/full_requirements.txt`. The environment definitions are in `utils/environment.yml` and `utils/build_environment.yml`.

## Prerequisites

The workflows are designed to run in the organization's Databricks and Azure environment. Before running them, arrange access to:

1. A Databricks workspace with permission to deploy and run Databricks Asset Bundles, jobs, clusters, and Unity Catalog/MLflow resources used by the selected target.
2. The Azure OpenAI resource and deployments configured for the environment, including permission to call the chat and embedding models.
3. The required document storage (Azure Blob Storage / ADLS Gen2) and access to the input PDFs, Excel templates, and output locations.
4. The configured Databricks secrets, service-principal credentials, or managed identity permissions used by the workspace.
5. The required environment-specific catalog, schema, SQL warehouse, instance pools, and notification configuration.

Do not place API keys, client secrets, storage keys, or other credentials in source files or notebooks. Use Databricks secret scopes, managed identity, or the approved service-principal mechanism. Review the environment and storage settings in the project configuration before using this repository in another workspace.

## Deploying with Databricks Asset Bundles

Each workflow has its own bundle configuration and includes the shared deployment definitions from the repository root. Run bundle commands from the corresponding workflow directory.

### Deploy the credit workflow

```bash
cd chain_GAILTU-Credit
databricks bundle validate -t dev
databricks bundle deploy -t dev
```

### Deploy the financial-spreading workflow

```bash
cd chain_GAILTU-FinancialSpreading
databricks bundle validate -t dev
databricks bundle deploy -t dev
```

The bundle configurations define the `log_model_job` and `batch_inference_job` resources. After deployment, the model-logging job can be run to log/register the chain, and the batch-inference job can be run for inference:

```bash
databricks bundle run -t dev log_model_job
databricks bundle run -t dev batch_inference_job
```

The shared target definitions are in `dabs-targets.yml`. Targets include `personal`, `build`, `stage`, `dev`, `tst`, `acc`, and `prd`. Select only a target for which you are authorized, and review its variables and workspace configuration before deployment. Replace example input paths and defaults in the relevant workflow's `databricks.yml` with valid locations for your run.

The root `databricks.yml` is a separate bundle configuration for the shared personal cluster. For the two application workflows, use the bundle configuration in the relevant `chain_*` directory.

## Running from Databricks notebooks

The notebooks are useful for interactive development and investigating intermediate results. They rely on Databricks-provided objects such as `dbutils` and `spark`, plus the configured storage and secret access.

### Credit analysis

Use `notebooks/ltu_main.py` as the starting point. It configures the runtime, imports `get_ltu_chain`, and invokes the chain with the input fields described above. A minimal invocation has this shape:

```python
from ltu_chain import get_ltu_chain

chain = get_ltu_chain(experiment=False)

result = await chain.ainvoke(
    {
        "credit_lens_source": "<storage-path-to-creditlens-pdf>",
        "additional_report_source": "",
        "existing_credit_report": "",
        "country_name": "<country>",
        "product_name": "<product>",
        "local_product_name": "<local-product>",
        "generated_report_language": "English",
    }
)
```

Set the runtime environment and credentials through the approved workspace configuration before invoking the chain. The example notebook shows how its Word result is saved to storage.

### Financial spreading

Use `notebooks/financial_spreading_test.ipynb.py` to exercise the graph interactively. After configuring the template path, PDF path, output directory, Python import paths, and credentials, the core invocation is:

```python
from graph.graph_workflow import build_graph

graph = build_graph()

result = graph.invoke(
    {
        "excel_path": "<path-to-financial-template.xlsx>",
        "pdf_source": "<storage-path-to-annual-report.pdf>",
        "output_path": "<output-directory>",
        "pdf_file_name": "<annual-report-filename.pdf>",
    }
)
```

Inspect `result` for extraction answers, selected pages, errors, and the generated workbook paths. The graph's Excel output node creates both the extraction workbook and the page-selection comparison workbook.

## Tests and evaluation

Regression fixtures are stored under `tests/regression_tests/`, grouped by chain. The test in `test_chain_output.py` loads an MLflow LangChain model and compares its generated responses with the stored JSON baselines. The test configuration accepts:

- `--model_uri`: MLflow model URI to load (default: `mlruns/0/`).
- `--chain_name`: fixture directory / chain name (the conftest default is `financial_analysis_chain`).

For example, from the regression-test directory, with the MLflow model available and the repository utilities on `PYTHONPATH`:

```bash
cd tests/regression_tests
PYTHONPATH=../../utils pytest -q test_chain_output.py \
  --model_uri "<MLflow-model-URI>" \
  --chain_name chain_GAILTU-Credit
```

Use a `--chain_name` matching one of the fixture directories present in `tests/regression_tests/`. The regression test compares generated response objects with stored baselines; it does not provision Databricks, Azure OpenAI, or storage resources.

The repository also contains LLM evaluation code in `utils/metrics/llm_evaluation.py` and Databricks notebooks for evaluating MLflow traces and calculating monitoring metrics.

## Supporting notebooks and utilities

- `notebooks/01 Data load.py`: explores PDF loaders and page extraction options.
- `notebooks/rag_poc_test.py`: experiments with RAG indexing, retrieval, and extraction for financial spreading.
- `notebooks/update_Financial_Product_Catalogue.py`: refreshes the financial product catalogue used by credit analysis.
- `notebooks/update_Red_List.py`: refreshes the Red List reference data.
- `notebooks/notebook_to_calculate_metrics.py` and `notebooks/load_traces_from_uc.py`: support trace inspection and evaluation.
- `monitor_GAILTU-Credit/`: contains the credit workflow monitoring job and metric calculation.
- `utils/custom_lcel_components/`: contains reusable document ingestion, PDF/OCR processing, chunking, vector indexing, retrieval, reranking, LLM, and Word-template utilities.

## Operational notes

- Most execution paths are Databricks-oriented; a local Python environment alone does not provide `dbutils`, Spark, workspace identity, Unity Catalog, or access to the configured cloud storage.
- Input paths, model deployments, environment variables, storage settings, and bundle variables are environment-specific. Review them before running or deploying.
- The configured refinement-attempt count and other extraction/RAG settings are in `chain_GAILTU-FinancialSpreading/src/core/config.py`.
- The repository includes exploratory and legacy notebooks. In particular, `notebooks/sales_main.py` references a `chain_GAILTU-Sales` source package that is not present in this repository snapshot.

## Security and data handling

Financial reports, credit documents, generated reports, trace data, and regression fixtures may contain confidential or personal information. Use approved storage and access controls, avoid committing customer documents or credentials, and anonymize any new fixtures before adding them to version control.
