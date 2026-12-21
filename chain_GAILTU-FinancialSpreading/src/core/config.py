"""
Configration of paths and setup of environment variables for financial spreading project.
Import this to main notebook to setup the openai and storage account.
"""

import os
from databricks.sdk.runtime import dbutils, spark

class Settings:
    # os.environ["AZURE_OPENAI_API_KEY"] = dbutils.secrets.get(
    #     scope="azure-key-vault-scope", key="openai-apim-api-key"
    #     )
    os.environ["AZURE_OPENAI_ENDPOINT"] = "https://msc-apim-gailtu-prd.azure-api.net/openai-api"

    # access to storage account has changed to this method os.environ["STORAGE_ACCOUNT"] = "mscsta{ci_code}{env}".format(ci_code=os.environ["CI_CODE"], env=os.environ["ENVIRONMENT"])
    os.environ["STORAGE_ACCOUNT"] = "mscstagailtuprd03"
    
    os.environ["ENVIRONMENT"] = "prd"

    STORAGE_ACCOUNT_NAME = "mscstagailtuprd03"
    FOLDER_NAME = "projects"
    TENANT_ID = "07751f8b-9617-49d5-9024-85f034f400ec"
    DBR_MI = "fa515616-7575-408d-8196-320484b017c7"

    storage_host = f"{STORAGE_ACCOUNT_NAME}.dfs.core.windows.net"


    spark.conf.set(f"fs.azure.account.auth.type.{storage_host}", "OAuth")
    spark.conf.set(
        f"fs.azure.account.oauth.provider.type.{storage_host}",
        "org.apache.hadoop.fs.azurebfs.oauth2.MsiTokenProvider",
    )
    spark.conf.set(
        f"fs.azure.account.oauth2.msi.tenant.{storage_host}",
        TENANT_ID,
    )
    spark.conf.set(
        f"fs.azure.account.oauth2.client.id.{storage_host}",
        DBR_MI,
    )
    # See below an example how to access the storage account directly
    subfolder = 'FinancialSpreading'
    # # List files directly — no mount required
    path = f"abfss://{FOLDER_NAME}@{storage_host}/{subfolder}"
    # dbutils.fs.ls(path)

    # --- Azure OpenAI ---
    openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-5.4" 
    # azure_openai_deployment: str = "gpt-5.6-luna" 
    azure_openai_api_version: str = "2024-10-21"

    # --- LLM parameters ---
    llm_temperature: float = 0.0
    llm_top_p: float = 1.0
    llm_seed: int = 1234

    # --- RAG core ---
    rag_llm_model: str = "gpt-5.4"
    rag_embedding_model: str = "text-embedding-3-large"
    rag_similarity_top_k: int = 12          # candidate pool before rerank
    rag_rerank_top_n: int = 8               # chunks kept after hybrid rerank
    rag_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-2-v2"
    rag_rerank_enabled: bool = True
    rag_source_key: str = "pdf_source"
    rag_pdf_loader_type: str = "PyMuPDFLoader"
    rag_remove_duplicate_chunks: bool = True
    rag_chunk_size: int = 2000
    rag_chunk_overlap: int = 200
    rag_batch_size: int = 1
    rag_page_char_limit: int = 4000
    rag_sentence_window_size: int = 5

    # --- Hybrid rerank weights (should sum to ~1.0) ---
    rag_rerank_w_semantic: float = 0.45
    rag_rerank_w_table: float = 0.25
    rag_rerank_w_label: float = 0.20
    rag_rerank_w_section: float = 0.10

    # Retrieve a larger pool, then rerank down to rag_rerank_top_n
    # 1 = use rag_similarity_top_k as-is; 2 = retrieve 2x then rerank
    rag_retrieve_multiplier: int = 1

    

    # # --- RAG settings ---
    # rag_llm_model: str = "gpt-5.4"
    # rag_embedding_model: str = "text-embedding-3-large"
    # rag_sentence_window_size: int = 5
    # rag_similarity_top_k: int = 12
    # rag_rerank_top_n: int = 8
    # rag_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-2-v2"
    # rag_rerank_enabled: bool = True
    # rag_source_key: str = "pdf_source"
    # rag_pdf_loader_type: str = "PyMuPDFLoader"
    # rag_remove_duplicate_chunks: bool = True
    # rag_chunk_size: int = 2000
    # rag_chunk_overlap: int = 200
    # rag_batch_size: int = 3
    # rag_page_char_limit: int = 4000

    # --- Page selection ---
    first_n_pages = 5
    page_score_threshold = 1
    min_pages = 40
    max_selected_pages = 25
    max_adjacent_pages = 2
    refinement_attempts = 0

    # first_n_pages = 75
    # page_score_threshold = 1
    # min_pages = 30
    # max_selected_pages = 10
    # max_adjacent_pages = 2
    # refinement_attempts = 0


    # --- Sharepoint ---
    sharepoint_link = "https://connect2dll.sharepoint.com/:b:/r/sites/Grp-FinancialSpreading/Shared%20Documents/General/5.%20Input%20data"

    paths = [
        {
            'name': 'input_path',
            'type': 'Azure blob storage',
            'reference': '/mnt/projects/FinancialSpreading/InputData',
            'comment': 'Input location for storing annual reports for each country'
        },
        {
            'name': 'output_path',
            'type': 'Azure blob storage',
            # 'reference': '/mnt/projects/FinancialSpreading/OutputData', #Old way of writing
            'reference': f"abfss://{FOLDER_NAME}@{storage_host}/{subfolder}/OutputData",
            'comment': 'Output location for storing annual reports for each country'
        },   
    ]
                                                         
def get_settings() -> Settings:
    return Settings()