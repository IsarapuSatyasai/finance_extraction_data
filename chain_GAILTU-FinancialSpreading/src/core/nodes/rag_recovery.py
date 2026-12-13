  

from functools import lru_cache
from typing import Any, Dict, List, Optional
from uuid import uuid4
import logging
import math
import os
import re
import unicodedata

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.llm import create_llm
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import (
    build_hyperlink,
    detect_years,
    normalize_answer_sign,
)
from prompts.rag_recovery_prompt import (
    RAG_RECOVERY_SYSTEM_PROMPT,
    build_rag_recovery_user_prompt,
)


logger = logging.getLogger(__name__)

TEST_WORKSHEET = "Income_Statement"

CONSOLIDATED_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|"
    r"financial\s+statements?)\b",
    re.IGNORECASE,
)

COMPANY_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)

PRIMARY_STATEMENT_RE = re.compile(
    r"^consolidated\s+(?:(?:statements?\s+of\s+)?"
    r"(?:comprehensive\s+income|income|profit\s+(?:and|or)\s+loss|"
    r"financial\s+position|cash\s*flows?|changes\s+in\s+equity)"
    r"|balance\s+sheets?)\b",
    re.IGNORECASE,
)


def _normalize(value: Any) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or "")).split()
    ).casefold()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _metric_key(metric: Dict[str, Any]) -> tuple:
    return (
        _normalize(metric.get("variable")),
        _normalize(metric.get("worksheet")),
    )


def _get_page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    )


def _is_company_statement(text: str) -> bool:
    head = (text or "")[:1500]
    return bool(
        COMPANY_RE.search(head)
        and not CONSOLIDATED_RE.search(head)
    )


def _is_primary_statement(text: str) -> bool:
    first_line = next(
        (line.strip() for line in text.splitlines() if line.strip()),
        "",
    )
    return bool(PRIMARY_STATEMENT_RE.match(first_line))


def _get_processing_type(metric: Dict[str, Any]) -> str:
    rules = str(metric.get("additional_rules") or "").strip().upper()

    if rules.startswith("PROCESSING: SUBTOTAL"):
        return "CALCULATE"

    return "EXTRACT"


def _empty_answer(metric: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "worksheet": metric.get("worksheet"),
        "variable": metric.get("variable"),
        "answer": "N/A",
        "confidence": 0.0,
        "page_number": -1,
        "source_fields": [],
        "formula": metric.get("formula"),
        "source_heading": None,
        "source_text": None,
        "source_link": "N/A",
        "rag_extracted": "No",
        "retrieved_chunks": [],
    }


def _filter_test_worksheet(
    metrics: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not TEST_WORKSHEET:
        return metrics

    return [
        metric for metric in metrics
        if _normalize(metric.get("worksheet")) == _normalize(TEST_WORKSHEET)
    ]


def _build_inmemory_index(
    pages: List[Dict[str, Any]],
    embedding_model: AzureOpenAIEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    page_char_limit: int,
) -> Optional[Chroma]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []

    for page in pages:
        text = _get_page_text(page)

        if not text.strip() or _is_company_statement(text):
            continue

        page_number = _safe_int(
            page.get("page_number", page.get("page")),
            -1,
        )

        metadata = {
            "page_number": page_number,
            "is_primary": _is_primary_statement(text),
            "categories": ",".join(page.get("categories") or []),
        }

        if len(text) <= page_char_limit:
            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata,
                )
            )
        else:
            documents.extend(
                splitter.create_documents(
                    [text],
                    metadatas=[metadata],
                )
            )

    if not documents:
        return None

    return Chroma.from_documents(
        documents,
        embedding_model,
        ids=[f"doc_{index:06d}" for index in range(len(documents))],
        collection_name=f"rag_recovery_{uuid4().hex}",
    )


def _build_query(metric: Dict[str, Any]) -> str:
    return " ".join(
        str(metric.get(field) or "").strip()
        for field in (
            "variable",
            "worksheet",
            "description",
            "additional_rules",
        )
        if str(metric.get(field) or "").strip()
    ).replace("_", " ")


@lru_cache(maxsize=2)
def _reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _rerank(
    docs: List[Document],
    query: str,
    settings: Any,
    top_n: int,
) -> List[Document]:
    if not docs:
        return []

    if not getattr(settings, "rag_rerank_enabled", True):
        return docs[:top_n]

    try:
        model = _reranker(settings.rag_rerank_model)
        scores = model.predict(
            [(query, doc.page_content) for doc in docs]
        )

        ranked = sorted(
            zip(scores, docs),
            key=lambda item: (
                -float(item[0]),
                _safe_int(item[1].metadata.get("page_number"), -1),
            ),
        )

        return [doc for _, doc in ranked[:top_n]]

    except Exception:
        logger.exception("Reranking failed; using retrieval order.")
        return docs[:top_n]


def _format_already_extracted(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []

    for year, items in answers_by_year.items():
        entries = []

        for item in items:
            if _normalize(item.get("worksheet")) != _normalize(worksheet):
                continue

            answer = item.get("answer")

            if answer in (None, "", "N/A"):
                continue

            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0

            if (
                confidence >= 0.85
                and item.get("rag_extracted") == "Yes"
            ):
                entries.append(
                    f"{item.get('variable', '')}={answer}"
                )

        if entries:
            label = str(year) if year is not None else "Latest"
            lines.append(f"{label}: " + "; ".join(entries))

    return "\n".join(lines)


def _format_source_fields(
    fields: Any,
    answer: str,
) -> List[str]:
    if isinstance(fields, str):
        fields = [fields]

    result = [
        str(field).strip()
        for field in (fields or [])
        if str(field).strip()
    ]

    clean_answer = str(answer or "").strip().strip("()-")

    if len(result) == 1 and clean_answer and not re.search(r"\d", result[0]):
        result[0] = f"{result[0]} – {clean_answer}"

    return result


def _safe_hyperlink(
    page_number: Any,
    source_link: str,
) -> str:
    return build_hyperlink(
        _safe_int(page_number, -1),
        source_link,
    )


def _apply_match(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    metric: Dict[str, Any],
    match: Any,
    years: List[Any],
    retrieved_docs: List[Document],
    source_link: str,
) -> None:
    variable = metric.get("variable")
    worksheet = metric.get("worksheet")

    match_year = getattr(match, "year", None)

    if match_year is None:
        if len(years) != 1:
            logger.warning(
                "Skipping %s: response does not specify its fiscal year.",
                variable,
            )
            return
        year = years[0]
    else:
        year = _safe_int(match_year, -1)

    if year not in answers_by_year:
        return

    if (
        _normalize(getattr(match, "variable", "")) != _normalize(variable)
        or _normalize(getattr(match, "worksheet", ""))
        != _normalize(worksheet)
    ):
        return

    answer = normalize_answer_sign(
        str(getattr(match, "answer", "") or "").strip()
    )

    if str(answer).upper() in {"", "N/A", "NA", "NONE"}:
        return

    source_fields = _format_source_fields(
        getattr(match, "source_fields", None),
        str(answer),
    )

    source_text = str(
        getattr(match, "source_text", None) or ""
    ).strip()

    page_number = _safe_int(
        getattr(match, "page_number", -1),
        -1,
    )

    if not source_fields or not source_text or page_number < 0:
        logger.warning(
            "Skipping %s (%s): incomplete source evidence.",
            variable,
            year,
        )
        return

    try:
        confidence = float(getattr(match, "confidence", 0) or 0)
        if not math.isfinite(confidence):
            confidence = 0.0
    except (TypeError, ValueError):
        confidence = 0.0

    retrieved_chunks = [
        {
            "page_number": _safe_int(
                doc.metadata.get("page_number"),
                -1,
            ),
            "content": doc.page_content,
        }
        for doc in retrieved_docs
    ]

    for item in answers_by_year[year]:
        if (
            _metric_key(item) == _metric_key(metric)
            and item.get("answer") == "N/A"
        ):
            item.update({
                "answer": answer,
                "confidence": confidence,
                "source_fields": source_fields,
                "source_heading": getattr(
                    match,
                    "source_heading",
                    None,
                ),
                "source_text": source_text,
                "page_number": page_number,
                "formula": metric.get("formula"),
                "source_link": _safe_hyperlink(
                    page_number,
                    source_link,
                ),
                "rag_extracted": "Yes",
                "retrieved_chunks": retrieved_chunks,
            })
            break


def _create_metric_context(
    metric: Dict[str, Any],
    retriever: Any,
    settings: Any,
    rerank_top_n: int,
) -> tuple:
    query = _build_query(metric)
    docs = retriever.invoke(query)

    docs = _rerank(
        docs=docs,
        query=query,
        settings=settings,
        top_n=rerank_top_n,
    )

    unique_docs = []
    seen = set()

    for doc in docs:
        if _is_company_statement(doc.page_content):
            continue

        key = (
            doc.metadata.get("page_number"),
            doc.page_content,
        )

        if key in seen:
            continue

        seen.add(key)
        unique_docs.append(doc)

    context = "\n\n".join(
        f"[Page {doc.metadata.get('page_number', '?')}]\n"
        f"{doc.page_content}"
        for doc in unique_docs
    )

    return context, unique_docs


def _extract_metric_batches(
    *,
    metrics: List[Dict[str, Any]],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    vectorstore: Chroma,
    structured_llm: Any,
    settings: Any,
    source_link: str,
    retrieve_k: int,
    rerank_top_n: int,
    errors: List[str],
) -> None:
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": retrieve_k}
    )

    batch_size = max(
        _safe_int(getattr(settings, "rag_batch_size", 4), 4),
        1,
    )

    for batch_start in range(0, len(metrics), batch_size):
        batch_number = batch_start // batch_size + 1
        batch = metrics[batch_start:batch_start + batch_size]

        batch_contexts = []
        metric_context_docs = {}
        batch_metrics = []

        for metric in batch:
            variable = metric.get("variable", "")

            try:
                context, context_docs = _create_metric_context(
                    metric=metric,
                    retriever=retriever,
                    settings=settings,
                    rerank_top_n=rerank_top_n,
                )

                if not context.strip():
                    errors.append(
                        f"No relevant context found for '{variable}'."
                    )
                    continue

                key = _metric_key(metric)
                metric_context_docs[key] = context_docs
                batch_metrics.append(metric)

                batch_contexts.append(
                    f"""
EVIDENCE FOR METRIC: {variable}
WORKSHEET: {metric.get("worksheet", "")}

{context}
"""
                )

            except Exception as exc:
                errors.append(
                    f"Retrieval failed for '{variable}': {exc}"
                )
                logger.exception(
                    "Retrieval failed for metric %s.",
                    variable,
                )

        if not batch_metrics:
            continue

        combined_context = "\n\n".join(batch_contexts)

        worksheets = {
            metric.get("worksheet", "")
            for metric in batch_metrics
        }

        already_extracted = "\n".join(
            _format_already_extracted(answers_by_year, worksheet)
            for worksheet in worksheets
        )

        prompt = build_rag_recovery_user_prompt(
            variable="",
            years=years,
            context=combined_context,
            already_extracted=already_extracted,
            metrics=batch_metrics,
        )

        try:
            logger.info(
                "Processing RAG batch %s with %s metrics.",
                batch_number,
                len(batch_metrics),
            )

            response: MultiYearExtractionResponse = (
                structured_llm.invoke([
                    SystemMessage(
                        content=RAG_RECOVERY_SYSTEM_PROMPT
                    ),
                    HumanMessage(content=prompt),
                ])
            )

            errors.extend(response.errors or [])

            for match in response.answers or []:
                match_key = (
                    _normalize(getattr(match, "variable", "")),
                    _normalize(getattr(match, "worksheet", "")),
                )

                metric = next(
                    (
                        item for item in batch_metrics
                        if _metric_key(item) == match_key
                    ),
                    None,
                )

                if metric is None:
                    logger.warning(
                        "Ignoring unexpected metric in batch response: %s",
                        getattr(match, "variable", ""),
                    )
                    continue

                _apply_match(
                    answers_by_year=answers_by_year,
                    metric=metric,
                    match=match,
                    years=years,
                    retrieved_docs=metric_context_docs.get(
                        match_key,
                        [],
                    ),
                    source_link=source_link,
                )

        except Exception as exc:
            batch_variables = [
                metric.get("variable", "")
                for metric in batch_metrics
            ]

            errors.append(
                f"RAG recovery failed for batch {batch_number} "
                f"({', '.join(batch_variables)}): {exc}"
            )

            logger.exception(
                "RAG recovery failed for batch %s.",
                batch_number,
            )


def rag_recovery(state: FinancialGraphState) -> dict:
    excel_data = list(state.get("excel_data", []) or [])

    selected_pages = sorted(
        state.get("selected_pages", []) or [],
        key=lambda page: _safe_int(
            page.get("page_number", page.get("page)),
            -1,
        ),
    )

    errors = list(state.get("errors", []) or [])

 
   selected_pages = sorted(
       state.get("selected_pages", []) or [],
       key=lambda page: _safe_int(
           page.get("page_number", page.get("page")),
           -1,
       ),
   )


    if not selected_pages:
        empty = [
            _empty_answer(metric)
            for metric in excel_data
        ]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + [
                "No selected pages available for RAG."
            ],
            "use_rag": False,
        }

    years = detect_years(selected_pages) or [None]

    answers_by_year = {
        year: [
            _empty_answer(metric)
            for metric in excel_data
        ]
        for year in years
    }

    metrics = sorted(
        excel_data,
        key=lambda metric: (
            str(metric.get("worksheet", "")),
            _safe_int(metric.get("row_id")),
        ),
    )

    metrics = _filter_test_worksheet(metrics)

    if not metrics:
        latest = years[0]
        answers = answers_by_year.get(latest, [])

        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    direct_metrics = [
        metric for metric in metrics
        if _get_processing_type(metric) == "EXTRACT"
    ]

    subtotal_metrics = [
        metric for metric in metrics
        if _get_processing_type(metric) == "CALCULATE"
    ]

    if subtotal_metrics:
        logger.info(
            "Skipping direct extraction for %s subtotal metrics: %s",
            len(subtotal_metrics),
            [metric.get("variable") for metric in subtotal_metrics],
        )

    if not direct_metrics:
        latest = years[0]
        answers = answers_by_year.get(latest, [])

        return {
            "original_answers": answers,
            "answers": answers,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    settings = get_settings()

    source_link = (
        settings.sharepoint_link
        + state.get("pdf_file_name", "").replace(" ", "%20")
    )

    try:
        embedding_model = AzureOpenAIEmbeddings(
            azure_deployment=settings.rag_embedding_model,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION",
                settings.azure_openai_api_version,
            ),
        )

        vectorstore = _build_inmemory_index(
            pages=selected_pages,
            embedding_model=embedding_model,
            chunk_size=_safe_int(settings.rag_chunk_size, 2000),
            chunk_overlap=_safe_int(settings.rag_chunk_overlap, 200),
            page_char_limit=_safe_int(
                getattr(settings, "rag_page_char_limit", 4000),
                4000,
            ),
        )

        if vectorstore is None:
            raise ValueError("Unable to build the RAG index.")

        llm = create_llm(
            azure_deployment=settings.rag_llm_model,
            top_p=1.0,
        )

        try:
            llm = llm.bind(
                temperature=0.0,
                seed=42,
            )
        except Exception:
            llm = llm.bind(temperature=0.0)

        structured_llm = (
            llm.with_structured_output(MultiYearExtractionResponse)
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )

    except Exception as exc:
        logger.exception("RAG initialization failed.")

        return {
            "errors": errors + [
                f"RAG initialization failed: {exc}"
            ],
            "use_rag": False,
        }

    retrieve_k = max(
        _safe_int(settings.rag_similarity_top_k, 10)
        * max(
            _safe_int(
                getattr(settings, "rag_retrieve_multiplier", 1),
                1,
            ),
            1,
        ),
        20,
    )

    rerank_top_n = max(
        _safe_int(settings.rag_rerank_top_n, 8),
        1,
    )

    _extract_metric_batches(
        metrics=direct_metrics,
        years=years,
        answers_by_year=answers_by_year,
        vectorstore=vectorstore,
        structured_llm=structured_llm,
        settings=settings,
        source_link=source_link,
        retrieve_k=retrieve_k,
        rerank_top_n=rerank_top_n,
        errors=errors,
    )

    latest = years[0]
    answers = answers_by_year.get(latest, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": "in-memory-chroma",
    }

