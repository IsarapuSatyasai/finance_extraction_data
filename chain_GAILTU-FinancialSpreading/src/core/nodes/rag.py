
"""Financial spreading RAG pipeline."""

import json
import logging
import re
from functools import lru_cache
from uuid import uuid4

from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.llm import create_llm
from custom_lcel_components.retrieval import retrieve_from_llama_store
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import detect_years, normalize_answer_sign
from prompts.rag_prompt import RAG_SYSTEM_PROMPT, build_rag_user_prompt
from prompts.user_prompt import get_user_prompt

logger = logging.getLogger(__name__)

TABLE_LINE_RE = re.compile(
    r"(?:\t| {2,}|\|)|"
    r"(?:\b\d[\d,.()%\-]*\b.*\b\d[\d,.()%\-]*\b)"
)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
MISSING_VALUES = {"", "N/A", "NA", "NONE", "NULL"}

MAX_CHUNK_SIZE = 1800
MAX_TABLE_ROWS = 24
SENTENCE_OVERLAP = 1


def _chunk_document(text, page_number, source, chunk_type):
    metadata = {
        "page_number": page_number,
        "page_no": str(page_number),
        "source": source,
        "chunk_type": chunk_type,
    }
    return {
        "text": text.strip(),
        "metadata": json.dumps(metadata, ensure_ascii=False),
    }


def _prepare_documents(pages):
    """Create sentence-based narrative and table chunks."""

    documents = []
    seen = set()

    for index, page in enumerate(pages, start=1):
        if isinstance(page, dict):
            text = str(
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            ).strip()
            metadata = page.get("metadata") or {}
            source = str(page.get("source") or "annual_report")
            number = page.get("page_number", page.get("page"))
        else:
            text = str(getattr(page, "page_content", "") or "").strip()
            metadata = getattr(page, "metadata", {}) or {}
            source = "annual_report"
            number = None

        if not text:
            continue

        try:
            page_number = int(
                number if number is not None
                else metadata.get("page_number", metadata.get("page", index - 1))
            )
            if number is None and "page_number" not in metadata:
                page_number += 1
        except (TypeError, ValueError):
            page_number = index

        blocks = []
        current_type = None
        current_lines = []

        def flush_block():
            if current_lines:
                blocks.append((current_type, "\n".join(current_lines).strip()))
                current_lines.clear()

        for line in text.splitlines():
            if not line.strip():
                flush_block()
                current_type = None
                continue

            table_line = bool(TABLE_LINE_RE.search(line))
            if not table_line:
                numeric_tokens = re.findall(
                    r"\(?-?\d[\d,.]*%?\)?", line
                )
                table_line = (
                    len(numeric_tokens) >= 2
                    and len(line.split()) >= 3
                )

            block_type = "table" if table_line else "narrative"

            if block_type != current_type:
                flush_block()
                current_type = block_type

            current_lines.append(line.rstrip())

        flush_block()

        for block_type, block_text in blocks:
            if block_type == "table":
                rows = [
                    row for row in block_text.splitlines()
                    if row.strip()
                ]
                headers = rows[:min(2, len(rows))]
                body = rows[len(headers):]

                groups = (
                    [
                        headers + body[start:start + MAX_TABLE_ROWS]
                        for start in range(0, len(body), MAX_TABLE_ROWS)
                    ]
                    if body else [headers]
                )

                for group in groups:
                    chunk = _chunk_document(
                        "\n".join(group),
                        page_number,
                        source,
                        "financial_table",
                    )
                    key = chunk["text"].casefold(), chunk["metadata"]

                    if key not in seen:
                        seen.add(key)
                        documents.append(chunk)

            else:
                sentences = [
                    sentence.strip()
                    for sentence in SENTENCE_RE.split(
                        " ".join(block_text.split())
                    )
                    if sentence.strip()
                ]

                current = []

                for sentence in sentences:
                    candidate = " ".join(current + [sentence])

                    if current and len(candidate) > MAX_CHUNK_SIZE:
                        chunk = _chunk_document(
                            " ".join(current),
                            page_number,
                            source,
                            "narrative",
                        )
                        key = chunk["text"].casefold(), chunk["metadata"]

                        if key not in seen:
                            seen.add(key)
                            documents.append(chunk)

                        current = (
                            current[-SENTENCE_OVERLAP:]
                            if SENTENCE_OVERLAP else []
                        )

                    current.append(sentence)

                if current:
                    chunk = _chunk_document(
                        " ".join(current),
                        page_number,
                        source,
                        "narrative",
                    )
                    key = chunk["text"].casefold(), chunk["metadata"]

                    if key not in seen:
                        seen.add(key)
                        documents.append(chunk)

    return documents


def _metric_query(metric):
    return "\n".join(
        part for part in [
            str(metric.get("variable") or "").replace("_", " "),
            str(metric.get("worksheet") or "").replace("_", " "),
            str(metric.get("description") or ""),
            f"Formula: {metric.get('formula') or ''}",
            f"Remarks: {metric.get('remarks') or ''}",
            f"Additional rules: {metric.get('additional_rules') or ''}",
        ]
        if part.strip()
    )


def _retrieve_chunks(query, collection_name, settings):
    retrieved = retrieve_from_llama_store(
        {
            "question": query,
            "collection_name": collection_name,
        },
        embedding_model_name=settings.rag_embedding_model,
        similarity_top_k=max(int(settings.rag_similarity_top_k or 12), 1),
        hybrid_search_args=None,
    )

    chunks = []

    for chunk in retrieved:
        text = str(chunk.get("text") or chunk.get("content") or "").strip()
        if not text:
            continue

        metadata = chunk.get("metadata") or {}

        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        chunks.append({
            "text": text,
            "page_number": int(
                metadata.get("page_number", metadata.get("page_no", -1))
            ),
            "chunk_type": metadata.get("chunk_type", "unknown"),
            "similarity_score": float(chunk.get("similarity_score") or 0),
            "metadata": metadata,
        })

    if not chunks or not getattr(settings, "rag_rerank_enabled", True):
        return chunks

    try:
        ranked = _get_reranker(settings.rag_rerank_model).predict([
            (query, chunk["text"]) for chunk in chunks
        ])

        for chunk, score in zip(chunks, ranked):
            chunk["rerank_score"] = float(score)

        chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )
    except Exception:
        logger.exception("Reranking failed; using retrieval ranking.")
        chunks.sort(
            key=lambda item: item["similarity_score"],
            reverse=True,
        )

    return chunks[:max(int(settings.rag_rerank_top_n or 8), 1)]


@lru_cache(maxsize=2)
def _get_reranker(model_name):
    return CrossEncoder(model_name)


def _apply_answer(
    answer,
    metric,
    years,
    answers_by_year,
    chunks,
    source_link,
):
    year = getattr(answer, "year", None)

    if year is None:
        if len(years) != 1:
            return
        year = years[0]

    if year not in answers_by_year:
        return

    if (
        str(getattr(answer, "worksheet", "")).strip().casefold()
        != str(metric.get("worksheet") or "").strip().casefold()
        or str(getattr(answer, "variable", "")).strip().casefold()
        != str(metric.get("variable") or "").strip().casefold()
    ):
        return

    value = normalize_answer_sign(
        str(getattr(answer, "answer", "") or "").strip()
    )

    if value.upper() in MISSING_VALUES:
        return

    try:
        page_number = int(getattr(answer, "page_number", -1))
    except (TypeError, ValueError):
        page_number = -1

    evidence_pages = {
        chunk["page_number"]
        for chunk in chunks
        if chunk["page_number"] >= 0
    }

    if (
        page_number >= 0
        and evidence_pages
        and page_number not in evidence_pages
    ):
        logger.warning(
            "Rejected unsupported page %s for %s",
            page_number,
            metric.get("variable"),
        )
        return

    result = next(
        (
            item for item in answers_by_year[year]
            if (
                str(item.get("worksheet") or "").strip().casefold()
                == str(metric.get("worksheet") or "").strip().casefold()
                and str(item.get("variable") or "").strip().casefold()
                == str(metric.get("variable") or "").strip().casefold()
            )
        ),
        None,
    )

    if result is None:
        return

    result.update({
        "answer": value,
        "confidence": max(
            0.0,
            min(1.0, float(getattr(answer, "confidence", 0) or 0)),
        ),
        "page_number": page_number,
        "source_fields": getattr(answer, "source_fields", None) or [],
        "formula": metric.get("formula"),
        "source_heading": getattr(answer, "source_heading", None),
        "source_text": getattr(answer, "source_text", None) or "",
        "source_link": (
            f"{source_link}#page={page_number}"
            if source_link != "N/A" and page_number >= 0
            else "N/A"
        ),
        "rag_extracted": "Yes",
        "retrieved_chunks": chunks,
    })


def extract_financial_metrics(state: FinancialGraphState) -> Dict[str, Any]:
    """Index PDF chunks, retrieve evidence, and extract financial metrics."""

    settings = get_settings()
    errors = list(state.get("errors", []) or [])

    metrics = [
        dict(metric)
        for metric in (state.get("excel_data", []) or [])
        if (
            str(metric.get("variable") or "").strip()
            and str(metric["variable"]).strip().casefold()
            not in {"table_name", "table_description"}
        )
    ]

    pages = list(state.get("pdf_pages", []) or [])

    if not metrics or not pages:
        errors.append(
            "RAG skipped: "
            + ("no template metrics supplied." if not metrics
               else "no parsed PDF pages supplied.")
        )
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors,
            "use_rag": False,
        }

    years = detect_years(pages) or [None]
    answers_by_year = {
        year: [
            {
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
            for metric in metrics
        ]
        for year in years
    }

    try:
        documents = _prepare_documents(pages)

        if not documents:
            raise ValueError("No usable document chunks were created.")

        collection_name = f"rag_fin_{uuid4().hex[:20]}"

        index_chunks_llama(
            {
                "collection_name": collection_name,
                "chunks": documents,
            },
            embedding_model_name=settings.rag_embedding_model,
            sentence_window_retrieval=False,
        )

        llm = create_llm(
            azure_deployment=settings.rag_llm_model,
            top_p=1.0,
            temperature=0.0,
        )

        structured_llm = (
            llm.with_structured_output(MultiYearExtractionResponse)
            .with_retry(
                wait_exponential_jitter=True,
                stop_after_attempt=3,
            )
        )

    except Exception as exc:
        logger.exception("RAG preparation or indexing failed.")
        errors.append(f"RAG preparation/indexing failed: {exc}")

        empty = [
            {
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
            for metric in metrics
        ]

        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    base_link = str(getattr(settings, "sharepoint_link", "") or "")
    filename = str(state.get("pdf_file_name") or "").replace(" ", "%20")
    source_link = f"{base_link}{filename}" if base_link and filename else "N/A"

    for metric in sorted(
        metrics,
        key=lambda item: (
            str(item.get("worksheet") or ""),
            int(item.get("row_id") or 0),
            str(item.get("variable") or ""),
        ),
    ):
        query = _metric_query(metric)

        try:
            chunks = _retrieve_chunks(query, collection_name, settings)

            if not chunks:
                logger.info(
                    "No evidence found for %s",
                    metric.get("variable"),
                )
                continue

            context = "\n\n".join(
                f"[PDF page {chunk['page_number']} | "
                f"{chunk['chunk_type']}]\n{chunk['text']}"
                for chunk in chunks
            )

            prompt = build_rag_user_prompt(
                user_prompt=get_user_prompt([metric]),
                years=years,
                context=context,
                excel_data=metrics,
                worksheet=str(metric.get("worksheet") or ""),
                metric=metric,
            )

            response: MultiYearExtractionResponse = structured_llm.invoke([
                ("system", RAG_SYSTEM_PROMPT),
                ("human", prompt),
            ])

            errors.extend(response.errors or [])

            for answer in response.answers or []:
                _apply_answer(
                    answer,
                    metric,
                    years,
                    answers_by_year,
                    chunks,
                    source_link,
                )

            for year_answers in answers_by_year.values():
                for item in year_answers:
                    if (
                        str(item.get("worksheet") or "").casefold()
                        == str(metric.get("worksheet") or "").casefold()
                        and str(item.get("variable") or "").casefold()
                        == str(metric.get("variable") or "").casefold()
                    ):
                        item["retrieved_chunks"] = chunks

        except Exception as exc:
            logger.exception(
                "Extraction failed for %s",
                metric.get("variable"),
            )
            errors.append(
                f"RAG extraction failed for "
                f"{metric.get('worksheet')}.{metric.get('variable')}: {exc}"
            )

    latest_year = years[0] if years else None
    answers = answers_by_year.get(latest_year, [])

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "use_rag": True,
        "rag_collection_name": collection_name,
    }
