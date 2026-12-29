"""Retrieval-only RAG pipeline for financial spreading."""

import json
import logging
import re
from functools import lru_cache
from uuid import uuid4

from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.retrieval import retrieve_from_llama_store
from graph.graph_state import FinancialGraphState

logger = logging.getLogger(__name__)

TABLE_LINE_RE = re.compile(
    r"(?:\t| {2,}|\|)|"
    r"(?:\b\d[\d,.()%\-]*\b.*\b\d[\d,.()%\-]*\b)"
)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

MAX_CHUNK_SIZE = 1800
MAX_TABLE_ROWS = 24
SENTENCE_OVERLAP = 1


def _filter_selected_pages(pdf_pages, selected_pages):
    """Filter parsed PDF pages using page numbers selected by select_pages."""

    selected_numbers = set()

    for page in selected_pages:
        if not isinstance(page, dict):
            continue

        number = page.get("page_number")
        try:
            if number is not None:
                selected_numbers.add(int(number))
        except (TypeError, ValueError):
            logger.warning("Invalid selected page number: %s", number)

    if not selected_numbers:
        return []

    filtered_pages = []

    for page in pdf_pages:
        if not isinstance(page, dict):
            continue

        metadata = page.get("metadata") or {}

        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        number = page.get("page_number", page.get("page"))

        if number is None and isinstance(metadata, dict):
            number = metadata.get("page_number", metadata.get("page"))

        try:
            number = int(number)
        except (TypeError, ValueError):
            continue

        if number in selected_numbers:
            filtered_pages.append(page)

    return filtered_pages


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
        text = str(
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        ).strip()

        if not text:
            continue

        metadata = page.get("metadata") or {}

        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        number = page.get("page_number", page.get("page"))

        if number is None:
            number = metadata.get("page_number", metadata.get("page"))

        try:
            page_number = int(number) if number is not None else index
        except (TypeError, ValueError):
            logger.warning("Skipping page with invalid page number: %s", number)
            continue

        source = str(page.get("source") or "annual_report")
        blocks = []
        current_type = None
        current_lines = []

        def flush_block():
            if current_lines:
                blocks.append((current_type, "\n".join(current_lines)))
                current_lines.clear()

        for line in text.splitlines():
            if not line.strip():
                flush_block()
                current_type = None
                continue

            numeric_tokens = re.findall(r"\(?-?\d[\d,.]*%?\)?", line)
            is_table = bool(TABLE_LINE_RE.search(line)) or (
                len(numeric_tokens) >= 2 and len(line.split()) >= 3
            )
            block_type = "table" if is_table else "narrative"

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

                continue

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

                    current = current[-SENTENCE_OVERLAP:]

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
    """Build a retrieval query from the financial metric."""

    return "\n".join(
        part for part in (
            str(metric.get("variable") or "").replace("_", " "),
            str(metric.get("worksheet") or "").replace("_", " "),
            str(metric.get("description") or ""),
            f"Formula: {metric.get('formula') or ''}",
            f"Remarks: {metric.get('remarks') or ''}",
            f"Additional rules: {metric.get('additional_rules') or ''}",
        )
        if part.strip()
    )


@lru_cache(maxsize=2)
def _get_reranker(model_name):
    return CrossEncoder(model_name)


def _retrieve_chunks(query, collection_name, settings):
    """Retrieve and optionally rerank relevant chunks."""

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

    for item in retrieved:
        text = str(item.get("text") or item.get("content") or "").strip()

        if not text:
            continue

        metadata = item.get("metadata") or {}

        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        try:
            page_number = int(
                metadata.get("page_number", metadata.get("page_no", -1))
            )
        except (TypeError, ValueError):
            page_number = -1

        chunks.append({
            "text": text,
            "page_number": page_number,
            "chunk_type": metadata.get("chunk_type", "unknown"),
            "similarity_score": float(item.get("similarity_score") or 0),
            "metadata": metadata,
        })

    if not chunks:
        return []

    if not getattr(settings, "rag_rerank_enabled", True):
        return chunks

    try:
        scores = _get_reranker(settings.rag_rerank_model).predict([
            (query, chunk["text"]) for chunk in chunks
        ])

        for chunk, score in zip(chunks, scores):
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


def _build_result(metric, chunks, source_link):
    """Build a retrieval result without generating a financial answer."""

    evidence_pages = list(dict.fromkeys(
        chunk["page_number"]
        for chunk in chunks
        if chunk["page_number"] >= 0
    ))
    page_number = evidence_pages[0] if evidence_pages else -1

    source_text = "\n\n".join(
        f"[PDF page {chunk['page_number']} | {chunk['chunk_type']}]\n"
        f"{chunk['text']}"
        for chunk in chunks
    )

    return {
        "worksheet": metric.get("worksheet"),
        "variable": metric.get("variable"),
        "answer": "N/A",
        "confidence": 0.0,
        "page_number": page_number,
        "evidence_pages": evidence_pages,
        "source_fields": [],
        "formula": metric.get("formula"),
        "source_heading": None,
        "source_text": source_text,
        "source_link": (
            f"{source_link}#page={page_number}"
            if source_link != "N/A" and page_number >= 0
            else "N/A"
        ),
        "rag_extracted": "No",
        "retrieved_chunks": chunks,
    }


def extract_financial_metrics(state: FinancialGraphState) -> dict:
    """Index selected PDF pages and retrieve evidence for each metric."""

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

    pdf_pages = list(state.get("pdf_pages", []) or [])
    selected_pages = list(state.get("selected_pages", []) or [])
    pages = _filter_selected_pages(pdf_pages, selected_pages)

    if not metrics or not pages:
        reason = (
            "no template metrics supplied."
            if not metrics
            else "no valid selected PDF pages supplied."
        )
        errors.append(f"RAG skipped: {reason}")

        empty_answers = [
            _build_result(metric, [], "N/A")
            for metric in metrics
        ]

        return {
            "original_answers": empty_answers,
            "answers": empty_answers,
            "answers_by_year": {},
            "years": [],
            "errors": errors,
            "use_rag": False,
        }

    try:
        documents = _prepare_documents(pages)

        if not documents:
            raise ValueError("No usable chunks were created from selected pages.")

        collection_name = f"rag_fin_{uuid4().hex[:20]}"

        index_chunks_llama(
            {
                "collection_name": collection_name,
                "chunks": documents,
            },
            embedding_model_name=settings.rag_embedding_model,
            sentence_window_retrieval=False,
        )

    except Exception as exc:
        logger.exception("RAG preparation or indexing failed.")
        errors.append(f"RAG preparation/indexing failed: {exc}")

        empty_answers = [
            _build_result(metric, [], "N/A")
            for metric in metrics
        ]

        return {
            "original_answers": empty_answers,
            "answers": empty_answers,
            "answers_by_year": {},
            "years": [],
            "errors": errors,
            "use_rag": False,
        }

    base_link = str(getattr(settings, "sharepoint_link", "") or "")
    filename = str(state.get("pdf_file_name") or "").replace(" ", "%20")
    source_link = (
        f"{base_link}{filename}" if base_link and filename else "N/A"
    )

    answers = []

    for metric in sorted(
        metrics,
        key=lambda item: (
            str(item.get("worksheet") or ""),
            str(item.get("row_id") or ""),
            str(item.get("variable") or ""),
        ),
    ):
        try:
            chunks = _retrieve_chunks(
                _metric_query(metric),
                collection_name,
                settings,
            )
            answers.append(_build_result(metric, chunks, source_link))

        except Exception as exc:
            logger.exception(
                "Retrieval failed for %s",
                metric.get("variable"),
            )
            errors.append(
                f"Retrieval failed for "
                f"{metric.get('worksheet')}.{metric.get('variable')}: {exc}"
            )
            answers.append(_build_result(metric, [], source_link))

    return {
        "original_answers": answers,
        "answers": answers,
        "answers_by_year": {},
        "years": [],
        "errors": errors,
        "use_rag": True,
        "rag_mode": "retrieval_only",
        "rag_collection_name": collection_name,
    }
