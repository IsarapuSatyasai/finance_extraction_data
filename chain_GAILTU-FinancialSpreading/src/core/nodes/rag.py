"""Financial Spreading RAG node.

The node prepares financial-aware chunks, indexes them, retrieves evidence for
each CreditLens metric, reranks the evidence, and extracts structured answers.
"""

import json
import logging
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sentence_transformers import CrossEncoder

from config import get_settings
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.llm import create_llm
from custom_lcel_components.retrieval import retrieve_from_llama_store
from graph.graph_state import FinancialGraphState
from models import MultiYearExtractionResponse
from nodes.answer_questions import detect_years, normalize_answer_sign
from prompts.rag_prompt import (
    RAG_SYSTEM_PROMPT,
    build_rag_user_prompt,
)
from prompts.user_prompt import get_user_prompt

logger = logging.getLogger(__name__)

TABLE_LINE_RE = re.compile(
    r"(?:\t| {2,}|\|)|"
    r"(?:\b\d[\d,.()%\-]*\b.*\b\d[\d,.()%\-]*\b)"
)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
MISSING_VALUES = {"", "N/A", "NA", "NONE", "NULL"}


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalise(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _get_page_text(page: Dict[str, Any]) -> str:
    return str(
        page.get("text")
        or page.get("content")
        or page.get("page_content")
        or ""
    ).strip()


def _get_page_number(page: Dict[str, Any], fallback: int) -> int:
    return _safe_int(page.get("page_number", page.get("page")), fallback)


def _metadata_json(metadata: Dict[str, Any]) -> str:
    return json.dumps(metadata, ensure_ascii=False)


def _make_document(
    text: str,
    page_number: int,
    source: str,
    chunk_type: str,
    section: Optional[str] = None,
) -> Dict[str, str]:
    metadata = {
        "page_no": str(page_number),
        "page_number": page_number,
        "source": source,
        "chunk_type": chunk_type,
    }
    if section:
        metadata["section"] = section
    return {"text": text.strip(), "metadata": _metadata_json(metadata)}


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if TABLE_LINE_RE.search(stripped):
        return True
    numeric_tokens = re.findall(r"\(?-?\d[\d,.]*%?\)?", stripped)
    return len(numeric_tokens) >= 2 and len(stripped.split()) >= 3


def _split_page_into_blocks(text: str) -> List[Dict[str, str]]:
    """Separate narrative blocks from table-like row sequences."""
    lines = [line.rstrip() for line in text.splitlines()]
    blocks: List[Dict[str, str]] = []
    narrative: List[str] = []
    table: List[str] = []

    def flush_narrative() -> None:
        value = "\n".join(narrative).strip()
        if value:
            blocks.append({"type": "narrative", "text": value})
        narrative.clear()

    def flush_table() -> None:
        value = "\n".join(table).strip()
        if value:
            blocks.append({"type": "table", "text": value})
        table.clear()

    for line in lines:
        if not line.strip():
            if table:
                flush_table()
            elif narrative and narrative[-1] != "":
                narrative.append("")
            continue

        if _is_table_line(line):
            flush_narrative()
            table.append(line)
        else:
            flush_table()
            narrative.append(line)

    flush_table()
    flush_narrative()
    return blocks


def _chunk_table_block(
    text: str,
    page_number: int,
    source: str,
    max_rows: int = 24,
) -> List[Dict[str, str]]:
    """Keep table headers with each row group instead of splitting by characters."""
    rows = [line for line in text.splitlines() if line.strip()]
    if not rows:
        return []

    header_count = min(2, len(rows))
    headers = rows[:header_count]
    body = rows[header_count:]
    if not body:
        body = []

    chunks = []
    if not body:
        return [
            _make_document(
                "\n".join(headers), page_number, source, "financial_table"
            )
        ]

    for start in range(0, len(body), max_rows):
        row_group = body[start:start + max_rows]
        chunk_text = "\n".join(headers + row_group)
        chunks.append(
            _make_document(
                chunk_text, page_number, source, "financial_table"
            )
        )
    return chunks


def _prepare_financial_documents(
    pages: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Prepare narrative and table chunks while retaining physical page metadata."""
    documents: List[Dict[str, str]] = []

    for index, page in enumerate(pages, start=1):
        text = _get_page_text(page)
        if not text:
            continue

        page_number = _get_page_number(page, index)
        source = str(page.get("source") or "annual_report")

        for block in _split_page_into_blocks(text):
            if block["type"] == "table":
                documents.extend(
                    _chunk_table_block(
                        block["text"],
                        page_number=page_number,
                        source=source,
                    )
                )
            else:
                documents.append(
                    _make_document(
                        block["text"],
                        page_number,
                        source,
                        "narrative",
                    )
                )

    return _deduplicate_documents(documents)


def _deduplicate_documents(
    documents: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    seen = set()
    unique = []

    for document in documents:
        metadata = _parse_chunk_metadata(document)
        key = (
            document["text"].strip().casefold(),
            metadata.get("page_number", metadata.get("page_no")),
            metadata.get("source"),
            metadata.get("chunk_type"),
            metadata.get("section"),
        )

        if key[0] and key not in seen:
            seen.add(key)
            unique.append(document)

    return unique

def _build_metric_query(metric: Dict[str, Any]) -> str:
    parts = [
        str(metric.get("variable") or "").replace("_", " "),
        str(metric.get("worksheet") or "").replace("_", " "),
        str(metric.get("description") or ""),
        f"Formula: {metric.get('formula') or ''}",
        f"Remarks: {metric.get('remarks') or ''}",
        f"Additional rules: {metric.get('additional_rules') or ''}",
    ]
    return "\n".join(part.strip() for part in parts if part.strip())


def _parse_chunk_metadata(chunk: Dict[str, Any]) -> Dict[str, Any]:
    metadata = chunk.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = {}
    return metadata if isinstance(metadata, dict) else {}


def _normalise_retrieved_chunks(
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    normalised = []
    for chunk in chunks:
        text = str(chunk.get("text") or chunk.get("content") or "").strip()
        if not text:
            continue

        metadata = _parse_chunk_metadata(chunk)
        page_number = _safe_int(
            metadata.get("page_number", metadata.get("page_no")),
            -1,
        )
        normalised.append({
            "text": text,
            "content": text,
            "page_number": page_number,
            "source": metadata.get("source", "annual_report"),
            "chunk_type": metadata.get("chunk_type", "unknown"),
            "similarity_score": _safe_float(
                chunk.get("similarity_score")
            ),
            "metadata": metadata,
        })
    return normalised


@lru_cache(maxsize=2)
def _get_reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _rerank_chunks(
    question: str,
    chunks: List[Dict[str, Any]],
    model_name: str,
    top_n: int,
) -> List[Dict[str, Any]]:
    if not chunks:
        return []

    try:
        model = _get_reranker(model_name)
        pairs = [(question, chunk["text"]) for chunk in chunks]
        scores = model.predict(pairs)

        ranked = []

        for chunk, score in zip(chunks, scores):
            item = dict(chunk)
            item["rerank_score"] = float(score)
            ranked.append(item)

        ranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return ranked[:top_n]

    except Exception:
        logger.exception(
            "Reranking unavailable; using retrieval similarity scores."
        )

        return sorted(
            chunks,
            key=lambda item: _safe_float(
                item.get("similarity_score")
            ),
            reverse=True,
        )[:top_n]


def _format_evidence(chunks: List[Dict[str, Any]]) -> str:
    evidence = []
    for index, chunk in enumerate(chunks, start=1):
        page = chunk.get("page_number", -1)
        page_label = str(page) if page >= 0 else "unknown"
        evidence.append(
            f"[Evidence {index} | PDF page {page_label} | "
            f"{chunk.get('chunk_type', 'unknown')}]\n{chunk['text']}"
        )
    return "\n\n".join(evidence)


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


def _initialise_answers(
    metrics: List[Dict[str, Any]],
    years: List[Any],
) -> Dict[Any, List[Dict[str, Any]]]:
    return {
        year: [_empty_answer(metric) for metric in metrics]
        for year in years
    }


def _format_existing_answers(
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    worksheet: str,
) -> str:
    lines = []
    for year, answers in answers_by_year.items():
        values = [
            f"{item.get('variable')}={item.get('answer')}"
            for item in answers
            if (
                item.get("worksheet") == worksheet
                and str(item.get("answer") or "").upper() not in MISSING_VALUES
                and _safe_float(item.get("confidence")) >= 0.85
            )
        ]
        if values:
            lines.append(f"{year}: " + "; ".join(values))
    return "\n".join(lines)


def _build_source_link(settings: Any, state: FinancialGraphState) -> str:
    base = str(getattr(settings, "sharepoint_link", "") or "")
    filename = str(state.get("pdf_file_name") or "").replace(" ", "%20")
    return f"{base}{filename}" if base and filename else "N/A"


def _apply_extracted_answer(
    answer: Any,
    metric: Dict[str, Any],
    years: List[Any],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    retrieved_chunks: List[Dict[str, Any]],
    source_link: str,
) -> None:
    year = getattr(answer, "year", None)
    if year is None:
        if len(years) != 1:
            logger.warning(
                "Ignoring answer without a year for metric %s",
                metric.get("variable"),
            )
            return
        year = years[0]

    if year not in answers_by_year:
        return

    if (
        _normalise(getattr(answer, "worksheet", ""))
        != _normalise(metric.get("worksheet"))
        or _normalise(getattr(answer, "variable", ""))
        != _normalise(metric.get("variable"))
    ):
        return

    value = normalize_answer_sign(
        str(getattr(answer, "answer", "") or "").strip()
    )
    if value.upper() in MISSING_VALUES:
        return

    page_number = _safe_int(getattr(answer, "page_number", -1))
    evidence_pages = {
        chunk["page_number"]
        for chunk in retrieved_chunks
        if chunk.get("page_number", -1) >= 0
    }
    if page_number >= 0 and evidence_pages and page_number not in evidence_pages:
        logger.warning(
            "Rejected page %s for %s because it was not in retrieved evidence",
            page_number,
            metric.get("variable"),
        )
        return

    source_fields = [
        str(field).strip()
        for field in (getattr(answer, "source_fields", None) or [])
        if str(field).strip()
    ]
    matching_item = next(
        (
            item for item in answers_by_year[year]
            if (
                _normalise(item.get("worksheet"))
                == _normalise(metric.get("worksheet"))
                and _normalise(item.get("variable"))
                == _normalise(metric.get("variable"))
            )
        ),
        None,
    )
    if matching_item is None:
        return

    matching_item.update({
        "answer": value,
        "confidence": max(
            0.0,
            min(1.0, _safe_float(getattr(answer, "confidence", 0.0))),
        ),
        "page_number": page_number,
        "source_fields": source_fields,
        "formula": metric.get("formula"),
        "source_heading": getattr(answer, "source_heading", None),
        "source_text": getattr(answer, "source_text", None) or "",
        "source_link": (
            f"{source_link}#page={page_number}"
            if source_link != "N/A" and page_number >= 0 else "N/A"
        ),
        "rag_extracted": "Yes",
        "retrieved_chunks": retrieved_chunks,
    })


def _extract_metric(
    metric: Dict[str, Any],
    years: List[Any],
    excel_data: List[Dict[str, Any]],
    answers_by_year: Dict[Any, List[Dict[str, Any]]],
    collection_name: str,
    settings: Any,
    structured_llm: Any,
    source_link: str,
    errors: List[str],
) -> None:
    query = _build_metric_query(metric)
    try:
        retrieved = retrieve_from_llama_store(
            {
                "question": query,
                "collection_name": collection_name,
            },
            embedding_model_name=settings.rag_embedding_model,
            similarity_top_k=max(
                _safe_int(settings.rag_similarity_top_k, 12), 1
            ),
            hybrid_search_args=None,
        )
        chunks = _normalise_retrieved_chunks(retrieved)

        if getattr(settings, "rag_rerank_enabled", True):
            chunks = _rerank_chunks(
                question=query,
                chunks=chunks,
                model_name=settings.rag_rerank_model,
                top_n=max(_safe_int(settings.rag_rerank_top_n, 8), 1),
            )

        if not chunks:
            logger.info("No evidence retrieved for metric %s", metric.get("variable"))
            return

        for year_answers in answers_by_year.values():
            for item in year_answers:
                if (
                    _normalise(item.get("worksheet"))
                    == _normalise(metric.get("worksheet"))
                    and _normalise(item.get("variable"))
                    == _normalise(metric.get("variable"))
                ):
                    item["retrieved_chunks"] = chunks

        context = _format_evidence(chunks)
        prompt = build_rag_user_prompt(
            user_prompt=get_user_prompt([metric]),
            years=years,
            context=context,
            excel_data=excel_data,
            worksheet=str(metric.get("worksheet") or ""),
            already_extracted=_format_existing_answers(
                answers_by_year,
                str(metric.get("worksheet") or ""),
            ),
            metric=metric,
        )
        response: MultiYearExtractionResponse = structured_llm.invoke([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", prompt),
        ])
        errors.extend(response.errors or [])

        for answer in response.answers or []:
            _apply_extracted_answer(
                answer=answer,
                metric=metric,
                years=years,
                answers_by_year=answers_by_year,
                retrieved_chunks=chunks,
                source_link=source_link,
            )

    except Exception as exc:
        logger.exception(
            "RAG extraction failed for worksheet=%s metric=%s",
            metric.get("worksheet"),
            metric.get("variable"),
        )
        errors.append(
            f"RAG extraction failed for "
            f"{metric.get('worksheet')}.{metric.get('variable')}: {exc}"
        )


def extract_financial_metrics(
    state: FinancialGraphState,
) -> Dict[str, Any]:
    """Run retrieval-grounded extraction for every template metric."""
    settings = get_settings()
    errors = list(state.get("errors", []) or [])

    metrics = [
        dict(metric)
        for metric in (state.get("excel_data", []) or [])
        if (
            metric.get("variable")
            and str(metric.get("variable")).strip().casefold()
            not in {"table_name", "table_description"}
        )
    ]
    if not metrics:
        return {
            "original_answers": [],
            "answers": [],
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["RAG skipped: no template metrics were supplied."],
            "use_rag": False,
        }

    pages = list(state.get("pdf_pages", []) or [])
    if not pages:
        return {
            "original_answers": [_empty_answer(metric) for metric in metrics],
            "answers": [_empty_answer(metric) for metric in metrics],
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["RAG skipped: no parsed PDF pages were supplied."],
            "use_rag": False,
        }

    years = detect_years(pages) or [None]
    answers_by_year = _initialise_answers(metrics, years)

    try:
        documents = _prepare_financial_documents(pages)
        if not documents:
            raise ValueError("No usable narrative or financial-table chunks found.")

        collection_name = f"rag_fin_{uuid4().hex[:20]}"
        chunks = documents

        index_chunks_llama({
            "collection_name": collection_name,
            "chunks": chunks,
        }, embedding_model_name=settings.rag_embedding_model,
           sentence_window_retrieval=False)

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
        logger.exception("RAG document preparation or indexing failed")
        empty = [_empty_answer(metric) for metric in metrics]
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": _initialise_answers(metrics, years),
            "years": [year for year in years if year is not None],
            "errors": errors + [f"RAG preparation/indexing failed: {exc}"],
            "use_rag": False,
        }

    source_link = _build_source_link(settings, state)
    ordered_metrics = sorted(
        metrics,
        key=lambda item: (
            str(item.get("worksheet") or ""),
            _safe_int(item.get("row_id"), 0),
            str(item.get("variable") or ""),
        ),
    )

    for metric in ordered_metrics:
        _extract_metric(
            metric=metric,
            years=years,
            excel_data=metrics,
            answers_by_year=answers_by_year,
            collection_name=collection_name,
            settings=settings,
            structured_llm=structured_llm,
            source_link=source_link,
            errors=errors,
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