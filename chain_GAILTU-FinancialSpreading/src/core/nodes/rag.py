
"""Extract financial metrics from annual reports using embedding retrieval.

The node indexes PDF page chunks with the configured embedding model,
retrieves relevant evidence for each template metric, and extracts
matching financial values deterministically. Results are organised by
financial year and retain their supporting page and source evidence.
"""

import json
import logging
import re
from uuid import uuid4

from config import get_settings
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.retrieval import retrieve_from_llama_store
from graph.graph_state import FinancialGraphState
from nodes.answer_questions import detect_years, normalize_answer_sign

logger = logging.getLogger(__name__)

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(
    r"\(?-?\d[\d,]*(?:\.\d+)?%?\)?"
)
TABLE_DELIMITER_RE = re.compile(r"\t|\|| {2,}")
MISSING_VALUES = {"", "N/A", "NA", "NONE", "NULL"}
MAX_CHUNK_SIZE = 1800
MAX_TABLE_ROWS = 24


def _normalise(value):
    """Normalise labels for reliable text matching."""
    value = re.sub(r"[_\-–—/]+", " ", str(value or "").casefold())
    return re.sub(r"[^a-z0-9 ]+", " ", value).strip()


def _label_score(label, variable):
    """Measure the lexical match between a source label and metric."""
    source = _normalise(label)
    target = _normalise(variable)

    if not source or not target:
        return 0.0
    if source == target:
        return 1.0
    if source in target or target in source:
        return 0.9

    source_terms = set(source.split())
    target_terms = set(target.split())
    return len(source_terms & target_terms) / len(source_terms | target_terms)


def _make_chunk(text, page_number, source, chunk_type):
    metadata = {
        "page_number": page_number,
        "source": source,
        "chunk_type": chunk_type,
    }
    return {
        "text": text.strip(),
        "metadata": json.dumps(metadata, ensure_ascii=False),
    }


def _prepare_documents(pages):
    """Split report pages into bounded financial-table and narrative chunks."""
    documents = []
    seen = set()

    def add_chunk(text, page_number, source, chunk_type):
        if not text.strip():
            return
        chunk = _make_chunk(text, page_number, source, chunk_type)
        key = (chunk["text"].casefold(), chunk["metadata"])
        if key not in seen:
            seen.add(key)
            documents.append(chunk)

    for index, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            continue

        text = str(
            page.get("text")
            or page.get("content")
            or page.get("page_content")
            or ""
        ).strip()
        if not text:
            continue

        metadata = page.get("metadata") or {}
        try:
            page_number = int(
                page.get(
                    "page_number",
                    page.get("page", metadata.get("page_number", index)),
                )
            )
        except (TypeError, ValueError):
            page_number = index

        source = str(page.get("source") or "annual_report")
        table_lines = []
        narrative = []

        def flush_table():
            for start in range(0, len(table_lines), MAX_TABLE_ROWS):
                add_chunk(
                    "\n".join(table_lines[start:start + MAX_TABLE_ROWS]),
                    page_number,
                    source,
                    "financial_table",
                )
            table_lines.clear()

        def flush_narrative():
            current = ""
            for line in narrative:
                candidate = f"{current} {line}".strip()
                if current and len(candidate) > MAX_CHUNK_SIZE:
                    add_chunk(current, page_number, source, "narrative")
                    current = line
                else:
                    current = candidate
            if current:
                add_chunk(current, page_number, source, "narrative")
            narrative.clear()

        for line in text.splitlines():
            line = line.strip()
            if not line:
                flush_table()
                flush_narrative()
                continue

            numeric_tokens = NUMBER_RE.findall(line)
            is_table = bool(TABLE_DELIMITER_RE.search(line)) or (
                len(numeric_tokens) >= 2 and len(line.split()) >= 3
            )

            if is_table:
                flush_narrative()
                table_lines.append(line)
            else:
                flush_table()
                narrative.append(line)

        flush_table()
        flush_narrative()

    return documents


def _metric_query(metric):
    """Build a retrieval query from the template metric definition."""
    fields = (
        "variable",
        "description",
        "remarks",
        "additional_rules",
        "worksheet",
    )
    return " ".join(
        str(metric.get(field) or "").replace("_", " ")
        for field in fields
        if str(metric.get(field) or "").strip()
    )


def _retrieve_chunks(query, collection_name, settings):
    """Retrieve relevant chunks from the existing vector-store interface."""
    results = retrieve_from_llama_store(
        {
            "question": query,
            "collection_name": collection_name,
        },
        embedding_model_name=settings.rag_embedding_model,
        similarity_top_k=max(int(settings.rag_similarity_top_k or 12), 1),
        hybrid_search_args=None,
    )

    chunks = []
    for result in results or []:
        content = str(result.get("text") or result.get("content") or "").strip()
        if not content:
            continue

        metadata = result.get("metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        try:
            page_number = int(metadata.get("page_number", -1))
        except (TypeError, ValueError):
            page_number = -1

        chunks.append({
            "content": content,
            "page_number": page_number,
            "chunk_type": metadata.get("chunk_type", "unknown"),
            "similarity_score": float(result.get("similarity_score") or 0),
        })

    return chunks


def _split_cells(line):
    """Split a table row using its visible column delimiters."""
    if "|" in line:
        cells = line.split("|")
    elif "\t" in line:
        cells = line.split("\t")
    else:
        cells = re.split(r"\s{2,}", line)
    return [cell.strip() for cell in cells]


def _table_year_columns(lines):
    """Map reported years to their table column positions."""
    columns = {}
    for line in lines[:5]:
        for index, cell in enumerate(_split_cells(line)):
            match = YEAR_RE.search(cell)
            if match:
                columns[int(match.group())] = index
    return columns


def _extract_table_value(lines, metric, year):
    """Find a matching table row and return its value for the requested year."""
    year_columns = _table_year_columns(lines)
    if year is not None and year not in year_columns:
        return None

    best = None
    best_score = 0.0

    for line in lines:
        cells = _split_cells(line)
        if len(cells) < 2:
            continue

        score = _label_score(cells[0], metric.get("variable"))
        if score < 0.5 or score <= best_score:
            continue

        if year is not None:
            column = year_columns[year]
            values = [cells[column]] if column < len(cells) else []
        else:
            values = cells[1:]

        for cell in values:
            numbers = NUMBER_RE.findall(cell)
            if not numbers:
                continue

            value = str(normalize_answer_sign(numbers[0]))
            if value.upper() in MISSING_VALUES:
                continue

            best = {
                "answer": value,
                "label_score": score,
                "source_text": line,
            }
            best_score = score
            break

    return best


def _extract_narrative_value(text, metric, year):
    """Extract a value from a narrative statement containing the metric label."""
    variable = str(metric.get("variable") or "").strip()
    if not variable:
        return None

    pattern = (
        rf"{re.escape(variable)}\s*[:\-–]\s*"
        rf"({NUMBER_RE.pattern})"
    )

    for match in re.finditer(pattern, text, re.IGNORECASE):
        context = text[
            max(0, match.start() - 100):
            min(len(text), match.end() + 100)
        ]

        if year is not None and str(year) not in YEAR_RE.findall(context):
            continue

        value = str(normalize_answer_sign(match.group(1)))
        if value.upper() in MISSING_VALUES:
            continue

        return {
            "answer": value,
            "label_score": 0.65,
            "source_text": context.strip(),
        }

    return None


def _find_candidate(metric, year, chunks):
    """Select the strongest matching value from retrieved evidence."""
    candidates = []

    for chunk in chunks:
        if chunk["chunk_type"] == "financial_table":
            result = _extract_table_value(
                chunk["content"].splitlines(),
                metric,
                year,
            )
        else:
            result = _extract_narrative_value(
                chunk["content"],
                metric,
                year,
            )

        if result is None:
            continue

        similarity = max(0.0, min(1.0, chunk["similarity_score"]))
        confidence = (
            result["label_score"] * 0.7 + similarity * 0.3
        )

        candidates.append({
            "answer": result["answer"],
            "confidence": round(confidence, 4),
            "page_number": chunk["page_number"],
            "source_fields": [metric.get("variable")],
            "formula": metric.get("formula"),
            "source_heading": metric.get("variable"),
            "source_text": result["source_text"],
            "source_link": "N/A",
            "rag_extracted": "Yes",
            "retrieved_chunks": chunks,
        })

    return max(candidates, key=lambda item: item["confidence"], default=None)


def _empty_answer(metric):
    """Create a consistent empty result for an unmatched template metric."""
    return {
        "worksheet": metric.get("worksheet"),
        "variable": metric.get("variable"),
        "answer": "N/A",
        "confidence": 0.0,
        "page_number": -1,
        "source_fields": [],
        "formula": metric.get("formula"),
        "source_heading": None,
        "source_text": "",
        "source_link": "N/A",
        "rag_extracted": "No",
        "retrieved_chunks": [],
    }


def _source_link(settings, filename, page_number):
    """Build an Excel hyperlink to the supporting PDF page."""
    base = str(getattr(settings, "sharepoint_link", "") or "")
    filename = str(filename or "").replace(" ", "%20")

    if not base or not filename or page_number < 0:
        return "N/A"

    url = f"{base}{filename}#page={page_number}"
    return f'=HYPERLINK("{url}", "Page {page_number}")'


def extract_financial_metrics(state: FinancialGraphState) -> dict:
    """Retrieve report evidence and populate template metrics by financial year."""
    settings = get_settings()
    errors = list(state.get("errors", []) or [])
    metrics = [
        dict(metric)
        for metric in state.get("excel_data", []) or []
        if str(metric.get("variable") or "").strip()
        and str(metric.get("variable") or "").strip().casefold()
        not in {"table_name", "table_description"}
    ]
    pages = list(state.get("selected_pages") or state.get("pdf_pages") or [])

    if not metrics or not pages:
        errors.append(
            "RAG skipped: "
            + ("no template metrics supplied." if not metrics
               else "no parsed PDF pages supplied.")
        )
        return {
            "answers_by_year": {},
            "years": [],
            "errors": errors,
            "use_rag": False,
        }

    years = detect_years(pages) or [None]
    answers_by_year = {
        year: [_empty_answer(metric) for metric in metrics]
        for year in years
    }

    try:
        documents = _prepare_documents(pages)
        if not documents:
            raise ValueError("No usable PDF chunks were created.")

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
        logger.exception("RAG indexing failed.")
        errors.append(f"RAG indexing failed: {exc}")
        return {
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "use_rag": False,
        }

    filename = state.get("pdf_file_name", "")

    for metric in metrics:
        query = _metric_query(metric)
        if not query:
            continue

        try:
            chunks = _retrieve_chunks(query, collection_name, settings)
            if not chunks:
                continue

            for year in years:
                candidate = _find_candidate(metric, year, chunks)
                if candidate is None:
                    continue

                candidate.update({
                    "worksheet": metric.get("worksheet"),
                    "variable": metric.get("variable"),
                    "source_link": _source_link(
                        settings,
                        filename,
                        candidate["page_number"],
                    ),
                })

                for answer in answers_by_year[year]:
                    if (
                        answer["worksheet"] == metric.get("worksheet")
                        and answer["variable"] == metric.get("variable")
                    ):
                        answer.update(candidate)
                        break

        except Exception as exc:
            logger.exception(
                "Extraction failed for %s.%s",
                metric.get("worksheet"),
                metric.get("variable"),
            )
            errors.append(
                f"RAG extraction failed for "
                f"{metric.get('worksheet')}.{metric.get('variable')}: {exc}"
            )

    return {

    "answers_by_year": answers_by_year,
    "years": [year for year in years if year is not None],
    "errors": errors,
    "rag_collection_name": collection_name,

    }
