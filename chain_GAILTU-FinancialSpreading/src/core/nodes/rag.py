"""Extract financial metrics from annual reports using embedding retrieval."""

import json
import logging
import re
from uuid import uuid4

from config import get_settings
from custom_lcel_components.indexing import index_chunks_llama
from custom_lcel_components.retrieval import retrieve_from_llama_store
from graph.graph_state import FinancialGraphState
from nodes.utils.financial_helpers import (
    METRIC_SYNONYM_GROUPS,
    MISSING_VALUES,
    NUMBER_RE,
    TABLE_DELIMITER_RE,
    YEAR_RE,
    detect_years,
    parse_financial_value,
)

logger = logging.getLogger(__name__)

MAX_CHUNK_SIZE = 1800
MAX_TABLE_ROWS = 24
MIN_LABEL_SCORE = 0.5
TEST_WORKSHEET = "Income_Statement"
CALCULATED_METRICS = {
    "gross income",
    "sustainable ebitda",
    "ebitda",
    "ebit",
    "ebt",
    "net income before extraordinaries",
    "net income",
    "dividends and adjustments",
}

NORMALIZED_SYNONYMS = [
    {re.sub(r"[^a-z0-9]+", " ", term.casefold()).strip() for term in group}
    for group in METRIC_SYNONYM_GROUPS
]


def _normalise(value):
    """Normalize text for consistent metric and label comparisons."""
    value = str(value or "").casefold()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value).split())


def _metric_aliases(metric):
    """Return a metric name and its configured synonyms."""
    variable = str(metric.get("variable") or "").strip()
    normalized = _normalise(variable)
    aliases = [variable]

    for group, normalized_group in zip(
        METRIC_SYNONYM_GROUPS, NORMALIZED_SYNONYMS
    ):
        if normalized in normalized_group:
            aliases.extend(group)

    return list(dict.fromkeys(
        alias for alias in aliases if str(alias).strip()
    ))


def _label_score(label, metric):
    """Score a source label against the metric name and synonyms."""
    source = _normalise(label)

    if not source:
        return 0.0

    best_score = 0.0

    for alias in _metric_aliases(metric):
        target = _normalise(alias)

        if not target:
            continue

        if source == target:
            score = 1.0
        else:
            source_terms = set(source.split())
            target_terms = set(target.split())

            overlap = len(source_terms & target_terms)
            score = overlap / len(source_terms | target_terms)

            if source.startswith(target + " "):
                score = max(score, 0.85)

        best_score = max(best_score, score)

    return best_score


def _make_chunk(text, page_number, source, chunk_type):
    """Create a searchable chunk with its source metadata."""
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
    """Split report pages into bounded table and narrative chunks."""
    documents = []
    seen = set()

    def add_chunk(text, page_number, source, chunk_type):
        text = text.strip()
        if not text:
            return

        chunk = _make_chunk(text, page_number, source, chunk_type)
        key = (text.casefold(), chunk["metadata"])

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
        if not isinstance(metadata, dict):
            metadata = {}

        try:
            page_number = int(
                page.get("page_number")
                or page.get("page")
                or metadata.get("page_number")
                or index
            )
        except (TypeError, ValueError):
            page_number = index

        source = str(
            page.get("source")
            or metadata.get("source")
            or "annual_report"
        )

        table_lines = []
        narrative_lines = []

        def flush_table():
            if not table_lines:
                return

            header_end = next(
                (
                    position
                    for position, line in enumerate(table_lines[:3])
                    if YEAR_RE.search(line)
                ),
                None,
            )

            if header_end is None:
                header = []
                data_lines = table_lines
            else:
                header = table_lines[:header_end + 1]
                data_lines = table_lines[header_end + 1:]

            for start in range(0, len(data_lines), MAX_TABLE_ROWS):
                rows = data_lines[start:start + MAX_TABLE_ROWS]
                add_chunk(
                    "\n".join([*header, *rows]),
                    page_number,
                    source,
                    "financial_table",
                )

            table_lines.clear()

        def flush_narrative():
            current = ""

            for line in narrative_lines:
                candidate = f"{current} {line}".strip()

                if current and len(candidate) > MAX_CHUNK_SIZE:
                    add_chunk(
                        current,
                        page_number,
                        source,
                        "narrative",
                    )
                    current = line
                else:
                    current = candidate

            if current:
                add_chunk(
                    current,
                    page_number,
                    source,
                    "narrative",
                )

            narrative_lines.clear()

        for line in text.splitlines():
            line = line.strip()

            if not line:
                flush_table()
                flush_narrative()
                continue

            numeric_count = len(NUMBER_RE.findall(line))
            is_table = bool(TABLE_DELIMITER_RE.search(line)) or (
                numeric_count >= 2 and len(line.split()) >= 3
            )

            if is_table:
                flush_narrative()
                table_lines.append(line)
            else:
                flush_table()
                narrative_lines.append(line)

        flush_table()
        flush_narrative()

    return documents


def _metric_query(metric):
    """Build a focused retrieval query from the metric definition."""
    fields = (
        "variable",
        "description",
        "remarks",
        "worksheet",
    )

    parts = [
        str(metric.get(field) or "").replace("_", " ").strip()
        for field in fields
        if str(metric.get(field) or "").strip()
    ]

    parts.extend(_metric_aliases(metric))

    return " ".join(dict.fromkeys(parts))


def _retrieve_chunks(query, collection_name, settings):
    """Retrieve relevant chunks from the vector store."""
    results = retrieve_from_llama_store(
        {
            "question": query,
            "collection_name": collection_name,
        },
        embedding_model_name=settings.rag_embedding_model,
        similarity_top_k=max(
            int(settings.rag_similarity_top_k or 12), 1
        ),
        hybrid_search_args=None,
    )

    chunks = []

    for result in results or []:
        content = str(
            result.get("text") or result.get("content") or ""
        ).strip()
        if not content:
            continue

        metadata = result.get("metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        if not isinstance(metadata, dict):
            metadata = {}

        try:
            page_number = int(metadata.get("page_number", -1))
        except (TypeError, ValueError):
            page_number = -1

        try:
            similarity = float(result.get("similarity_score") or 0)
        except (TypeError, ValueError):
            similarity = 0.0

        chunks.append({
            "content": content,
            "page_number": page_number,
            "chunk_type": metadata.get("chunk_type", "unknown"),
            "similarity_score": max(0.0, min(1.0, similarity)),
        })

    return chunks


def _split_cells(line):
    """Split a table row into its visible columns."""
    if "|" in line:
        cells = line.split("|")
    elif "\t" in line:
        cells = line.split("\t")
    else:
        cells = re.split(r"\s{2,}", line)

    return [cell.strip() for cell in cells]


def _table_year_columns(lines):
    """Find reporting years in header order."""
    for line in lines[:3]:
        years = []

        for cell in _split_cells(line):
            for match in YEAR_RE.findall(cell):
                year = int(match)

                if 1900 <= year <= 2035 and year not in years:
                    years.append(year)

        if years:
            return years

    return []


def _rule_exclusions(metric):
    """Extract explicit exclusion phrases from additional rules."""
    rules = str(metric.get("additional_rules") or "")
    pattern = (
        r"(?:exclude|excluding|do not include|must not include)"
        r"\s*:?\s*([^.;\n]+)"
    )
    return [
        match.group(1).strip(" :,-")
        for match in re.finditer(pattern, rules, re.IGNORECASE)
        if match.group(1).strip(" :,-")
    ]


def _passes_rules(source_label, metric):
    """Reject source labels covered by explicit exclusion rules."""
    source = _normalise(source_label)
    return not any(
        _normalise(exclusion) in source
        for exclusion in _rule_exclusions(metric)
        if _normalise(exclusion)
    )


def _extract_table_value(lines, metric, year):
    """Extract a metric value from a matching table row."""
    header_years = _table_year_columns(lines)

    if year is not None and year not in header_years:
        return None

    best = None
    best_score = MIN_LABEL_SCORE

    for line in lines:
        cells = _split_cells(line)

        if len(cells) < 2:
            continue

        first_value_index = next(
            (
                index
                for index, cell in enumerate(cells)
                if NUMBER_RE.search(cell)
            ),
            None,
        )

        if first_value_index is None:
            continue

        label = " ".join(
            cell.strip()
            for cell in cells[:first_value_index]
            if cell.strip()
        )

        if not label:
            continue

        score = _label_score(label, metric)

        if score <= best_score or not _passes_rules(label, metric):
            continue

        row_values = []

        for cell in cells[first_value_index:]:
            for raw_value in NUMBER_RE.findall(cell):
                value = parse_financial_value(raw_value)

                if value is not None:
                    row_values.append(value)

        if not row_values:
            continue

        if year is None:
            selected_value = row_values[0]
        else:
            year_index = header_years.index(year)

            if year_index >= len(row_values):
                continue

            selected_value = row_values[year_index]

        best = {
            "answer": selected_value,
            "label_score": score,
            "source_label": label,
            "source_text": line,
        }
        best_score = score

    return best

def _extract_narrative_value(text, metric, year):
    """Extract a metric value from a narrative statement."""
    candidates = []

    for alias in _metric_aliases(metric):
        variable = str(alias).strip()
        if not variable:
            continue

        pattern = (
            rf"(?<!\w){re.escape(variable)}(?!\w)"
            rf"\s*(?:was|were|is|are|of|amounted to|totalled|totaled)?"
            rf"\s*[:\-–]?\s*"
            rf"({NUMBER_RE.pattern})"
        )

        for match in re.finditer(
            pattern,
            text,
            re.IGNORECASE | re.VERBOSE,
        ):
            context = text[
                max(0, match.start() - 120):
                min(len(text), match.end() + 120)
            ]

            if year is not None and str(year) not in YEAR_RE.findall(context):
                continue

            if not _passes_rules(variable, metric):
                continue

            value = parse_financial_value(match.group(1))
            if value is None:
                continue

            candidates.append({
                "answer": value,
                "label_score": _label_score(variable, metric),
                "source_label": variable,
                "source_text": context.strip(),
            })

    return max(
        candidates,
        key=lambda item: item["label_score"],
        default=None,
    )


def _find_candidate(metric, year, chunks):
    """Select the best matching value and its supporting evidence."""
    candidates = []

    for chunk in chunks:
        if chunk["chunk_type"] == "financial_table":
            result = _extract_table_value(
                chunk["content"].splitlines(), metric, year
            )
        else:
            result = _extract_narrative_value(
                chunk["content"], metric, year
            )

        if result is None:
            continue

        candidates.append({
            **result,
            "page_number": chunk["page_number"],
            "similarity_score": chunk["similarity_score"],
            "retrieved_chunks": [{
                "content": chunk["content"],
                "page_number": chunk["page_number"],
                "chunk_type": chunk["chunk_type"],
                "similarity_score": chunk["similarity_score"],
            }],
        })

    return max(
        candidates,
        key=lambda item: (
            item["label_score"],
            item["similarity_score"],
        ),
        default=None,
    )


def _empty_answer(metric):
    """Create an empty result for an unmatched template metric."""
    return {
        "worksheet": metric.get("worksheet"),
        "variable": metric.get("variable"),
        "answer": "N/A",
        "page_number": -1,
        "source_fields": [],
        "formula": metric.get("formula"),
        "source_text": "",
        "source_link": "N/A",
        "retrieved_chunks": [],
    }


def _source_link(settings, filename, page_number):
    """Build a hyperlink to the supporting PDF page."""
    base = str(getattr(settings, "sharepoint_link", "") or "")
    filename = str(filename or "").replace(" ", "%20")

    if not base or not filename or page_number < 0:
        return "N/A"

    url = f"{base}{filename}#page={page_number}"
    return f'=HYPERLINK("{url}", "Page {page_number}")'


def extract_financial_metrics(state: FinancialGraphState) -> dict:
    """Retrieve report evidence for the configured test worksheet."""
    errors = list(state.get("errors") or [])
    worksheet_name = TEST_WORKSHEET.casefold()

    metrics = [
        dict(metric)
        for metric in state.get("excel_data") or []
        if isinstance(metric, dict)
        and str(metric.get("variable") or "").strip()
        and str(metric.get("variable") or "").strip().casefold()
        not in {"table_name", "table_description"}
        and str(metric.get("worksheet") or "").strip().casefold()
        == worksheet_name
    ]

    direct_metrics = [
        metric for metric in metrics
        if _normalise(metric.get("variable")) not in CALCULATED_METRICS
    ]

    calculated_metrics = [
        metric for metric in metrics
        if _normalise(metric.get("variable")) in CALCULATED_METRICS
    ]

    pages = list(state.get("selected_pages") or state.get("pdf_pages") or [])

    if not metrics or not pages:
        reason = (
            "No matching template metrics supplied."
            if not metrics
            else "No selected PDF pages supplied."
        )
        errors.append(f"RAG skipped: {reason}")

        return {
            "answers_by_year": {},
            "years": [],
            "errors": errors,
            "rag_collection_name": None,
        }

    settings = get_settings()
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

        print(f"RAG indexed chunks: {len(documents)}")

    except Exception as exc:
        logger.exception("RAG indexing failed.")
        errors.append(f"RAG indexing failed: {exc}")

        return {
            "answers_by_year": answers_by_year,
            "years": [year for year in years if year is not None],
            "errors": errors,
            "rag_collection_name": None,
        }

    filename = state.get("pdf_file_name", "")

    for metric in direct_metrics:
        query = _metric_query(metric)

        if not query:
            continue

        try:
            chunks = _retrieve_chunks(query, collection_name, settings)

            print(
                f"Metric: {metric['variable']} | "
                f"Retrieved chunks: {len(chunks)}"
            )

            for year in years:
                candidate = _find_candidate(metric, year, chunks)

                if candidate is None:
                    continue

                candidate.update({
                    "worksheet": metric.get("worksheet"),
                    "variable": metric.get("variable"),
                    "source_fields": [candidate["source_label"]],
                    "formula": metric.get("formula"),
                    "source_link": _source_link(
                        settings,
                        filename,
                        candidate["page_number"],
                    ),
                })

                candidate.pop("label_score", None)
                candidate.pop("source_label", None)
                candidate.pop("similarity_score", None)

                for answer in answers_by_year[year]:
                    if (
                        answer["worksheet"] == metric.get("worksheet")
                        and answer["variable"] == metric.get("variable")
                    ):
                        answer.update(candidate)
                        break

                print(
                    f"Extracted: {metric['variable']} | "
                    f"Year: {year} | "
                    f"Value: {candidate['answer']} | "
                    f"Page: {candidate['page_number']}"
                )

        except Exception as exc:
            logger.exception(
                "Extraction failed for %s.%s",
                metric.get("worksheet"),
                metric.get("variable"),
            )
            errors.append(
                f"RAG extraction failed for {metric.get('worksheet')}."
                f"{metric.get('variable')}: {exc}"
            )

    for metric in calculated_metrics:
        logger.info(
            "Calculation pending verified component mapping: %s",
            metric.get("variable"),
        )

    return {
        "answers_by_year": answers_by_year,
        "years": [year for year in years if year is not None],
        "errors": errors,
        "rag_collection_name": collection_name,
    }