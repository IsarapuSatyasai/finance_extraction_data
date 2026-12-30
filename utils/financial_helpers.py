
"""Shared helpers for financial report extraction."""

import re
from collections import Counter


YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?%?\)?")
TABLE_DELIMITER_RE = re.compile(r"\t|\|| {2,}")
MISSING_VALUES = {"", "N/A", "NA", "NONE", "NULL"}


def normalize_answer_sign(value):
    """Normalize dash-only and negative financial values."""
    if not isinstance(value, str):
        return value

    text = value.strip()

    if re.fullmatch(r"[\-\u2010-\u2015\u2212]+", text):
        return "0"

    match = re.fullmatch(
        r"[\-\u2010-\u2015\u2212]\s*(\d[\d,.]*(?:\.\d+)?)",
        text,
    )

    if match:
        return f"({match.group(1)})"

    return text


def detect_years(pages):
    """Detect financial reporting years from annual report pages."""
    candidates = Counter()

    year_patterns = [
        (
            r"(?:december|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
            r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
            r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?)\s+"
            r"\d{1,2},?\s*(20[1-3]\d)"
        ),
        r"(?:years?|period)\s+ended\s+(20[1-3]\d)",
        r"(?:as\s+(?:at|of))\s+(20[1-3]\d)",
        r"\b(20[1-3]\d)\b",
    ]

    financial_context = (
        "balance sheet",
        "income statement",
        "cash flow",
        "statement of",
        "financial",
        "assets",
        "liabilities",
        "revenue",
        "net income",
        "total assets",
        "summary",
        "statement date",
    )

    ignore_context = (
        "prepared:",
        "prepared ",
        "printed:",
        "print date",
        "generated:",
        "generated ",
        "exported:",
        "exported ",
    )

    for page in pages:
        if isinstance(page, dict):
            page_text = str(
                page.get("text")
                or page.get("content")
                or page.get("page_content")
                or ""
            )
        else:
            page_text = str(
                getattr(page, "page_content", "") or ""
            )

        lower = page_text.lower()

        if not any(term in lower for term in financial_context):
            continue

        for pattern in year_patterns:
            for match in re.finditer(
                pattern,
                page_text,
                re.IGNORECASE,
            ):
                year = int(match.group(1))

                if not 2010 <= year <= 2035:
                    continue

                nearby = lower[
                    max(0, match.start() - 40):
                    min(len(lower), match.end() + 10)
                ]

                if any(term in nearby for term in ignore_context):
                    continue

                candidates[year] += 1

    return sorted(
        [year for year, _ in candidates.most_common(2)],
        reverse=True,
    )
