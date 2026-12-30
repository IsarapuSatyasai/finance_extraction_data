
"""Shared helpers for financial report extraction."""

import re
from collections import Counter


YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?%?\)?")
TABLE_DELIMITER_RE = re.compile(r"\t|\|| {2,}")
MISSING_VALUES = {"", "N/A", "NA", "NONE", "NULL"}
CATEGORIES = [
    "company_metadata",
    "auditor_report",
    "income_statement",
    "balance_sheet",
    "cash_flow",
    "changes_in_equity",
    "notes_income_statement",
    "notes_balance_sheet",
    "notes_cash_flow",
    "accounting_policies",
    "financial_summary",
    "other_financial_notes",
    "financial_continuation",
]
METRIC_SYNONYM_GROUPS = [
    ("revenue", "turnover", "sales"),
    ("total revenue", "total sales", "total turnover"),
    ("net revenue", "net sales"),
    ("cost of sales", "cost of goods sold", "cogs"),
    ("gross profit", "gross income"),
    (
        "operating profit",
        "operating income",
        "profit from operations",
    ),
    (
        "profit before tax",
        "income before tax",
        "earnings before tax",
        "pbt",
    ),
    (
        "profit after tax",
        "net profit after tax",
        "pat",
    ),
    (
        "profit for the year",
        "profit for the period",
        "net income",
    ),
    (
        "cash and cash equivalents",
        "cash equivalents",
    ),
    (
        "trade receivables",
        "accounts receivable",
        "trade debtors",
    ),
    (
        "trade payables",
        "accounts payable",
        "trade creditors",
    ),
    (
        "property plant and equipment",
        "property and equipment",
        "tangible fixed assets",
        "ppe",
    ),
    ("current assets", "short term assets"),
    (
        "non current assets",
        "noncurrent assets",
        "long term assets",
    ),
    ("current liabilities", "short term liabilities"),
    (
        "non current liabilities",
        "noncurrent liabilities",
        "long term liabilities",
    ),
    ("borrowings", "financial borrowings", "loans payable"),
    ("lease liabilities", "lease obligations"),
    (
        "shareholders equity",
        "stockholders equity",
        "shareholders funds",
        "total equity",
    ),
    ("retained earnings", "accumulated profits"),
    (
        "depreciation and amortisation",
        "depreciation and amortization",
    ),
    ("finance costs", "financial costs", "interest expense"),
    (
        "income tax expense",
        "tax expense",
        "taxation expense",
    ),
    (
        "earnings per share",
        "eps",
    ),
    (
        "capital expenditure",
        "capex",
    ),
    (
        "salaries",
        "other labour costs",
        "total labour costs",
        "staff costs",
        "employee benefits",
    ),
    (
        "general costs",
        "other expenses",
        "other operating expenses",
        "administrative expenses",
    ),
    (
        "interest received",
        "interest income",
        "finance income",
    ),
    (
        "income from other finan assets",
        "income from other financial assets",
        "other financial income",
    ),
]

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
