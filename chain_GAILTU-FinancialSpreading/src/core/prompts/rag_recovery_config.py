"""Static configuration used by the RAG recovery node.

Keep retrieval patterns, worksheet mappings, search expansions, and metric
classification collections in this module. Runtime extraction logic belongs
in ``nodes/rag_recovery.py``.
"""

import re


# Set to "Income_Statement" for worksheet testing; use None in production
# when the node should process every worksheet.
TEST_WORKSHEET = "Income_Statement"

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

NUMBER_RE = re.compile(
    r"(?<![\w])"
    r"(?:\(|)?"
    r"\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?"
    r"(?:\)|)?"
)

TABLE_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"consolidated\s+(?:statement|balance\s+sheet|income|profit|cash\s*flow)|"
    r"statement\s+of\s+financial\s+position|"
    r"notes?\s+to\s+the\s+(?:consolidated\s+)?financial\s+statements|"
    r"(?:as\s+at|year\s+ended)\s+\d{1,2}"
    r")",
    re.IGNORECASE,
)

UNIT_RE = re.compile(
    r"\b(?:EUR|USD|GBP|CHF|in\s+thousands?|in\s+millions?|€\s*['']?000|\$\s*['']?000)\b",
    re.IGNORECASE,
)

COMPANY_STATEMENT_RE = re.compile(
    r"\bcompany\s+statement\s+of\b|"
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bnotes\s+to\s+the\s+company\s+financial\b|"
    r"\bparent\s+company\s+(?:balance\s+sheet|income\s+statement)\b",
    re.IGNORECASE,
)

COMPANY_SECTION_START_RE = re.compile(
    r"\bcompany\s+financial\s+statements?\b|"
    r"\bcompany\s+statement\s+of\s+(?:financial\s+position|comprehensive\s+income|income)\b|"
    r"\bparent\s+company\s+financial\s+statements?\b",
    re.IGNORECASE,
)

CONSOLIDATED_HINT_RE = re.compile(
    r"\bconsolidated\s+(?:statement|balance\s+sheet|income|financial\s+statements?)\b",
    re.IGNORECASE,
)

WORKSHEET_PRIMARY_TYPES = {
    "Income_Statement": ("income", "profit", "comprehensive income"),
    "Fixed_and_NonCurrent_Assets": ("financial position", "balance sheet"),
    "Current_Assets": ("financial position", "balance sheet"),
    "Net_Worth": ("financial position", "balance sheet", "changes in equity"),
    "Other_Risk_Bearing_Capital": ("financial position", "balance sheet"),
    "Provisions": ("financial position", "balance sheet"),
    "Long_Term_Liabilities": ("financial position", "balance sheet"),
    "Current_Liabilities": ("financial position", "balance sheet"),
    "Off_Balance_Sheet_Liabilities": (),
    "report_metadata": (),
}

QUERY_EXPANSIONS = {
    "3rd party svc's (sub-contr work)": (
        "Contractor costs subcontracted third-party other operating expenses"
    ),
    "pension costs & empl benefit - cash": (
        "Pension costs defined contribution plans employee benefits"
    ),
    "other labour costs": (
        "Social security costs cash-settled share-based compensation employee benefits"
    ),
    "general costs": (
        "Total other operating expenses contractor costs housing IT marketing"
    ),
    "income from other finan assets - cash": (
        "Finance income finance expense central banks"
    ),
    "income from other finan assets- non-cash": (
        "Other financial results fair value re-measurement FVPL"
    ),
    "income tax - cash": "Current income tax expense income taxes breakdown",
    "income tax - non-cash": "Deferred income tax expense income taxes breakdown",
    "forex losses": "Other financial results net foreign exchange gains losses",
    "forex gains": "Other financial results net foreign exchange gains losses",
    "extraordinary losses - cash": (
        "Other financial results fair value re-measurement derivative liability"
    ),
    "number of employees": (
        "Total number of employees in headcount workforce metrics"
    ),
}

DOMAIN_TERMS = {
    "goodwill", "inventory", "inventories", "receivable", "receivables",
    "payable", "payables", "depreciation", "amortisation", "amortization",
    "impairment", "revenue", "turnover", "equity", "cash", "lease",
    "provision", "provisions", "deferred", "subsidiary", "subsidiaries",
    "intangible", "tangible", "liability", "liabilities", "dividend",
    "interest", "salaries", "wages", "pension", "defined", "contribution",
    "share-based", "non-interest", "social", "security", "securities",
    "right-of-use", "headcount", "employees", "contractor", "contractors",
    "subcontracted", "third-party", "bank", "central", "subordinated",
    "guarantee", "guarantees", "commitment", "commitments", "contingency",
    "contingencies", "borrowing", "borrowings", "currency", "auditor",
    "ifrs", "gaap", "exchange", "derivative", "fvpl", "re-measurement",
    "finance", "operating", "expenses", "current", "tax", "taxes",
}

INCOME_STATEMENT_EXPENSE_VARS = {
    "cost of goods sold 1",
    "cost of goods sold 2",
    "cost of goods sold 3",
    "3rd party svc's (sub-contr work)",
    "salaries",
    "pension costs & empl benefit - cash",
    "pension costs & empl benefit - non-cash",
    "share options & assoc costs - non-cash",
    "other labour costs",
    "operating lease payments",
    "operational provisions - cash",
    "operational provisions - non-cash",
    "general costs",
    "non-recurring operational exp - cash",
    "non-recurring operational exp - non-cash",
    "book losses on disposal",
    "depreciation",
    "impairment charges on intangibles",
    "impairment charges on tang fixed assets",
    "impairment charges on financial assets",
    "amortization",
    "amortisation",
    "interest paid - cash",
    "interest paid - non-cash",
    "income tax - cash",
    "income tax - non-cash",
    "other taxes",
    "extraordinary losses - cash",
    "extraordinary losses - non-cash",
    "forex losses",
}

