"""Pydantic response models for financial extraction."""

from typing import List, Optional
from pydantic import BaseModel, Field

class ExtractedAnswer(BaseModel):
    """Represents an extracted financial metric."""

    worksheet: str = Field(
        description="Worksheet containing the financial metric."
    )
    variable: str = Field(
        description="Name of the financial metric."
    )
    year: Optional[int] = Field(
        default=None,
        description="Financial year to which the answer applies."
    )
    answer: str = Field(
        description="Extracted value, or 'N/A' if not found."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0."
    )
    page_number: int = Field(
        description="Source PDF page number, or -1 if not found."
    )
    source_fields: List[str] = Field(
        default_factory=list,
        description="Source fields used to obtain the answer."
    )
    formula: Optional[str] = Field(
        default=None,
        description="Calculation formula, if applicable."
    )
    source_link: str = Field(
        default="N/A",
        description="Hyperlink to the source PDF page."
    )
    source_heading: Optional[str] = Field(
        default=None,
        description="Source section, table, or paragraph heading."
    )
    source_text: Optional[str] = Field(
        default=None,
        description="Relevant source text or table for verification."
    )


class ExtractionResponse(BaseModel):
    """Response containing extracted financial metrics."""

    year: Optional[int] = Field(
        default=None,
        description="Financial year of the extracted metrics."
    )
    currency: Optional[str] = Field(
        default=None,
        description="Currency used in the source document."
    )
    scale: Optional[str] = Field(
        default=None,
        description="Scale of reported values, such as thousands or millions."
    )
    answers: List[ExtractedAnswer] = Field(
        default_factory=list,
        description="Extracted financial metric answers."
    )
    errors: List[str] = Field(
        default_factory=list,
        description="Extraction errors, if any."
    )


class MultiYearExtractionResponse(BaseModel):
    """Response containing financial metric answers across multiple years."""

    years: List[int] = Field(
        default_factory=list,
        description="Financial years identified in the source document."
    )
    answers: List[ExtractedAnswer] = Field(
        default_factory=list,
        description="Extracted answers across all identified years."
    )
    errors: List[str] = Field(
        default_factory=list,
        description="Extraction errors, if any."
    )
