from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field

Route = Literal["native", "ocr", "vision"]


class PageDiagnostics(BaseModel):
    page: int
    chars: int
    chars_nospace: int = 0
    tika_chars: Optional[int] = None
    printable_ratio: float
    replacement_ratio: float
    image_coverage: float
    language: Optional[str] = None
    route: Route
    confidence: float
    reasons: list[str] = Field(default_factory=list)
    manual_override: bool = False


class DocumentProfile(BaseModel):
    path: str
    sha256: str
    n_pages: int
    file_metadata: dict = Field(default_factory=dict)
    languages: dict[str, int] = Field(default_factory=dict)
    ocr_langs: list[str] = Field(default_factory=list)
    tika_status: str = "not run"      # not run | running | ok | error
    tika_error: str = ""
    pages: list[PageDiagnostics]


class Quality(BaseModel):
    passed: bool
    score: float
    issues: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    page: int
    route: Route
    text: str
    quality: Quality
    seconds: float