from __future__ import annotations
import pymupdf


def render_page_png(path: str, page: int, dpi: int = 150) -> bytes:
    with pymupdf.open(path) as doc:
        return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png")


def extract_native(path: str, page: int) -> str:
    with pymupdf.open(path) as doc:
        return doc[page - 1].get_text("text", sort=True)