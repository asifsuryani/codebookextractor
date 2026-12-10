from __future__ import annotations
from dataclasses import dataclass
import pymupdf
from .models import PageDiagnostics
from .pre_test import text_stats, detect_language


@dataclass
class RouterConfig:
    min_chars: int = 80
    scan_image_cov: float = 0.5
    hidden_layer_img_cov: float = 0.8
    min_printable: float = 0.92
    max_replacement: float = 0.02


def image_coverage(page: pymupdf.Page) -> float:
    pr = page.rect
    page_area = max(pr.width * pr.height, 1.0)
    covered = 0.0
    try:
        infos = page.get_image_info()
    except Exception:
        return 0.0
    for info in infos:
        x0, y0, x1, y1 = info["bbox"]
        ix0, iy0 = max(x0, pr.x0), max(y0, pr.y0)
        ix1, iy1 = min(x1, pr.x1), min(y1, pr.y1)
        if ix1 > ix0 and iy1 > iy0:
            covered += (ix1 - ix0) * (iy1 - iy0)
    return min(covered / page_area, 1.0)


def route_page(chars, printable, repl, img, cfg: RouterConfig):
    if repl > cfg.max_replacement or (chars > 0 and printable < cfg.min_printable):
        return "ocr", 0.85, ["Text layer looks corrupted (encoding or garbage text)"]
    if chars < cfg.min_chars:
        if img >= cfg.scan_image_cov:
            return "ocr", 0.90, [f"Only {chars} characters and {round(img*100)}% image coverage: scanned page"]
        return "native", 0.70, ["Very short page without images (cover or divider)"]
    if img >= cfg.hidden_layer_img_cov:
        return "native", 0.60, ["Full-page image with a text layer: possible hidden OCR layer, please verify"]
    return "native", 0.95, ["Reliable native text layer"]


def diagnose_page(page_no: int, page: pymupdf.Page, cfg: RouterConfig) -> PageDiagnostics:
    text = page.get_text("text")
    chars, printable, repl = text_stats(text)
    img = image_coverage(page)
    route, conf, reasons = route_page(chars, printable, repl, img, cfg)
    return PageDiagnostics(
        page=page_no, chars=chars, chars_nospace=len("".join(text.split())),
        printable_ratio=round(printable, 3), replacement_ratio=round(repl, 4),
        image_coverage=round(img, 3), language=detect_language(text),
        route=route, confidence=conf, reasons=reasons,
    )