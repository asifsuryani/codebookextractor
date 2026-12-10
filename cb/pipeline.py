from __future__ import annotations
import hashlib
import os
import time
from collections import Counter

import pymupdf

from . import engines
from .check import RouterConfig, diagnose_page
from .extraction import extract_native, render_page_png
from .models import DocumentProfile, ExtractionResult, Quality, Route
from .pre_test import assess, detect_language


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Pipeline:
    def __init__(self, cfg: RouterConfig | None = None):
        self.ocr = engines.make_ocr("glm")
        self.vision = engines.OllamaVision()
        self.ocr_langs: list[str] | None = None
        self.cfg = cfg or RouterConfig()

    def analyze(self, path: str) -> DocumentProfile:
        pages, langs = [], Counter()
        with pymupdf.open(path) as doc:
            meta = {"pdf": {k: v for k, v in (doc.metadata or {}).items() if v}}
            for i, page in enumerate(doc, start=1):
                d = diagnose_page(i, page, self.cfg)
                if d.language:
                    langs[d.language] += 1
                pages.append(d)
        ocr_langs = [engines.LANG_MAP[l] for l, _ in langs.most_common(2) if l in engines.LANG_MAP]
        if "eng" not in ocr_langs:
            ocr_langs.append("eng")
        return DocumentProfile(path=path, sha256=_sha256(path), n_pages=len(pages),
                               file_metadata=meta, languages=dict(langs),
                               ocr_langs=ocr_langs, pages=pages)

    def run_tika(self, profile: DocumentProfile) -> DocumentProfile:
        profile.tika_status = "running"
        try:
            res = engines.tika_parse(profile.path)
        except Exception as exc:
            res = {"error": str(exc)}
        if res.get("error"):
            profile.tika_status, profile.tika_error = "error", res["error"]
            return profile
        counts = res.get("page_chars", [])
        if not counts:
            profile.tika_status = "error"
            profile.tika_error = "Tika returned no page structure for this file."
            return profile
        profile.file_metadata["tika"] = res.get("metadata", {})
        for p in profile.pages:
            if p.page <= len(counts):
                p.tika_chars = counts[p.page - 1]
        profile.tika_status, profile.tika_error = "ok", ""
        return profile

    def extract_page(self, profile: DocumentProfile, page: int, route: Route) -> ExtractionResult:
        t0 = time.perf_counter()
        try:
            if route == "native":
                text = extract_native(profile.path, page)
            elif route == "ocr":
                dpi = int(os.environ.get("CBI_OCR_DPI", "200"))
                langs = self.ocr_langs or profile.ocr_langs
                text = self.ocr.ocr(render_page_png(profile.path, page, dpi), langs)
            else:
                dpi = int(os.environ.get("CBI_VISION_DPI", "110"))
                text = self.vision.extract(render_page_png(profile.path, page, dpi))
            quality = assess(text, set(profile.languages))
            lang = detect_language(text)
            pg = profile.pages[page - 1]
            if lang and not pg.language:
                pg.language = lang
                profile.languages = dict(Counter(p.language for p in profile.pages if p.language))
        except Exception as exc:
            text = ""
            quality = Quality(passed=False, score=0.0, issues=[f"{route} engine error: {exc}"])
        return ExtractionResult(page=page, route=route, text=text, quality=quality,
                                seconds=round(time.perf_counter() - t0, 2))