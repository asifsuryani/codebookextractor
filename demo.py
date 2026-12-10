#demo.py
from __future__ import annotations
import asyncio
import base64
import json
import os
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from nicegui import background_tasks, run, ui

from cb import engines, pre_test
from cb.extraction import render_page_png
from cb.models import DocumentProfile
from cb.pipeline import Pipeline
import meta_ui

import sys

if sys.platform.startswith("win"):
    try:   # removes the harmless WinError 10054 noise on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass



UPLOADS = Path(tempfile.gettempdir()) / "cb_uploads"
UPLOADS.mkdir(exist_ok=True)

COLOR = {"native": "#2e9e6b", "ocr": "#e0a62b", "vision": "#3b82c4"}
LABEL = {"native": "Native text", "ocr": "OCR", "vision": "Vision"}
HINT = {"ocr": "OCR models need a few seconds to a minute per page, depending on your hardware.",
        "vision": "Vision runs are slow without a GPU, often a minute or more per page."}
CONF_HELP = ("Fixed score of the routing rule that fired: 95% clean text layer, 90% scanned page, "
             "85% corrupted text layer, 70% very short page, 60% suspected hidden OCR layer.")
LOW_CONF = 0.7

pipe = Pipeline()


@dataclass
class Doc:
    name: str
    profile: DocumentProfile
    results: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)
    reviewed: set = field(default_factory=set)
    selected: int = 1


class AppState:
    def __init__(self):
        self.docs: dict[str, Doc] = {}
        self.current: Optional[str] = None
        self.view = "library"
        self.client = None
        self.checked = False
        self.job: Optional[dict] = None
        self.running: set = set()
        env_engine = os.environ.get("CB_OCR_ENGINE", "glm")
        self.ocr_engine = env_engine if env_engine in engines.OCR_ENGINES else "glm"
        vis = engines.ollama_status().get("vision_models", [])
        general = [m for m in vis if "ocr" not in m.lower()]
        instruct = [m for m in general if "instruct" in m.lower()]
        vl = [m for m in general if "vl" in m.lower()]
        self.vision_model = pipe.vision.model or (instruct[0] if instruct else
                                                  (vl[0] if vl else (general[0] if general else None)))


S = AppState()
pipe.vision.model = S.vision_model
try:
    pipe.ocr = engines.make_ocr(S.ocr_engine)
except Exception:
    S.ocr_engine = "glm"
    pipe.ocr = engines.make_ocr("glm")

_tika_lock: Optional[asyncio.Lock] = None
containers: dict = {}


# ------------------------------------------------------------------ helpers
def notify(message: str, **kwargs):
    """Safe notification: always uses the page, never a (possibly deleted) element."""
    try:
        if S.client is not None:
            with S.client:
                ui.notify(message, **kwargs)
        else:
            ui.notify(message, **kwargs)
    except Exception:
        pass


def job_start(label: str, total: Optional[int] = None, hint: str = "") -> Optional[dict]:
    if S.job is not None:
        return None
    engines.PROGRESS.update(chars=0, think_chars=0, cancel=False, notes=[])
    S.job = {"label": label, "t0": time.time(), "done": 0, "total": total, "hint": hint}
    status_bar.refresh()
    return S.job


def job_end(tok: Optional[dict]):
    if tok is not None and S.job is tok:
        S.job = None
        status_bar.refresh()


def cur() -> Optional[Doc]:
    return S.docs.get(S.current) if S.current else None


def needs_review(d: Doc, p) -> bool:
    if p.page in d.reviewed:
        return False
    res = d.results.get((p.page, p.route))
    return p.confidence < LOW_CONF or (res is not None and not res.quality.passed)


def download_bytes(data: bytes, filename: str):
    try:
        ui.download.content(data, filename)       # NiceGUI 3.x
    except AttributeError:
        ui.download(data, filename)               # NiceGUI 2.x


def kv(label, value):
    with ui.row().classes("w-full justify-between text-sm"):
        ui.label(label).classes("text-gray-500")
        ui.label(str(value))


def swatch(color: str, text: str):
    with ui.row().classes("items-center gap-1 no-wrap"):
        ui.element("div").style(f"width:10px;height:10px;border-radius:2px;background:{color}")
        ui.label(text).classes("text-xs text-gray-600")


def status_row(ok: bool, title: str, detail: str):
    with ui.row().classes("items-start no-wrap gap-2"):
        ui.icon("check_circle" if ok else "error").classes("text-green-700" if ok else "text-red-700")
        with ui.column().classes("gap-0"):
            ui.label(title).classes("font-medium")
            ui.label(detail).classes("text-xs text-gray-600")


def refresh_all():
    for fn in (library_list, metrics, strip, detail, gate, analysis_view, validation_view, export_view,
               meta_ui.controls, meta_ui.io, meta_ui.parsed):
        fn.refresh()


def invalidate_engine_results(route: str):
    for d in S.docs.values():
        d.results = {k: v for k, v in d.results.items() if k[1] != route}
    refresh_all()


def ocr_model_label() -> str:
    k = S.ocr_engine
    if k in engines.OLLAMA_OCR_ENGINES:
        model = engines.find_ollama_model(engines.OLLAMA_OCR_ENGINES[k]["match"])
        return f"{engines.OCR_ENGINES[k]} · {model or 'not installed'}"
    if k == "easyocr":
        return "EasyOCR · " + ", ".join(engines.EASYOCR["langs"])
    return engines.OCR_ENGINES.get(k, k)


# ------------------------------------------------------------------ actions
async def read_upload(e):
    if hasattr(e, "file"):                       # NiceGUI 3.x
        return e.file.name, await e.file.read()
    return e.name, e.content.read()              # NiceGUI 2.x


async def handle_upload(e):
    name, data = await read_upload(e)
    try:
        e.sender.reset()
    except Exception:
        pass
    if not name.lower().endswith(".pdf"):
        notify("PDF only for now (DOCX and TXT come next)", type="warning")
        return
    dest = UPLOADS / Path(name).name
    dest.write_bytes(data)
    notify(f"Analyzing {name}…")
    try:
        profile = await run.io_bound(pipe.analyze, str(dest))
    except Exception as exc:
        notify(f"Could not read {name}: {exc}", type="negative")
        return
    doc = Doc(name=name, profile=profile)
    S.docs[name] = doc
    S.current = name
    background_tasks.create(run_tika(doc))
    await select_page(doc, 1)
    if len(S.docs) == 1:
        show("extraction")
    else:
        notify(f"{name} added. Click its row in the library to open it.", type="positive")


async def run_tika(doc: Doc):
    global _tika_lock
    if doc.profile.tika_status == "running":
        return
    if _tika_lock is None:
        _tika_lock = asyncio.Lock()
    doc.profile.tika_status = "running"
    analysis_view.refresh()
    try:
        async with _tika_lock:
            await run.io_bound(pipe.run_tika, doc.profile)
    except Exception as exc:
        doc.profile.tika_status, doc.profile.tika_error = "error", str(exc)
    analysis_view.refresh()
    library_list.refresh()
    detail.refresh()


async def select_page(doc: Doc, n: int):
    doc.selected = n
    strip.refresh()
    p = doc.profile.pages[n - 1]
    key = (n, p.route)
    rkey = (doc.name, n, p.route)
    tok = None
    try:
        if n not in doc.images:
            png = await run.io_bound(render_page_png, doc.profile.path, n, 110)
            doc.images[n] = "data:image/png;base64," + base64.b64encode(png).decode()
        if key not in doc.results and rkey not in S.running:
            if p.route != "native":
                S.running.add(rkey)
                tok = job_start(f"{LABEL[p.route]} on page {n}", hint=HINT.get(p.route, ""))
                detail.refresh()
            doc.results[key] = await run.io_bound(pipe.extract_page, doc.profile, n, p.route)
    except Exception as exc:
        notify(f"Page {n}: {exc}", type="negative")
    finally:
        S.running.discard(rkey)
        job_end(tok)
    refresh_all()


async def override_route(doc: Doc, n: int, route: str):
    p = doc.profile.pages[n - 1]
    if route == p.route:
        return
    p.route, p.manual_override = route, True
    doc.reviewed.add(n)
    await select_page(doc, n)


async def rerun(doc: Doc, n: int):
    p = doc.profile.pages[n - 1]
    doc.results.pop((n, p.route), None)
    await select_page(doc, n)


async def step_page(doc: Doc, delta: int):
    await select_page(doc, max(1, min(doc.profile.n_pages, doc.selected + delta)))


def toggle_reviewed(doc: Doc, n: int):
    if n in doc.reviewed:
        doc.reviewed.discard(n)
        notify(f"Page {n} unmarked")
    else:
        doc.reviewed.add(n)
        notify(f"Page {n} marked as reviewed", type="positive")
    refresh_all()


async def extract_all():
    d = cur()
    if not d:
        return
    todo = [p for p in d.profile.pages if (p.page, p.route) not in d.results]
    if not todo:
        notify("All pages are already extracted", type="positive")
        return
    tok = job_start("Extracting all pages", total=len(todo),
                    hint="OCR and vision pages take longer than native pages.")
    if tok is None:
        notify("Another job is running. Please wait for it to finish.", type="warning")
        return
    try:
        for i, p in enumerate(todo, start=1):
            if engines.PROGRESS.get("cancel"):
                break
            rkey = (d.name, p.page, p.route)
            tok["label"] = f"Page {p.page} · {LABEL[p.route]}"
            S.running.add(rkey)
            try:
                d.results[(p.page, p.route)] = await run.io_bound(pipe.extract_page, d.profile, p.page, p.route)
            finally:
                S.running.discard(rkey)
            tok["done"] = i
            strip.refresh()
            gate.refresh()
    finally:
        job_end(tok)
    refresh_all()
    notify("All pages extracted and checked", type="positive")


def click_page(doc: Doc, n: int):
    async def handler():
        await select_page(doc, n)
    return handler


async def open_page_row(e):
    d = cur()
    if d:
        await select_page(d, int(e.args[1]["page"]))
        show("extraction")


async def open_doc_row(e):
    name = e.args[1]["name"]
    if name in S.docs:
        S.current = name
        await select_page(S.docs[name], S.docs[name].selected)
        show("extraction")


# ------------------------------------------------------------------------------ settings
async def set_ocr_engine(name: str):
    if name == S.ocr_engine:
        return
    st = await run.io_bound(engines.ocr_engine_status, name)
    if not st["ok"]:
        notify(f"{engines.OCR_ENGINES[name]}: {st['error']}", type="warning", multi_line=True,
               timeout=0, close_button=True)
    try:
        pipe.ocr = engines.make_ocr(name)
    except Exception as exc:
        notify(str(exc), type="negative", multi_line=True)
        settings_view.refresh()
        return
    S.ocr_engine = name
    invalidate_engine_results("ocr")
    settings_view.refresh()


def set_easyocr_langs(values):
    engines.EASYOCR["langs"] = list(values) or ["en"]
    invalidate_engine_results("ocr")


def set_vision_model(name):
    S.vision_model = name
    pipe.vision.model = name
    invalidate_engine_results("vision")
    settings_view.refresh()


async def connect_uocr(url: str):
    engines.set_uocr_url(url)
    st = await run.io_bound(engines.uocr_status)
    if st["ok"]:
        notify("Unlimited-OCR 2 connected: " + st["detail"], type="positive")
    else:
        notify(st["error"], type="warning", multi_line=True, timeout=0, close_button=True)
    settings_view.refresh()


def check_all_engines():
    engines.ollama_status()
    engines.uocr_status()


async def recheck():
    engines.clear_caches()
    notify("Checking engines…")
    await run.io_bound(check_all_engines)
    S.checked = True
    settings_view.refresh()


async def test_engine(route: str):
    d = cur()
    if not d:
        notify("Upload and open a document first", type="warning")
        return
    n = d.selected
    tok = job_start(f"Testing {route} on page {n}", hint=HINT.get(route, ""))
    try:
        res = await run.io_bound(pipe.extract_page, d.profile, n, route)
    finally:
        job_end(tok)
    if res.quality.issues and not res.text:
        notify("; ".join(res.quality.issues), type="negative", multi_line=True,
               timeout=0, close_button=True)
    else:
        extra = f" · {'; '.join(res.quality.issues)}" if res.quality.issues else ""
        notify(f"{route}: {len(res.text)} characters in {res.seconds}s{extra}",
               type="warning" if res.quality.issues else "positive")


# -------------- views
@ui.refreshable
def status_bar():
    j = S.job
    if not j:
        return
    elapsed = int(time.time() - j["t0"])
    with ui.card().classes("w-full shadow-none border").style("border-color:#e0a62b"):
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.spinner(size="sm")
            ui.label(j["label"]).classes("font-medium")
            ui.label(f"{elapsed // 60}:{elapsed % 60:02d} elapsed").classes("text-xs text-gray-600")
            ui.button("Stop", on_click=lambda: engines.PROGRESS.update(cancel=True)).props("outline dense")
        if j["total"]:
            ui.linear_progress(value=j["done"] / j["total"], show_value=False)
            text = f"{j['done']} of {j['total']} pages done"
            if 0 < j["done"] < j["total"]:
                left = int(elapsed / j["done"] * (j["total"] - j["done"]))
                text += f" · about {left // 60}:{left % 60:02d} left"
            ui.label(text).classes("text-xs text-gray-600")
        else:
            ui.linear_progress(show_value=False).props("indeterminate")
        if engines.PROGRESS["chars"]:
            ui.label(f"Model output so far: {engines.PROGRESS['chars']} characters").classes("text-xs text-gray-600")
        elif engines.PROGRESS["think_chars"]:
            ui.label(f"The model is reasoning before it answers ({engines.PROGRESS['think_chars']} characters of "
                     "thinking so far). An instruct model avoids this.").classes("text-xs text-gray-600")
        elif elapsed > 15 and ("ision" in j["label"] or "OCR" in j["label"]):
            ui.label("Waiting for the model's first output. On a CPU the image is processed first, which can "
                     "take minutes. Run 'ollama ps' to see whether the GPU is used.").classes("text-xs text-gray-600")
        if j.get("hint"):
            ui.label(j["hint"]).classes("text-xs text-gray-500")


@ui.refreshable
def library_list():
    if not S.docs:
        ui.label("No documents yet. Upload a codebook PDF above.").classes("text-gray-500")
        return
    rows = []
    for name, d in S.docs.items():
        c = Counter(p.route for p in d.profile.pages)
        rows.append({"name": name, "pages": d.profile.n_pages, "native": c["native"],
                     "ocr": c["ocr"], "vision": c["vision"], "tika": d.profile.tika_status})
    cols = [{"name": k, "label": l, "field": k, "align": "left"} for k, l in
            [("name", "Document"), ("pages", "Pages"), ("native", "Native"), ("ocr", "OCR"),
             ("vision", "Vision"), ("tika", "Tika")]]
    ui.table(columns=cols, rows=rows, row_key="name").classes("w-full").on("row-click", open_doc_row)
    ui.label("Click a row to open the document.").classes("text-xs text-gray-500")


@ui.refreshable
def metrics():
    d = cur()
    prof = d.profile if d else None
    c = Counter(p.route for p in prof.pages) if prof else Counter()
    lang = "–"
    if prof and prof.languages:
        lang = " · ".join(f"{k.upper()} {round(v / prof.n_pages * 100)}%"
                          for k, v in sorted(prof.languages.items(), key=lambda x: -x[1])[:2])
        und = prof.n_pages - sum(prof.languages.values())
        if und > 0:
            lang += f" · n/a {round(und / prof.n_pages * 100)}%"
    items = [("Pages", prof.n_pages if prof else "–"), ("Native text", c["native"] if prof else "–"),
             ("OCR required", c["ocr"] if prof else "–"), ("Vision", c["vision"] if prof else "–"),
             ("Languages", lang)]
    with ui.row().classes("w-full no-wrap gap-3"):
        for label, value in items:
            with ui.card().classes("flex-1 p-3 shadow-none border"):
                ui.label(label).classes("text-xs text-gray-500")
                ui.label(str(value)).classes("text-xl font-medium")


@ui.refreshable
def strip():
    d = cur()
    with ui.card().classes("w-full shadow-none border"):
        ui.label("Page-level routing · click a page to inspect").classes("font-semibold")
        if not d:
            ui.label("Open a document from the library.").classes("text-gray-500")
            return
        with ui.row().classes("w-full no-wrap").style("gap:2px"):
            for p in d.profile.pages:
                outline = "outline:2px solid #111;outline-offset:1px;" if p.page == d.selected else ""
                shadow = ""
                if needs_review(d, p):
                    shadow = "box-shadow:inset 0 -5px 0 #d64545;"
                elif p.page in d.reviewed:
                    shadow = "box-shadow:inset 0 5px 0 #1e293b;"
                seg = ui.element("div").classes("cursor-pointer").style(
                    f"flex:1;min-width:3px;height:22px;border-radius:2px;background:{COLOR[p.route]};{outline}{shadow}")
                seg.on("click", click_page(d, p.page))
                seg.tooltip(f"Page {p.page} · {LABEL[p.route]}" + (" · reviewed" if p.page in d.reviewed else ""))
        with ui.row().classes("gap-4"):
            for r in COLOR:
                swatch(COLOR[r], LABEL[r])
            swatch("#d64545", "Needs review")
            swatch("#1e293b", "Reviewed")


@ui.refreshable
def detail():
    d = cur()
    if not d:
        return
    p = d.profile.pages[d.selected - 1]
    res = d.results.get((p.page, p.route))
    reviewed = p.page in d.reviewed
    with ui.row().classes("w-full no-wrap items-stretch gap-3").style("align-items:stretch"):
        with ui.card().classes("w-1/2 shadow-none border").style("min-width:0"):
            with ui.row().classes("w-full items-center justify-between no-wrap"):
                ui.label(f"Original document · page {p.page}").classes("font-semibold")
                with ui.row().classes("gap-1"):
                    ui.button(icon="chevron_left", on_click=lambda: step_page(d, -1)).props("flat dense")
                    ui.button(icon="chevron_right", on_click=lambda: step_page(d, 1)).props("flat dense")
            if d.images.get(p.page):
                ui.image(d.images[p.page]).classes("w-full border")
        with ui.card().classes("w-1/2 shadow-none border").style("min-width:0;display:flex;flex-direction:column"):
            ui.label("Reading result").classes("font-semibold")
            with ui.row().classes("gap-2"):
                ui.badge(LABEL[p.route] + (" (manual)" if p.manual_override else "")) \
                    .style(f"background:{COLOR[p.route]} !important")
                ui.badge((p.language or "lang n/a").upper()).props("outline color=grey-8")
                if needs_review(d, p):
                    ui.badge("Needs review").style("background:#d64545 !important")
                if reviewed:
                    ui.badge("Reviewed").style("background:#1e293b !important")
            kv("Characters (PyMuPDF)", p.chars_nospace)
            kv("Characters (Tika)", p.tika_chars if p.tika_chars is not None else "n/a")
            kv("Image coverage", f"{round(p.image_coverage * 100)}%")
            with ui.row().classes("w-full justify-between text-sm"):
                ui.label("Router confidence").classes("text-gray-500").tooltip(CONF_HELP)
                ui.label(f"{round(p.confidence * 100)}%")
            ui.label("Why: " + "; ".join(p.reasons)).classes("text-xs text-gray-500")
            ui.select(LABEL, value=p.route, label="Override route",
                      on_change=lambda e, n=p.page: override_route(d, n, e.value)).classes("w-48")
            with ui.row().classes("gap-2"):
                ui.button("Re-run extraction", on_click=lambda: rerun(d, p.page)).props("outline dense")
                ui.button("Unmark reviewed" if reviewed else "Mark as reviewed",
                          on_click=lambda: toggle_reviewed(d, p.page)).props("outline dense")
                if res and not res.quality.passed and p.route != "vision":
                    ui.button("Retry with vision model",
                              on_click=lambda: override_route(d, p.page, "vision")).props("outline dense")
            if res:
                err = [i for i in res.quality.issues if "engine error" in i]
                if err:
                    ui.label(err[0]).classes("text-sm text-red-700")
                    ui.label("Open Model settings to check the engine.").classes("text-xs text-gray-600")
                else:
                    ui.label(f"Extraction: {res.seconds}s · quality {round(res.quality.score * 100)}%"
                             + (f" · {'; '.join(res.quality.issues)}" if res.quality.issues else "")
                             ).classes("text-xs text-gray-600")
                body = res.text or "(no text)"
            elif (d.name, p.page, p.route) in S.running:
                with ui.row().classes("items-center gap-2"):
                    ui.spinner(size="sm")
                    ui.label(f"Running {LABEL[p.route]}… see the progress card at the top.").classes("text-gray-600")
                body = ""
            else:
                ui.label("Not extracted yet.").classes("text-gray-500")
                ui.button("Run extraction", on_click=lambda: rerun(d, p.page)).props("outline dense")
                body = ""
            with ui.element("div").style("flex:1 1 0;min-height:260px;overflow:auto;border:1px solid #d1d5db;"
                                         "border-radius:4px;padding:8px;background:#fff"):
                ui.label(body).style("white-space:pre-wrap;font-family:monospace;font-size:12px")


@ui.refreshable
def gate():
    d = cur()
    with ui.card().classes("w-full shadow-none border"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Reading quality gate").classes("font-semibold")
            if not d:
                return
            flagged = sum(needs_review(d, p) for p in d.profile.pages)
            n = d.profile.n_pages
            ui.label(f"{n - flagged} of {n} pages passed · {flagged} flagged · {len(d.reviewed)} reviewed"
                     ).classes("text-gray-600")
            ui.button("Extract all pages", on_click=extract_all).props("outline dense")


@ui.refreshable
def analysis_view():
    d = cur()
    if not d:
        ui.label("Open a document from the library first.").classes("text-gray-500")
        return
    prof = d.profile
    if prof.languages:
        lang_text = ", ".join(f"{k.upper()} ({v} pages)" for k, v in prof.languages.items())
    elif not pre_test.LANGDETECT_OK:
        lang_text = "language detection package missing (pip install langdetect)"
    else:
        lang_text = "none detected (pages have too little text)"
    with ui.card().classes("w-full shadow-none border"):
        ui.label(d.name).classes("font-semibold")
        kv("Pages", prof.n_pages)
        kv("SHA-256", prof.sha256[:16] + "…")
        kv("Detected languages", lang_text)
        kv("OCR engine in use", ocr_model_label())
    with ui.card().classes("w-full shadow-none border"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Apache Tika profiling").classes("font-semibold")
            ui.button("Run Tika", on_click=lambda: background_tasks.create(run_tika(d))).props("outline dense")
        status = prof.tika_status
        if status == "running":
            with ui.row().classes("items-center gap-2"):
                ui.spinner(size="sm")
                ui.label("Tika is running. The first run can take a minute while the server starts.")
        elif status == "ok":
            ui.label("Tika finished. Per-page character counts are in the table below.").classes("text-sm")
        elif status == "error":
            ui.label(prof.tika_error).classes("text-sm text-red-700")
        else:
            ui.label("Not run yet.").classes("text-sm text-gray-500")
    for title, key in (("PDF metadata", "pdf"), ("Tika metadata", "tika")):
        meta = prof.file_metadata.get(key) or {}
        if meta:
            with ui.card().classes("w-full shadow-none border"):
                ui.label(title).classes("font-semibold")
                rows = [{"key": k, "value": str(v)[:200]} for k, v in list(meta.items())[:60]]
                ui.table(columns=[{"name": "key", "label": "Field", "field": "key", "align": "left"},
                                  {"name": "value", "label": "Value", "field": "value", "align": "left"}],
                         rows=rows, row_key="key", pagination=10).classes("w-full")
    with ui.card().classes("w-full shadow-none border"):
        ui.label("Per-page signals · click a row to open the page").classes("font-semibold")
        rows = [{"page": p.page, "route": LABEL[p.route], "pymupdf": p.chars_nospace,
                 "tika": p.tika_chars if p.tika_chars is not None else "–",
                 "img": f"{round(p.image_coverage * 100)}%", "printable": f"{round(p.printable_ratio * 100)}%",
                 "lang": (p.language or "–").upper(), "conf": f"{round(p.confidence * 100)}%"}
                for p in prof.pages]
        cols = [{"name": k, "label": l, "field": k, "align": "left"} for k, l in
                [("page", "Page"), ("route", "Route"), ("pymupdf", "Chars PyMuPDF"), ("tika", "Chars Tika"),
                 ("img", "Image"), ("printable", "Printable"), ("lang", "Lang"), ("conf", "Confidence")]]
        ui.table(columns=cols, rows=rows, row_key="page", pagination=15).classes("w-full") \
          .on("row-click", open_page_row)


@ui.refreshable
def validation_view():
    d = cur()
    if not d:
        ui.label("Open a document from the library first.").classes("text-gray-500")
        return
    rows = []
    for p in d.profile.pages:
        if needs_review(d, p):
            res = d.results.get((p.page, p.route))
            reason = "; ".join(res.quality.issues) if res and res.quality.issues else "; ".join(p.reasons)
            rows.append({"page": p.page, "route": LABEL[p.route],
                         "conf": f"{round(p.confidence * 100)}%", "reason": reason})
    with ui.card().classes("w-full shadow-none border"):
        ui.label("Review queue").classes("font-semibold")
        ui.label("In progress"
                 "Run 'Extract all pages' to check every page.").classes("text-xs text-gray-600")
        if not rows:
            ui.label("No pages need review.").classes("text-gray-500")
            return
        cols = [{"name": k, "label": l, "field": k, "align": "left"} for k, l in
                [("page", "Page"), ("route", "Route"), ("conf", "Confidence"), ("reason", "Reason")]]
        ui.table(columns=cols, rows=rows, row_key="page", pagination=15).classes("w-full") \
          .on("row-click", open_page_row)


def full_results(d: Doc) -> bytes:
    out = {"profile": d.profile.model_dump(), "ocr_engine": S.ocr_engine, "ocr_model": ocr_model_label(),
           "easyocr_langs": engines.EASYOCR["langs"], "vision_model": S.vision_model, "pages": []}
    for p in d.profile.pages:
        r = d.results.get((p.page, p.route))
        out["pages"].append({"page": p.page, "route": p.route, "reviewed": p.page in d.reviewed,
                             "text": r.text if r else None,
                             "quality": r.quality.model_dump() if r else None})
        meta_ui.attach(out, d)
    return json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8")


def full_text(d: Doc) -> bytes:
    parts = []
    for p in d.profile.pages:
        r = d.results.get((p.page, p.route))
        if r:
            parts.append(f"=== Page {p.page} ({p.route}) ===\n{r.text}")
    return "\n\n".join(parts).encode("utf-8")


@ui.refreshable
def export_view():
    d = cur()
    if not d:
        ui.label("Open a document from the library first.").classes("text-gray-500")
        return
    done = sum(1 for p in d.profile.pages if (p.page, p.route) in d.results)
    with ui.card().classes("w-full shadow-none border"):
        ui.label("Export").classes("font-semibold")
        ui.label(f"{done} of {d.profile.n_pages} pages extracted. Use 'Extract all pages' for a complete export."
                 ).classes("text-sm text-gray-600")
        stem = Path(d.name).stem
        with ui.row().classes("gap-2"):
            ui.button("Page diagnostics (JSON)", on_click=lambda: download_bytes(
                d.profile.model_dump_json(indent=2).encode("utf-8"), f"{stem}_diagnostics.json")).props("outline")
            ui.button("Extracted text (TXT)", on_click=lambda: download_bytes(
                full_text(d), f"{stem}_text.txt")).props("outline")
            ui.button("Full results (JSON)", on_click=lambda: download_bytes(
                full_results(d), f"{stem}_results.json")).props("outline")


@ui.refreshable
def settings_view():
    oll = engines.ollama_status()
    vis = oll.get("vision_models", [])
    with ui.card().classes("w-full shadow-none border"):
        ui.label("How the pieces fit").classes("font-semibold")
        ui.label("1 · Native text: PyMuPDF reads pages that have a good text layer (Tika profiles the file).").classes("text-sm")
        ui.label("2 · OCR: a text-reading engine handles scanned pagess.").classes("text-sm")
        ui.label("3 · Vision fallback: a general vision model handles pages where OCR output fails.").classes("text-sm")
    with ui.card().classes("w-full shadow-none border"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Engine status").classes("font-semibold")
            ui.button("Check engines" if not S.checked else "Re-check", on_click=recheck).props("outline dense")
        if not S.checked:
            ui.label("Click 'Check engines' to test every component.").classes("text-sm text-gray-600")
        else:
            pm, tk = engines.pymupdf_status(), engines.tika_env_status()
            status_row(pm["ok"], "PyMuPDF (native text, page images)",
                       f"version {pm['version']}" if pm["ok"] else pm["error"])
            tika_ok = tk["package"] and bool(tk["java"] or tk["client_only"])
            status_row(tika_ok, "Apache Tika",
                       f"Java: {tk['java'] or 'not found'} · tika package: {'yes' if tk['package'] else 'no'}"
                       + (f" · endpoint: {tk['endpoint']}" if tk["endpoint"] else ""))
            status_row(pre_test.LANGDETECT_OK, "Language detection (langdetect)",
                       "installed" if pre_test.LANGDETECT_OK else "not installed: pip install langdetect")
            for key, label in engines.OCR_ENGINES.items():
                s = engines.ocr_engine_status(key)
                status_row(s["ok"], label, s.get("detail", "") if s["ok"] else s["error"])
            status_row(oll["ok"], "Ollama (vision models)",
                       (f"{len(vis)} vision-capable models: " + (", ".join(vis) or "none")) if oll["ok"]
                       else oll["error"])
    with ui.card().classes("w-full shadow-none border"):
        ui.label("Step 2 · OCR for scanned pages").classes("font-semibold")
        ui.select(engines.OCR_ENGINES, value=S.ocr_engine, label="OCR engine",
                  on_change=lambda e: set_ocr_engine(e.value)).classes("w-96")
        k = S.ocr_engine
        if k in engines.OLLAMA_OCR_ENGINES:
            cfg = engines.OLLAMA_OCR_ENGINES[k]
            model = engines.find_ollama_model(cfg["match"])
            ui.label(f"Model in use: {model}" if model else
                     f"Not installed. Run 'ollama pull {cfg['pull']}' then click Re-check.").classes("text-xs text-gray-600")
            if k == "glm":
                ui.label("GLM-OCR lists German, English, French, Spanish, Russian, Chinese, Japanese and Korean. "
                         "Test other languages before relying on it.").classes("text-xs text-gray-600")
        elif k == "easyocr":
            ui.select(engines.EASYOCR_LANGS, value=[l for l in engines.EASYOCR["langs"] if l in engines.EASYOCR_LANGS],
                      multiple=True, label="EasyOCR languages",
                      on_change=lambda e: set_easyocr_langs(e.value)).props("use-chips").classes("w-96")
            ui.label("Classical line-level OCR (no tables or layout). Needs 'pip install easyocr'; models download "
                     "on first use. Only some language combinations are allowed.").classes("text-xs text-gray-600")
        else:
            uo_url = ui.input("Unlimited-OCR server URL", value=os.environ.get("UOCR_SERVER_URL", ""),
                              placeholder="http://gpu-host:10000").classes("w-96")
            ui.button("Connect", on_click=lambda: connect_uocr(uo_url.value)).props("outline dense")
            ui.label("Unlimited-OCR 2 needs an NVIDIA GPU. On this machine, connect to a GPU server that runs "
                     "the SGLang setup from the repository README.").classes("text-xs text-gray-600")
        ui.button("Test OCR on current page", on_click=lambda: test_engine("ocr")).props("outline dense")
    with ui.card().classes("w-full shadow-none border"):
        ui.label("Step 3 · Vision fallback").classes("font-semibold")
        general = [m for m in vis if "ocr" not in m.lower()] or vis
        ui.select(general, value=S.vision_model if S.vision_model in general else None,
                  label="Vision model (for example qwen3-vl:8b-instruct)",
                  on_change=lambda e: set_vision_model(e.value)).classes("w-96")
        if S.vision_model and "thinking" in S.vision_model.lower():
            ui.label("This is a thinking model: its reasoning cannot be reliably switched off and makes runs slow. "
                     "Prefer the instruct tag.").classes("text-xs text-red-700")
        ui.label("Thinking mode is switched off in requests. If a Qwen3-VL run still shows long reasoning, pull the "
                 "instruct tag: ollama pull qwen3-vl:8b-instruct").classes("text-xs text-gray-600")
        if not general:
            ui.label("No vision models found. Install one, then click Re-check.").classes("text-xs text-gray-600")
        ui.button("Test vision on current page", on_click=lambda: test_engine("vision")).props("outline dense")


# ------------------------------------------------------------------- layout
NAV = [("library", "Document library"), ("analysis", "Document analysis"), ("extraction", "Text extraction"),
       ("metadata", "Metadata extraction"), ("validation", "Validation"), ("export", "Export"),
       ("settings", "Model settings")]


@ui.refreshable
def nav():
    for key, label in NAV:
        if key == "settings":
            ui.separator().classes("my-2 opacity-30")
        item = ui.label(label).classes("px-2 py-1 rounded cursor-pointer w-full "
                                       + ("bg-slate-600" if S.view == key else "hover:bg-slate-700"))
        item.on("click", lambda _, k=key: show(k))


def show(view: str):
    S.view = view
    for key, c in containers.items():
        c.set_visibility(key == view)
    nav.refresh()

meta_ui.setup(S=S, pipe=pipe, cur=cur, notify=notify, job_start=job_start, job_end=job_end,
              status_bar=status_bar, download_bytes=download_bytes, LABEL=LABEL)

@ui.page("/")
def index():
    S.client = ui.context.client
    containers.clear()
    ui.add_head_html("<style>body{background:#f5f6f8}</style>")

    with ui.header().classes("bg-white text-black items-center justify-between border-b"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("menu_book")
            ui.label("CodebookExtractor").classes("font-semibold")
        ui.label("Demo").classes("text-sm text-gray-500")

    with ui.left_drawer(value=True, fixed=True).classes("bg-slate-800 text-white"):
        ui.label("WORKSPACE").classes("font-bold mb-2")
        nav()

    with ui.column().classes("w-full max-w-6xl mx-auto gap-3"):
        status_bar()
        with ui.column().classes("w-full gap-3") as c:
            ui.label("Document library").classes("text-xl font-medium")
            ui.upload(label="Drop codebook PDFs here", auto_upload=True, multiple=True,
                      on_upload=handle_upload).props("accept=.pdf flat bordered").classes("w-full")
            library_list()
        containers["library"] = c

        with ui.column().classes("w-full gap-3") as c:
            ui.label("Document analysis").classes("text-xl font-medium")
            analysis_view()
        containers["analysis"] = c

        with ui.column().classes("w-full gap-3") as c:
            ui.label("Codebook analysis").classes("text-xl font-medium")
            metrics()
            strip()
            detail()
            gate()
        containers["extraction"] = c

        with ui.column().classes("w-full gap-3") as c:
            meta_ui.build()
        containers["metadata"] = c

        with ui.column().classes("w-full gap-3") as c:
            ui.label("Validation").classes("text-xl font-medium")
            validation_view()
        containers["validation"] = c

        with ui.column().classes("w-full gap-3") as c:
            ui.label("Export").classes("text-xl font-medium")
            export_view()
        containers["export"] = c

        with ui.column().classes("w-full gap-3") as c:
            ui.label("Model settings").classes("text-xl font-medium")
            settings_view()
        containers["settings"] = c

    ui.timer(1.0,meta_ui.tick)  # keeps the progress card and live output moving
    # keeps elapsed time and counters moving
    show(S.view)

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CodebookExtractor", port=8080, reload=False)