# meta_ui.py
from __future__ import annotations
import json
from pathlib import Path
from nicegui import run, ui
from cb import engines, metadata

# injected by setup() from app.py
S = pipe = cur = notify = job_start = job_end = status_bar = download_bytes = LABEL = None

BOX = ("flex:1 1 0;min-height:320px;max-height:520px;overflow:auto;border:1px solid #d1d5db;"
       "border-radius:4px;padding:8px;background:#fff")
MONO = "white-space:pre-wrap;font-family:monospace;font-size:12px"


def setup(**kw):
    globals().update(kw)
    if not hasattr(S, "meta_prompt"):
        S.meta_prompt = metadata.DEFAULT_PROMPT
    if not hasattr(S, "meta_model"):
        S.meta_model = metadata.pick_default_model(engines.ollama_status().get("models", []))
    if not hasattr(S, "meta_skip"):
        S.meta_skip = True


def _meta(d) -> dict:
    if not hasattr(d, "meta"):
        d.meta = {}
    return d.meta


def refresh_views():
    controls.refresh()
    io.refresh()
    parsed.refresh()


def attach(out: dict, d) -> None:
    out["metadata"] = {str(k): {"model": v["model"], "prompt": v["prompt"], "parsed": v["parsed"],
                                "error": v["error"]} for k, v in _meta(d).items()}


def tick():
    if S.job:
        status_bar.refresh()
        if S.view == "metadata" and S.job.get("kind") == "meta":
            io.refresh()


# ------------------------------------------------------------------ actions
def set_model(e):
    S.meta_model = e.value


def reset_prompt():
    S.meta_prompt = metadata.DEFAULT_PROMPT


def step(delta: int):
    d = cur()
    if d:
        d.selected = max(1, min(d.profile.n_pages, d.selected + delta))
        refresh_views()


async def _ensure_text(d, n: int):
    p = d.profile.pages[n - 1]
    res = d.results.get((n, p.route))
    if res is None:
        res = await run.io_bound(pipe.extract_page, d.profile, n, p.route)
        d.results[(n, p.route)] = res
    return res


async def run_one():
    d = cur()
    if not d:
        notify("Open a document first", type="warning")
        return
    if not S.meta_model:
        notify("No LLM selected. Pull one, for example 'ollama pull qwen2.5:7b', then click Re-check.",
               type="warning")
        return
    n = d.selected
    tok = job_start(f"Metadata extraction · page {n}", hint="Local LLM. A page usually takes 10 to 60 seconds.")
    if tok is None:
        notify("Another job is running. Please wait for it to finish.", type="warning")
        return
    tok["kind"] = "meta"
    try:
        res = await _ensure_text(d, n)
        _meta(d)[n] = await run.io_bound(metadata.run_extraction, S.meta_model, S.meta_prompt, n, res.text)
    except Exception as exc:
        notify(f"Page {n}: {exc}", type="negative")
    finally:
        job_end(tok)
    refresh_views()


async def run_all():
    d = cur()
    if not d:
        notify("Open a document first", type="warning")
        return
    if not S.meta_model:
        notify("No LLM selected.", type="warning")
        return
    todo = []
    for p in d.profile.pages:
        res = d.results.get((p.page, p.route))
        if not res or not res.text.strip():
            continue
        rec = _meta(d).get(p.page)
        if S.meta_skip and rec and rec.get("parsed") is not None and not rec.get("error"):
            continue
        todo.append(p)
    if not todo:
        notify("Nothing to do. Extract pages first ('Extract all pages' in Text extraction), "
               "or untick 'Skip pages already done'.", type="warning", multi_line=True)
        return
    tok = job_start("Metadata extraction · all extracted pages", total=len(todo),
                    hint="Pages without extracted text are skipped.")
    if tok is None:
        notify("Another job is running. Please wait for it to finish.", type="warning")
        return
    tok["kind"] = "meta"
    try:
        for i, p in enumerate(todo, start=1):
            if engines.PROGRESS.get("cancel"):
                break
            tok["label"] = f"Metadata extraction · page {p.page}"
            res = d.results[(p.page, p.route)]
            _meta(d)[p.page] = await run.io_bound(metadata.run_extraction, S.meta_model, S.meta_prompt,
                                                  p.page, res.text)
            tok["done"] = i
            parsed.refresh()
    finally:
        job_end(tok)
    refresh_views()
    notify("Metadata extraction finished", type="positive")


def download_meta():
    d = cur()
    if not d:
        return
    out = {"document": d.name, "model": S.meta_model}
    attach(out, d)
    download_bytes(json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8"),
                   f"{Path(d.name).stem}_metadata.json")


# -------------------------------------------------------------------- views
@ui.refreshable
def controls():
    d = cur()
    models = [m for m in engines.ollama_status().get("models", []) if "ocr" not in m.lower()]
    with ui.card().classes("w-full shadow-none border"):
        if not d:
            ui.label("Open a document from the library first.").classes("text-gray-500")
            return
        with ui.row().classes("w-full items-center gap-4"):
            ui.select(models, value=S.meta_model if S.meta_model in models else None,
                      label="LLM model (Ollama)", on_change=set_model).classes("w-72")
            with ui.row().classes("items-center gap-1 no-wrap"):
                ui.button(icon="chevron_left", on_click=lambda: step(-1)).props("flat dense")
                ui.label(f"Page {d.selected} of {d.profile.n_pages}")
                ui.button(icon="chevron_right", on_click=lambda: step(1)).props("flat dense")
        with ui.row().classes("items-center gap-2"):
            ui.button("Run on this page", on_click=run_one).props("outline dense")
            ui.button("Run on all extracted pages", on_click=run_all).props("outline dense")
            ui.checkbox("Skip pages already done").bind_value(S, "meta_skip")
            ui.button("Download metadata JSON", on_click=download_meta).props("outline dense")
        ui.label("Recommended: a non-reasoning model such as qwen2.5, llama3.1 or mistral. With reasoning models "
                 "the JSON schema may not be enforced when thinking is switched off.").classes("text-xs text-gray-600")


@ui.refreshable
def io():
    d = cur()
    if not d:
        return
    n = d.selected
    p = d.profile.pages[n - 1]
    res = d.results.get((n, p.route))
    rec = _meta(d).get(n)
    live = bool(S.job and S.job.get("kind") == "meta" and metadata.LIVE.get("page") == n)
    if live:
        inp, out, full = metadata.LIVE["input"], metadata.LIVE["text"], metadata.LIVE["full_prompt"]
        info = f"{metadata.LIVE['model']} · running, output streams live"
    elif rec:
        inp, out, full = rec["input_text"], rec["output"], rec["full_prompt"]
        info = f"{rec['model']} · {rec['seconds']} s"
    else:
        inp, out, full = (res.text if res else ""), "", ""
        info = "not run yet for this page"
    with ui.card().classes("w-full shadow-none border"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label(f"Input and output · page {n}").classes("font-semibold")
            ui.label(info).classes("text-xs text-gray-600")
        with ui.row().classes("w-full no-wrap items-stretch gap-3"):
            for title, body, empty in (
                    ("Input · page text sent to the model", inp,
                     "No text for this page yet. Extract it in 'Text extraction', or run metadata extraction "
                     "(it extracts the page first)."),
                    ("Output · model response", out, "No output yet. Click 'Run on this page'.")):
                with ui.column().classes("w-1/2 gap-1").style("min-width:0"):
                    ui.label(title).classes("text-sm font-medium")
                    with ui.element("div").style(BOX):
                        ui.label(body or empty).style(MONO)
        if full:
            with ui.expansion("Full prompt as sent to the model").classes("w-full"):
                ui.label(full).style(MONO)


@ui.refreshable
def parsed():
    d = cur()
    if not d:
        return
    n = d.selected
    rec = _meta(d).get(n)
    with ui.card().classes("w-full shadow-none border"):
        ui.label(f"Extracted metadata · page {n}").classes("font-semibold")
        done = len(_meta(d))
        total = sum(len(metadata.rows_from(r["parsed"])) for r in _meta(d).values() if r.get("parsed"))
        if done:
            ui.label(f"{done} pages processed · {total} variables found so far in this document"
                     ).classes("text-xs text-gray-600")
        if not rec:
            ui.label("Nothing extracted for this page yet.").classes("text-gray-500")
            return
        if rec["error"]:
            ui.label(rec["error"]).classes("text-sm text-red-700")
        for note in rec["notes"]:
            ui.label(note).classes("text-sm text-amber-800")
        rows = metadata.rows_from(rec["parsed"]) if rec["parsed"] else []
        if rec["parsed"] is not None and not rows and not rec["error"]:
            ui.label("The model found no variables on this page.").classes("text-gray-500")
        if rows:
            cols = [{"name": k, "label": l, "field": k, "align": "left"} for k, l in
                    [("variable", "Variable"), ("label", "Label"), ("qno", "Question no."),
                     ("question", "Question text"), ("type", "Type"), ("values", "Value labels"),
                     ("missing", "Missing values"), ("evidence", "Evidence quote")]]
            ui.table(columns=cols, rows=rows, row_key="id", pagination=10).classes("w-full")


def build():
    ui.label("Metadata extraction").classes("text-xl font-medium")
    controls()
    with ui.card().classes("w-full shadow-none border"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Prompt used").classes("font-semibold")
            ui.button("Reset to default", on_click=reset_prompt).props("outline dense")
        ui.label("This instruction is sent together with the page text. Edit it and run again to compare results. "
                 "The output is constrained to the JSON schema below.").classes("text-xs text-gray-600")
        ui.textarea().bind_value(S, "meta_prompt").props("outlined autogrow").classes("w-full font-mono text-xs")
        with ui.expansion("JSON schema the output must follow").classes("w-full"):
            ui.label(json.dumps(metadata.SCHEMA, indent=2)).style(MONO)
    io()
    parsed()