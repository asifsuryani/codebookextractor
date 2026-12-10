from __future__ import annotations
import json
import os
import re
import time
from typing import Optional

from . import engines

LIVE: dict = {"page": None, "model": "", "input": "", "full_prompt": "", "text": ""}
MAX_INPUT_CHARS = int(os.environ.get("CB_LLM_MAX_INPUT", "16000"))

#This prompt will be shown in Metadata tab, which can be updated but to update default we need to make changes here.

DEFAULT_PROMPT = """# Role
You are an expert in survey research and research data documentation. You extract metadata from social science codebooks and questionnaires, in English or German (or mixed).

# Task
Below is the text of ONE page (page {page_number}) of a codebook or questionnaire. Extract all metadata that is explicitly written on this page, completely and accurately. Most pages contain only some of the categories below; leave the rest empty. First decide what kind of page it is (page_type).

# What to extract
1. Study: title, alternative title, identifier, authors, institutions, description, objectives and topics, publication year, version, persistent identifiers.
2. Methodology: target population, sampling method, sample size, geographic and temporal coverage, data collection period and method, study design, waves, weighting.
3. Dataset: name, identifier, version, number of variables and observations, format, structure.
4. Questions: question number, exact question text, interviewer instructions, universe, routing, response type, and every answer category with its code, label, routing and, if shown, frequency and percent.
5. Variables (only where the page names them): variable name, label, description, type, format, measurement level, the question it belongs to, value codes and labels, missing codes, derived-variable rules, related variables, statistics (valid, missing, minimum, maximum, mean, median, standard deviation).
6. Administrative: copyright, licence, access conditions, funding, contact.
7. Additional: other relevant metadata that fits nowhere above.

# General rules
- Use only what is written on this page. Never guess, infer, complete or invent.
- Copy question texts, labels, categories and instructions exactly as written. Do not translate, shorten, paraphrase or correct them. Keep the original language.
- Keep codes exactly as printed, even if they look unusual.
- A question number (1, 1a, 2b) is NOT a variable name. Fill "variables" only when the page names variables (for example V001 or ALTER). Otherwise leave it empty.
- Attach each category and statistic to its own question or variable. Keep different questions separate.
- If an entry starts or ends at the page edge, set continues_from_previous_page or continues_on_next_page.
- Unknown text fields: "". Unknown lists: [].
- Evidence: for every record give one exact, contiguous quote (at most 200 characters) copied from this page. Do not alter it.
- Avoid duplicate records.
- Return only JSON that follows the given schema, with no text outside the JSON.

# Rules for questionnaires
- UNIVERSE: a line such as "ALLE:" or "Nur für Befragte, die ..." states who is asked. It applies to every question that FOLLOWS it, until another such line appears. Copy it exactly, including the colon. Never attach it to a question above it.
- ROUTING: text printed next to an answer category or after a question, such as "Frage 1a stellen", "weiter mit F5" or "-> 7", goes into the routing field of that category (or of the question). Copy it exactly.
- INTERVIEWER INSTRUCTIONS: text in capital letters or in brackets that is addressed to the interviewer, such as "(BEI FRAGE 1 GENANNTE BEURTEILUNG EINSETZEN)", goes into interviewer_instructions, not into question_text. question_text keeps only the wording read to the respondent. If a blank such as "für ?" shows that an earlier answer is inserted, keep the blank as printed and add a note to flags.
- MISSING: set is_missing to true only for missing or non-response categories such as "K.M.", "keine Angabe", "weiß nicht", "trifft nicht zu" or a code like -99. Keep their code and label.
- RESPONSE TYPE: use "closed" when answer categories are listed. Use "open" only if the page itself says that the answer is free text (for example "offen", "Freitext", "wörtlich notieren"). Otherwise use "unspecified".
- INSTITUTIONS: names of institutes, universities, publishers or funders in headers, footers or title blocks go into institutions, never into flags.
- FLAGS: only for problems, never for content. Examples: damaged text that looks like an OCR error (keep it as printed and write: Possible OCR error: "<text>"), ambiguous or contradictory entries, unclear abbreviations.

# Example (invented, for format only; never copy its content)
Page text:
<<<
Institut für Beispielforschung, Musterstadt
ALLE:
7. Wie zufrieden sind Sie mit Ihrer Wohnung?
1. Zufrieden
2. Unzufrieden Weiter mit Frage 7a
3. K.A.
7a. Was gefällt Ihnen nicht? (ANTWORT WÖRTLICH NOTIEREN)
>>>
Output:
{"page_type":"questionnaire","institutions":[{"name":"Institut für Beispielforschung, Musterstadt","role":"institution","evidence":"Institut für Beispielforschung, Musterstadt"}],"questions":[{"question_number":"7","question_text":"Wie zufrieden sind Sie mit Ihrer Wohnung?","interviewer_instructions":[],"universe":"ALLE:","routing":"","response_type":"closed","categories":[{"code":"1","label":"Zufrieden","is_missing":false,"routing":""},{"code":"2","label":"Unzufrieden","is_missing":false,"routing":"Weiter mit Frage 7a"},{"code":"3","label":"K.A.","is_missing":true,"routing":""}],"continues_from_previous_page":false,"continues_on_next_page":false,"flags":[],"evidence":"7. Wie zufrieden sind Sie mit Ihrer Wohnung?"},{"question_number":"7a","question_text":"Was gefällt Ihnen nicht?","interviewer_instructions":["ANTWORT WÖRTLICH NOTIEREN"],"universe":"ALLE:","routing":"","response_type":"open","categories":[],"continues_from_previous_page":false,"continues_on_next_page":false,"flags":[],"evidence":"7a. Was gefällt Ihnen nicht? (ANTWORT WÖRTLICH NOTIEREN)"}],"variables":[],"flags":[]}

# Page text
{document_content}"""

STR = {"type": "string"}
BOOL = {"type": "boolean"}


def _strs():
    return {"type": "array", "items": STR}


def _obj(props: dict, required=None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


CATEGORY = _obj({"code": STR, "label": STR, "is_missing": BOOL, "routing": STR,
                 "frequency": STR, "percent": STR, "evidence": STR},
                ["code", "label", "is_missing", "routing"])
QUESTION = _obj({
    "question_number": STR, "question_text": STR, "interviewer_instructions": _strs(), "universe": STR,
    "routing": STR, "response_type": {"type": "string", "enum": ["closed", "open", "numeric", "unspecified"]},
    "categories": {"type": "array", "items": CATEGORY},
    "continues_from_previous_page": BOOL, "continues_on_next_page": BOOL,
    "flags": _strs(), "evidence": STR},
    ["question_number", "question_text", "interviewer_instructions", "universe", "routing",
     "response_type", "categories", "flags", "evidence"])
VARIABLE = _obj({
    "variable_name": STR, "variable_label": STR, "description": STR, "variable_type": STR,
    "measurement_level": STR, "question_number": STR,
    "categories": {"type": "array", "items": CATEGORY},
    "derived_definition": STR, "related_variables": _strs(),
    "statistics": _obj({"valid": STR, "missing": STR, "minimum": STR, "maximum": STR,
                        "mean": STR, "median": STR, "std_dev": STR}),
    "continues_from_previous_page": BOOL, "continues_on_next_page": BOOL,
    "flags": _strs(), "evidence": STR}, ["variable_name", "evidence"])

SCHEMA = _obj({
    "page_type": {"type": "string", "enum": ["front_matter", "methodology", "questionnaire", "variable_list",
                                             "statistics", "administrative", "other"]},
    "institutions": {"type": "array", "items": _obj({"name": STR, "role": STR, "evidence": STR},
                                                    ["name", "role", "evidence"])},
    "study": _obj({"title": STR, "alternative_title": STR, "identifier": STR, "authors": _strs(),
                   "description": STR, "topics": _strs(), "publication_year": STR, "version": STR,
                   "persistent_identifiers": _strs(), "evidence": STR}),
    "methodology": _obj({"target_population": STR, "sampling_method": STR, "sample_size": STR,
                         "geographic_coverage": STR, "temporal_coverage": STR, "data_collection_period": STR,
                         "data_collection_method": STR, "study_design": STR, "waves": STR, "weighting": STR,
                         "evidence": STR}),
    "dataset": _obj({"name": STR, "identifier": STR, "version": STR, "number_of_variables": STR,
                     "number_of_observations": STR, "format": STR, "structure": STR, "evidence": STR}),
    "questions": {"type": "array", "items": QUESTION},
    "variables": {"type": "array", "items": VARIABLE},
    "administrative": _obj({"copyright": STR, "licence": STR, "access_conditions": STR, "funding": STR,
                            "contact": STR, "evidence": STR}),
    "additional": {"type": "array", "items": _obj({"name": STR, "value": STR, "evidence": STR}, ["name", "value"])},
    "flags": _strs(),
}, ["page_type", "institutions", "questions", "variables", "flags"])


class Cancelled(Exception):
    pass


def pick_default_model(models: list[str]) -> Optional[str]:
    bad = ("ocr", "vl", "guardian", "coder", "embed", "r1", "gpt-oss")
    cand = [m for m in models if not any(b in m.lower() for b in bad)]
    for pref in ("qwen2.5", "llama3.1", "mistral", "gemma", "granite", "phi4"):
        for m in cand:
            if pref in m.lower():
                return m
    return cand[0] if cand else None


def build_prompt(prompt: str, page_no: int, text_in: str) -> str:
    p = prompt.strip().replace("{page_number}", str(page_no))
    p = p.replace("{metadata_schema}", "the JSON schema enforced by the system")
    if "{document_content}" in p:
        return p.replace("{document_content}", f"<<<\n{text_in}\n>>>")
    return f"{p}\n\nPAGE {page_no} TEXT:\n<<<\n{text_in}\n>>>"


def parse_json(text: str):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t), ""
    except Exception as exc:
        err = str(exc)
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0)), ""
        except Exception:
            pass
    return None, f"Output is not valid JSON ({err})"


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return "; ".join(_s(x) for x in v)
    if isinstance(v, dict):
        return ", ".join(f"{k}={_s(x)}" for k, x in v.items() if x not in ("", None, [], {}))
    return str(v)


def _cats(cats) -> str:
    out = []
    for c in cats or []:
        if not isinstance(c, dict):
            out.append(_s(c))
            continue
        t = f"{_s(c.get('code'))} = {_s(c.get('label'))}"
        if c.get("is_missing"):
            t += " [missing]"
        if c.get("routing"):
            t += f" → {_s(c['routing'])}"
        stats = ", ".join(x for x in (f"n={_s(c['frequency'])}" if c.get("frequency") else "",
                                      f"{_s(c['percent'])}%" if c.get("percent") else "") if x)
        if stats:
            t += f" ({stats})"
        out.append(t)
    return "; ".join(out)


def rows_from(parsed) -> list[dict]:
    """One row per question and per variable."""
    if not isinstance(parsed, dict):
        return []
    rows = []
    for q in parsed.get("questions") or []:
        if not isinstance(q, dict):
            continue
        det = []
        if q.get("universe"):
            det.append("Universe: " + _s(q["universe"]))
        if q.get("interviewer_instructions"):
            det.append("Interviewer: " + _s(q["interviewer_instructions"]))
        if q.get("routing"):
            det.append("Routing: " + _s(q["routing"]))
        if q.get("continues_from_previous_page"):
            det.append("continues from previous page")
        if q.get("continues_on_next_page"):
            det.append("continues on next page")
        rows.append({"id": len(rows), "kind": "Question", "ref": _s(q.get("question_number")),
                     "text": _s(q.get("question_text")), "type": _s(q.get("response_type")),
                     "details": " | ".join(det), "categories": _cats(q.get("categories")),
                     "flags": _s(q.get("flags")), "evidence": _s(q.get("evidence"))})
    for v in parsed.get("variables") or []:
        if not isinstance(v, dict):
            continue
        det = []
        for key, lab in (("description", "Description"), ("measurement_level", "Level"),
                         ("question_number", "Question"), ("derived_definition", "Derived"),
                         ("related_variables", "Related"), ("statistics", "Statistics")):
            if v.get(key):
                det.append(f"{lab}: {_s(v[key])}")
        rows.append({"id": len(rows), "kind": "Variable", "ref": _s(v.get("variable_name")),
                     "text": _s(v.get("variable_label")), "type": _s(v.get("variable_type")),
                     "details": " | ".join(det), "categories": _cats(v.get("categories")),
                     "flags": _s(v.get("flags")), "evidence": _s(v.get("evidence"))})
    return rows


def page_facts(parsed) -> list[dict]:
    """Study, methodology, dataset, administrative, institutions, additional and flags as simple rows."""
    if not isinstance(parsed, dict):
        return []
    rows = []

    def add(section, field, value):
        rows.append({"id": len(rows), "section": section, "field": field, "value": _s(value)})

    for sec in ("study", "methodology", "dataset", "administrative"):
        obj = parsed.get(sec)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k != "evidence" and v not in ("", None, [], {}):
                    add(sec, k, v)
    for inst in parsed.get("institutions") or []:
        if isinstance(inst, dict) and inst.get("name"):
            add("institution", inst.get("role") or "name", inst["name"])
    for a in parsed.get("additional") or []:
        if isinstance(a, dict):
            add("additional", a.get("name", ""), a.get("value", ""))
    for f in parsed.get("flags") or []:
        add("flag", "", f)
    return rows


def run_extraction(model: str, prompt: str, page_no: int, page_text: str) -> dict:
    """Run the LLM on one page. Never raises: problems are returned in rec['error']."""
    t0 = time.perf_counter()
    notes: list[str] = []
    text_in = (page_text or "").strip()
    if len(text_in) > MAX_INPUT_CHARS:
        text_in = text_in[:MAX_INPUT_CHARS]
        notes.append(f"Page text was cut to {MAX_INPUT_CHARS} characters")
    full_prompt = build_prompt(prompt, page_no, text_in)
    rec = {"page": page_no, "model": model, "prompt": prompt, "full_prompt": full_prompt,
           "input_text": text_in, "output": "", "parsed": None, "error": "", "notes": notes, "seconds": 0.0}
    LIVE.update(page=page_no, model=model, input=text_in, full_prompt=full_prompt, text="")
    if not text_in:
        rec["error"] = "This page has no extracted text."
        return rec
    try:
        import ollama
        num_predict = int(os.environ.get("CB_LLM_MAX_TOKENS", "4096"))
        client = ollama.Client(host=os.environ.get("OLLAMA_HOST"),
                               timeout=float(os.environ.get("CB_LLM_TIMEOUT", "900")))
        base = dict(model=model, messages=[{"role": "user", "content": full_prompt}],
                    options={"temperature": 0, "num_ctx": int(os.environ.get("CB_LLM_CTX", "12288")),
                             "num_predict": num_predict},
                    keep_alive="30m", stream=True)
        engines.PROGRESS.update(chars=0, think_chars=0, notes=[])
        parts: list[str] = []
        last = None
        for fmt in (SCHEMA, "json"):          # structured output first, plain JSON mode as fallback
            parts.clear()
            LIVE["text"] = ""
            engines.PROGRESS["chars"] = 0
            started = False
            try:
                for chunk in engines._stream_chunks(client, dict(base, format=fmt)):
                    started = True
                    if engines.PROGRESS.get("cancel"):
                        raise Cancelled()
                    msg = chunk["message"]
                    think = getattr(msg, "thinking", None)
                    if think:
                        engines.PROGRESS["think_chars"] += len(think)
                    piece = getattr(msg, "content", None) or ""
                    if piece:
                        parts.append(piece)
                        LIVE["text"] += piece
                        engines.PROGRESS["chars"] += len(piece)
                    if getattr(chunk, "done", False) and (getattr(chunk, "eval_count", None) or 0) >= num_predict:
                        notes.append(f"Hit the output limit ({num_predict} tokens); the extraction is PARTIAL")
                last = None
                break
            except Cancelled:
                raise
            except Exception as exc:
                last = exc
                if started:
                    break
        output = "".join(parts)
        rec["output"] = output
        if last is not None and not output:
            rec["error"] = f"Model call failed: {last}"
        elif last is not None:
            notes.append(f"Stream interrupted: {last}")
        if output:
            parsed, err = parse_json(output)
            rec["parsed"] = parsed
            if err:
                rec["error"] = err
            elif not isinstance(parsed, dict) or not (isinstance(parsed.get("questions"), list)
                                                      or isinstance(parsed.get("variables"), list)):
                rec["error"] = 'The JSON has no "questions" or "variables" list'
    except Cancelled:
        rec["error"] = "Cancelled by user"
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["notes"] = notes
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    return rec