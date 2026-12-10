from __future__ import annotations
import html
import importlib.util
import io
import json
import os
import re
import shutil
import tempfile
import threading
from itertools import groupby
from typing import Optional

LANG_MAP = {"de": "deu", "en": "eng", "fr": "fra", "es": "spa", "it": "ita", "nl": "nld",
            "pt": "por", "pl": "pol", "cs": "ces", "da": "dan", "fi": "fin",
            "no": "nor", "ru": "rus", "tr": "tur"}

PROGRESS = {"chars": 0, "think_chars": 0, "cancel": False, "notes": []}   # read by the UI and pipeline
TRANSCRIBE_PROMPT = ("Transcribe all text on this page exactly, in reading order. "
                     "Render tables as Markdown tables. Do not add commentary.")
OCR_PROMPTS = {"glm-ocr": "Text Recognition:", "deepseek-ocr": "Free OCR."}

OLLAMA_OCR_ENGINES = {
    "glm": {"label": "GLM-OCR (Ollama)", "match": "glm-ocr", "pull": "glm-ocr"},
    "deepseek": {"label": "DeepSeek-OCR (Ollama)", "match": "deepseek-ocr", "pull": "deepseek-ocr"},
}
OCR_ENGINES = {"glm": "GLM-OCR (Ollama)", "deepseek": "DeepSeek-OCR (Ollama)",
               "easyocr": "EasyOCR (classical baseline)", "unlimited": "Unlimited-OCR 2 (GPU server)"}

EASYOCR = {"langs": ["de", "en"]}
EASYOCR_LANGS = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
                 "nl": "Dutch", "pt": "Portuguese", "pl": "Polish", "cs": "Czech", "sv": "Swedish",
                 "da": "Danish", "fi": "Finnish", "tr": "Turkish", "ru": "Russian", "uk": "Ukrainian"}

_cache: dict = {}


def clear_caches() -> None:
    _cache.clear()


# ------------------------------------------------------------------ PyMuPDF
def pymupdf_status() -> dict:
    try:
        import pymupdf
        return {"ok": True, "version": getattr(pymupdf, "__version__", "")}
    except Exception as exc:
        return {"ok": False, "error": f"PyMuPDF not available: {exc} (pip install pymupdf)"}


# ------------------------------------------------------------------- Ollama
def _name(m) -> Optional[str]:
    for key in ("model", "name"):
        v = getattr(m, key, None)
        if v:
            return v
        if isinstance(m, dict) and m.get(key):
            return m[key]
    return None


def ollama_status() -> dict:
    if "ollama" in _cache:
        return _cache["ollama"]
    try:
        import ollama
    except ImportError:
        res = {"ok": False, "models": [], "vision_models": [],
               "error": "ollama package not installed use (pip install ollama)"}
    else:
        try:
            client = ollama.Client(host=os.environ.get("OLLAMA_HOST"), timeout=5)
            data = client.list()
            raw = getattr(data, "models", None)
            if raw is None:
                raw = data["models"]
            names = [n for n in (_name(m) for m in raw) if n]
            vision, known = [], False
            for n in names:
                try:
                    info = client.show(n)
                    caps = getattr(info, "capabilities", None)
                    if caps is None and isinstance(info, dict):
                        caps = info.get("capabilities")
                except Exception:
                    caps = None
                if caps is not None:
                    known = True
                    if "vision" in caps:
                        vision.append(n)
            res = {"ok": True, "models": names, "vision_models": vision if known else names}
        except Exception as exc:
            res = {"ok": False, "models": [], "vision_models": [],
                   "error": f"Ollama is not reachable ({exc}). Start the Ollama app or run 'ollama serve'."}
    _cache["ollama"] = res
    return res


def find_ollama_model(match: str) -> Optional[str]:
    for n in ollama_status().get("models", []):
        if match in n.lower():
            return n
    return None


def _stream_chunks(client, kwargs):
    """Stream a chat request with thinking switched off; fall back if that option is unsupported."""
    for no_think in (True, False):
        kw = dict(kwargs)
        if no_think:
            kw["think"] = False
        started = False
        try:
            for chunk in client.chat(**kw):
                started = True
                yield chunk
            return
        except TypeError:
            if no_think and not started:
                continue
            raise
        except Exception as exc:
            if no_think and not started and "think" in str(exc).lower():
                continue
            raise


# ------------------------------------------------- loop detection and cleanup
FILLER_RE = re.compile(r"^[\s_\-=.·•*~|:]+$")


def _tail_lines(text: str, n: int):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[-n:] if len(lines) >= n else None


def _looping(text: str) -> bool:
    last = _tail_lines(text, 8)
    if last and len(set(last)) == 1:
        return True
    last = _tail_lines(text, 12)
    if last and all(FILLER_RE.match(l) for l in last):
        return True
    if len(text) < 800:
        return False
    if not text[-300:].strip():
        return True
    tail = text[-100:]
    return text[-3000:].count(tail) >= 4


def _trim_loop(text: str) -> str:
    lines = text.splitlines()
    n0 = len(lines)
    while lines:
        s = lines[-1].strip()
        if not s or FILLER_RE.match(s) or (len(lines) > 1 and s == lines[-2].strip()):
            lines.pop()
        else:
            break
    if len(lines) < n0:
        return "\n".join(lines).rstrip()
    tail = text[-100:]                       # fallback: block-level repetition
    idx = text.find(tail)
    return text[: idx + len(tail)]


def clean_repeats(text: str, min_run: int = 4):
    """Collapse runs of identical consecutive lines. Returns (text, number of removed lines)."""
    out, removed = [], 0
    for key, grp in groupby(text.splitlines(), key=lambda l: l.strip()):
        g = list(grp)
        if key and len(g) >= min_run:
            out.append(g[0])
            removed += len(g) - 1
        else:
            out.extend(g)
    return "\n".join(out).rstrip(), removed


def _ollama_stream(model: str, prompt: str, png: bytes, num_predict: Optional[int] = None) -> str:
    import ollama
    num_predict = num_predict or int(os.environ.get("CBI_MAX_TOKENS", "4096"))
    timeout = float(os.environ.get("CBI_VISION_TIMEOUT", "900"))
    client = ollama.Client(host=os.environ.get("OLLAMA_HOST"), timeout=timeout)
    PROGRESS.update(chars=0, think_chars=0, notes=[])
    options = {"temperature": 0, "num_ctx": 8192, "num_predict": num_predict}
    if os.environ.get("CBI_REPEAT_PENALTY"):
        options["repeat_penalty"] = float(os.environ["CBI_REPEAT_PENALTY"])
    parts: list[str] = []
    since_check = 0
    chunks = _stream_chunks(client, dict(
        model=model, messages=[{"role": "user", "content": prompt, "images": [png]}],
        options=options, keep_alive="30m", stream=True))
    try:
        for chunk in chunks:
            if PROGRESS.get("cancel"):
                raise RuntimeError("Cancelled by user")
            msg = chunk["message"]
            think = getattr(msg, "thinking", None)
            if think:
                PROGRESS["think_chars"] += len(think)
            piece = getattr(msg, "content", None) or ""
            if piece:
                parts.append(piece)
                PROGRESS["chars"] += len(piece)
                since_check += len(piece)
                if since_check >= 60:
                    since_check = 0
                    text = "".join(parts)
                    if _looping(text):
                        parts = [_trim_loop(text)]
                        PROGRESS["notes"].append("Output looped (repeated lines) and was cut")
                        break
            if getattr(chunk, "done", False):
                if (getattr(chunk, "eval_count", None) or 0) >= num_predict:
                    PROGRESS["notes"].append(
                        f"Hit the output limit ({num_predict} tokens); text may be truncated")
    except RuntimeError:
        raise
    except Exception as exc:
        if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower():
            raise RuntimeError(
                f"No output from {model} within {int(timeout)} s. The machine may be running it on the CPU "
                "(check 'ollama ps'). Use a smaller model, lower CBI_VISION_DPI, or run it on a GPU.")
        raise
    finally:
        try:
            chunks.close()
        except Exception:
            pass
    return "".join(parts)


class OllamaVision:
    """Step 3: general vision model, fallback when OCR output fails the quality check. gemma works fine"""
    def __init__(self, model: Optional[str] = None):
        self.model = model or os.environ.get("CBI_VISION_MODEL")

    def extract(self, png: bytes) -> str:
        if not self.model:
            raise RuntimeError("No vision model selected. Pull one with 'ollama pull qwen3-vl:8b-instruct' "
                               "and select it in Model settings.")
        return _ollama_stream(self.model, TRANSCRIBE_PROMPT, png)


class OllamaOCR:
    """Step 2: OCR-specialised model served by Ollama (GLM-OCR or DeepSeek-OCR). Deepseek picked because of unlimited-ocr-2"""
    def __init__(self, key: str):
        self.key = key
        self.cfg = OLLAMA_OCR_ENGINES[key]

    def ocr(self, png: bytes, langs: list[str]) -> str:
        model = find_ollama_model(self.cfg["match"])
        if not model:
            raise RuntimeError(f"{self.cfg['label']} is not installed. Run 'ollama pull {self.cfg['pull']}' "
                               "and click Re-check in Model settings.")
        prompt = os.environ.get("CBI_OCR_PROMPT_" + self.key.upper()) or OCR_PROMPTS[self.cfg["match"]]
        return _ollama_stream(model, prompt, png)


# ------------------------------------------------------------------ EasyOCR as a backup
class EasyOCR:
    """Classical OCR baseline (detector plus recognizer, line level, no layout or tables)."""
    _readers: dict = {}
    _lock = threading.Lock()

    def ocr(self, png: bytes, langs: list[str]) -> str:
        try:
            import easyocr
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("EasyOCR is not installed. Run: pip install easyocr") from exc
        codes = tuple(EASYOCR["langs"] or ["en"])
        with self._lock:
            if codes not in self._readers:
                self._readers[codes] = easyocr.Reader(list(codes))
            reader = self._readers[codes]
        img = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
        return "\n".join(reader.readtext(img, detail=0, paragraph=True))


# ----------------------------------------------------------- Unlimited-OCR 2
UOCR_MODEL = os.environ.get("UOCR_MODEL", "baidu/Unlimited-OCR-2")


def set_uocr_url(url: str) -> None:
    url = (url or "").strip()
    if url:
        os.environ["UOCR_SERVER_URL"] = url
    else:
        os.environ.pop("UOCR_SERVER_URL", None)
    _cache.pop("uocr", None)


def _uocr_url() -> str:
    return os.environ.get("UOCR_SERVER_URL", "").rstrip("/")


def uocr_status() -> dict:
    if "uocr" in _cache:
        return _cache["uocr"]
    url = _uocr_url()
    if url:
        try:
            import requests
            s = requests.Session()
            s.trust_env = False
            s.get(url + "/v1/models", timeout=5).raise_for_status()
            res = {"ok": True, "backend": "server", "detail": f"SGLang server at {url}"}
        except Exception as exc:
            res = {"ok": False, "backend": "server",
                   "error": f"Unlimited-OCR server not reachable at {url} ({exc})."}
    else:
        try:
            import torch
            has_cuda = torch.cuda.is_available()
            name = torch.cuda.get_device_name(0) if has_cuda else ""
        except Exception:
            has_cuda, name = False, ""
        if has_cuda:
            res = {"ok": True, "backend": "transformers", "detail": f"Local Transformers on {name} · {UOCR_MODEL}"}
        else:
            res = {"ok": False, "backend": "none",
                   "error": ("Unlimited-OCR 2 needs an NVIDIA GPU (CUDA). This machine has none, so connect to a "
                             "GPU server: enter its URL in the OCR card.")}
    _cache["uocr"] = res
    return res


class UnlimitedOCR:
    """Baidu Unlimited-OCR 2. One page per call."""
    _lock = threading.Lock()
    _model = None
    _tok = None

    def ocr(self, png: bytes, langs: list[str]) -> str:
        st = uocr_status()
        if not st["ok"]:
            raise RuntimeError(st["error"])
        text = self._server(png) if st["backend"] == "server" else self._local(png)
        return text.replace("<PAGE>", "").strip()

    def _local(self, png: bytes) -> str:
        import torch
        from transformers import AutoModel, AutoTokenizer
        cls = UnlimitedOCR
        with cls._lock:
            if cls._model is None:
                cls._tok = AutoTokenizer.from_pretrained(UOCR_MODEL, trust_remote_code=True)
                cls._model = AutoModel.from_pretrained(
                    UOCR_MODEL, trust_remote_code=True, use_safetensors=True,
                    torch_dtype=torch.bfloat16).eval().cuda()
            with tempfile.TemporaryDirectory() as tmp:
                img = os.path.join(tmp, "page.png")
                with open(img, "wb") as f:
                    f.write(png)
                out_dir = os.path.join(tmp, "out")
                os.makedirs(out_dir, exist_ok=True)
                out = cls._model.infer(cls._tok, image_file=img, output_path=out_dir, save_results=True)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return str(out)

    def _server(self, png: bytes) -> str:
        import base64
        import requests
        b64 = base64.b64encode(png).decode()
        payload = {
            "model": "Unlimited-OCR-2",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "<PAGE><image>Multi page parsing."}]}],
            "max_tokens": 8000, "temperature": 0, "skip_special_tokens": False,
            "images_config": {"crop_mode": True}, "stream": True,
        }
        try:   # the n-gram repetition guard needs the sglang package on the client side
            from sglang.srt.sampling.custom_logit_processor import DeepseekOCRNoRepeatNGramLogitProcessor
            payload["custom_logit_processor"] = DeepseekOCRNoRepeatNGramLogitProcessor.to_str()
            payload["custom_params"] = {"ngram_size": 35, "window_size": 128, "page_token_id": 128827,
                                        "eos_token_id": 1, "max_page_tokens": 20000}
        except Exception:
            pass
        s = requests.Session()
        s.trust_env = False
        r = s.post(_uocr_url() + "/v1/chat/completions", data=json.dumps(payload),
                   headers={"Content-Type": "application/json"}, timeout=6000, stream=True)
        r.raise_for_status()
        chunks = []
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            choices = json.loads(data).get("choices") or []
            if choices:
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if delta:
                    chunks.append(delta)
        return "".join(chunks)


# ------------------------------------------------- OCR engine registry/status
def make_ocr(key: str):
    if key in OLLAMA_OCR_ENGINES:
        return OllamaOCR(key)
    if key == "easyocr":
        return EasyOCR()
    if key == "unlimited":
        return UnlimitedOCR()
    raise ValueError(f"Unknown OCR engine: {key}")


def ocr_engine_status(key: str) -> dict:
    if key in OLLAMA_OCR_ENGINES:
        cfg = OLLAMA_OCR_ENGINES[key]
        st = ollama_status()
        if not st["ok"]:
            return {"ok": False, "error": st["error"]}
        model = find_ollama_model(cfg["match"])
        if model:
            return {"ok": True, "detail": f"Model {model} installed"}
        return {"ok": False, "error": f"Not installed. Run 'ollama pull {cfg['pull']}' then click Re-check."}
    if key == "easyocr":
        if importlib.util.find_spec("easyocr") is None:
            return {"ok": False, "error": "Not installed. Run: pip install easyocr"}
        return {"ok": True, "detail": "Installed · languages: " + ", ".join(EASYOCR["langs"])
                                      + " (models download on first use)"}
    if key == "unlimited":
        return uocr_status()
    return {"ok": False, "error": "Unknown engine"}


# --------------------------------------------------------------------- Tika..... needs JAVA may cause error usually need to wait a mintue for loading in every session
def tika_env_status() -> dict:
    try:
        import tika  # noqa: F401
        pkg = True
    except ImportError:
        pkg = False
    return {"java": shutil.which("java"), "package": pkg,
            "client_only": bool(os.environ.get("TIKA_CLIENT_ONLY")),
            "jar": os.environ.get("TIKA_SERVER_JAR"),
            "endpoint": os.environ.get("TIKA_SERVER_ENDPOINT")}


def tika_parse(path: str) -> dict:
    st = tika_env_status()
    if not st["package"]:
        return {"error": "tika package not installed use (pip install tika) and make sure JAVA is available"}
    if not st["java"] and not st["client_only"]:
        return {"error": ("Java not found. Install Java 11 or newer (for example Temurin) and restart the app. "
                          "Alternatively run a Tika server yourself and set TIKA_CLIENT_ONLY=True and "
                          "TIKA_SERVER_ENDPOINT=http://localhost:9998")}
    try:
        from tika import parser
        parsed = parser.from_file(path, xmlContent=True,
                                  headers={"X-Tika-PDFOcrStrategy": "no_ocr"},
                                  requestOptions={"timeout": 600})
    except Exception as exc:
        return {"error": (f"Tika failed: {exc}. The first run downloads the Tika server jar and needs internet. "
                          "Offline: download tika-server-standard-*.jar and set TIKA_SERVER_JAR to its path.")}
    meta = {k: (", ".join(map(str, v)) if isinstance(v, list) else str(v))
            for k, v in (parsed.get("metadata") or {}).items()}
    xml = parsed.get("content") or ""
    if isinstance(xml, list):
        xml = "".join(map(str, xml))
    parts = re.split(r'<div[^>]*class="page"[^>]*>', xml)
    counts = []
    for part in parts[1:]:
        text = html.unescape(re.sub(r"<[^>]+>", "", part))
        counts.append(len("".join(text.split())))
    return {"metadata": meta, "page_chars": counts}