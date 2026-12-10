from __future__ import annotations
from typing import Optional
from .models import Quality

try:
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0
    LANGDETECT_OK = True
except ImportError:
    detect_langs = None
    LANGDETECT_OK = False


def text_stats(text: str) -> tuple[int, float, float]:
    """Return (non-space chars, printable ratio, replacement-char ratio)."""
    stripped = text.strip()
    n = len(stripped)
    if n == 0:
        return 0, 1.0, 0.0
    printable = sum(1 for c in stripped if c.isprintable() or c.isspace())
    repl = stripped.count("\ufffd")
    return n, printable / n, repl / n


def detect_language(text: str, min_chars: int = 80) -> Optional[str]:
    if detect_langs is None or len(text.strip()) < min_chars:
        return None
    try:
        best = detect_langs(text)[0]
        return best.lang if best.prob >= 0.6 else None
    except Exception:
        return None


def assess(text: str, allowed_langs: Optional[set[str]] = None) -> Quality:
    """Reading quality gate for one page of extracted text."""
    n, printable, repl = text_stats(text)
    issues: list[str] = []
    if n == 0:
        return Quality(passed=False, score=0.0, issues=["No text extracted"])
    if repl > 0.02:
        issues.append("Many replacement characters (broken encoding)")
    if printable < 0.92:
        issues.append("Low share of printable characters")
    if allowed_langs:
        lang = detect_language(text)
        if lang and lang not in allowed_langs:
            issues.append(f"Unexpected language: {lang}")
    score = max(0.0, min(1.0, printable - 5 * repl))
    return Quality(passed=not issues, score=round(score, 3), issues=issues)