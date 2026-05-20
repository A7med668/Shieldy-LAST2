from __future__ import annotations

import re
from typing import Any

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")

# Arabic/Egyptian words that usually mean the sentence frame is Arabic,
# even when the technical topic is written in English: "اشرحلي secure storage في Android".
ARABIC_FRAME_MARKERS = [
    "اشرح", "اشرحلي", "وضح", "وضّح", "فسر", "فهمني", "قول", "قولي", "اعمل",
    "اكتب", "عاوز", "عايز", "محتاج", "ازاي", "إزاي", "ايه", "إيه", "يعني",
    "في", "عن", "حول", "بخصوص", "ده", "دي", "دا", "دول", "اللي", "ليه",
    "امتى", "فين", "ممكن", "لو سمحت", "بالعربي", "كلمني", "اتكلم",
]

ENGLISH_FRAME_MARKERS = [
    "explain", "what", "why", "how", "tell", "give", "write", "create", "make",
    "summarize", "summarise", "analyze", "analyse", "search", "find", "compare",
]


def _count_ar(text: str) -> int:
    return len(ARABIC_RE.findall(text or ""))


def _count_en(text: str) -> int:
    return len(LATIN_RE.findall(text or ""))


def explicit_language(text: str) -> str:
    lowered = (text or "").lower()
    if any(x in lowered for x in [
        "reply in arabic", "respond in arabic", "answer in arabic", "speak arabic",
        "in arabic", "arabic only", "بالعربي", "عربي بس", "اتكلم عربي",
        "كلمني عربي", "رد عربي", "جاوب عربي",
    ]):
        return "ar"
    if any(x in lowered for x in [
        "reply in english", "respond in english", "answer in english", "speak english",
        "in english", "english only", "بالانجليزي", "بالإنجليزي", "انجليزي بس",
        "إنجليزي بس", "رد انجليزي", "جاوب انجليزي",
    ]):
        return "en"
    return "unknown"


def detect_language(text: str) -> str:
    """Detect the user-facing language, not just the majority script.

    Rule of thumb for this app:
    - Any Arabic sentence frame should answer Arabic, even with English technical terms.
    - Pure English should answer English.
    """
    text = text or ""
    explicit = explicit_language(text)
    if explicit in {"ar", "en"}:
        return explicit

    ar_count = _count_ar(text)
    en_count = _count_en(text)

    if ar_count and not en_count:
        return "ar"
    if en_count and not ar_count:
        return "en"
    if ar_count and en_count:
        lowered = text.lower()
        if any(marker in lowered for marker in ARABIC_FRAME_MARKERS):
            return "ar"
        # If the first meaningful character is Arabic, the user is usually framing in Arabic.
        stripped = text.strip()
        if stripped and ARABIC_RE.match(stripped[0]):
            return "ar"
        # Prefer Arabic for mixed Arabic/English unless user explicitly asked English.
        # Technical words often dominate character count but should not flip the reply language.
        return "ar"

    return "unknown"


def choose_response_language(
    current_text: str,
    messages: list[dict[str, Any]] | None = None,
    state: dict[str, Any] | None = None,
) -> str:
    explicit = explicit_language(current_text)
    if explicit in {"ar", "en"}:
        return explicit

    current = detect_language(current_text)
    if current in {"ar", "en"}:
        return current

    state_lang = (state or {}).get("preferred_language") or (state or {}).get("language")
    if state_lang in {"ar", "en"}:
        return state_lang

    for msg in reversed(messages or []):
        if msg.get("role") == "user":
            lang = detect_language(msg.get("content") or "")
            if lang in {"ar", "en"}:
                return lang

    return "en"


def localize(lang: str, en: str, ar: str) -> str:
    return ar if lang == "ar" else en
