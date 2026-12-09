import re

LEADING_STOPWORDS = {
    "fr": {"le", "la", "les", "l", "un", "une", "des", "du", "de", "d", "au", "aux", "en"},
    "en": {"the", "a", "an", "of", "in", "on", "at", "to", "for", "with"},
}

TRAILING_STOPWORDS = {
    "fr": {"du", "de", "d", "la", "le", "les", "au", "aux", "en", "à", "a"},
    "en": {"of", "in", "on", "at", "to", "for", "with", "the", "a", "an"},
}


def clean_span(text: str, start: int, end: int, label: str, lang: str = "fr") -> dict | None:
    span_text = text[start:end]

    # 1. Supprimer les espaces et ponctuations superflues aux extrémités
    while span_text and span_text[0] in " \t\n\r.,;:!?()[]{}\"'":
        span_text = span_text[1:]
        start += 1

    while span_text and span_text[-1] in " \t\n\r.,;:!?()[]{}\"'":
        span_text = span_text[:-1]
        end -= 1

    if not span_text or start >= end:
        return None

    # 2. Nettoyer les mots outils isolés au début / à la fin (sauf pour MESURE)
    if label != "MESURE":
        lead_words = LEADING_STOPWORDS.get(lang, set())
        trail_words = TRAILING_STOPWORDS.get(lang, set())

        # Début
        parts = span_text.split()
        while len(parts) > 1 and parts[0].lower().strip("'") in lead_words:
            removed = parts.pop(0)
            idx = span_text.find(removed)
            if idx != -1:
                advance = idx + len(removed)
                start += advance
                span_text = span_text[advance:].lstrip()
                start = text.find(span_text, max(0, start - 5))
                if start == -1:
                    return None
                end = start + len(span_text)

        # Fin
        parts = span_text.split()
        while len(parts) > 1 and parts[-1].lower().strip("'") in trail_words:
            removed = parts.pop(-1)
            idx = span_text.rfind(removed)
            if idx != -1:
                span_text = span_text[:idx].rstrip()
                end = start + len(span_text)

    if not span_text:
        return None

    return {
        "entity": label,
        "text": span_text,
        "start": start,
        "end": end,
    }