"""Русские (и смешанные) промпты → английские captions для CLAP (RoBERTa)."""

from __future__ import annotations

import re

_CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)

# Порядок важен: более специфичные шаблоны раньше.
_LEXICON: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"меланхол|тоск|печал|грустн|sad|melanchol|sorrow|heartbreak"),
     "sad melancholic emotional ballad in a minor key"),
    (re.compile(r"весел|радост|позитив|счастлив|happy|upbeat|feel-?good|cheerful"),
     "happy upbeat feel-good song in a major key"),
    (re.compile(r"энергич|тренир|спорт|workout|pump|running|gym"),
     "high energy workout track with a strong beat"),
    (re.compile(r"вечеринк|танц|клуб|party|dance|club|disco"),
     "dance party club track with loud bass"),
    (re.compile(r"чилл|эмбиент|спокой|relax|chill|ambient|lo-?fi|лоуфай"),
     "chill ambient relaxing downtempo music"),
    (re.compile(r"фокус|концентр|учёб|учеба|работ|study|focus|instrumental"),
     "instrumental focus study music without distracting vocals"),
    (re.compile(r"хип-?хоп|hip-?hop|рэп|rap|trap"),
     "rap hip-hop with rhythmic vocals and bass"),
    (re.compile(r"метал|metal"),
     "heavy metal with distorted guitars"),
    (re.compile(r"панк|punk"),
     "punk rock with fast guitars"),
    (re.compile(r"инди|indie|альтернатив"),
     "indie alternative guitar pop"),
    (re.compile(r"джаз|jazz|свинг|swing"),
     "jazz with saxophone piano and walking bass"),
    (re.compile(r"электро|edm|techno|house|synth"),
     "electronic dance music with synthesizers"),
    (re.compile(r"классик|orchestr|symphony|piano concerto"),
     "classical orchestral or solo piano music"),
    (re.compile(r"рок|rock|гитар"),
     "rock song with electric guitar and drums"),
    (re.compile(r"поп|pop"),
     "pop song with catchy vocals"),
    (re.compile(r"любов|романт|love|romantic"),
     "romantic love song"),
    (re.compile(r"ночь|вечер|night|evening"),
     "late night evening atmosphere"),
    (re.compile(r"дожд|rain"),
     "rainy mood music"),
    (re.compile(r"агресс|зл|angry|aggressive"),
     "aggressive intense music"),
)


def captions_for(prompt: str) -> list[str]:
    """Несколько английских captions; CLAP-эмбеддинги потом усредняются."""
    text = " ".join(prompt.split())
    if not text:
        return ["a music track"]
    low = text.lower()
    matched = [caption for pattern, caption in _LEXICON if pattern.search(low)]
    captions: list[str] = []
    if not _CYRILLIC.search(text):
        captions.append(f"a music recording of {text}")
        captions.append(text)
    if matched:
        joined = ", ".join(dict.fromkeys(matched))
        captions.append(f"a music track that is {joined}")
        captions.extend(matched[:3])
    elif _CYRILLIC.search(text):
        captions.append("a music track matching this mood and style")
    # стабильный порядок, без дублей
    seen: set[str] = set()
    unique: list[str] = []
    for item in captions:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique or ["a music track"]
