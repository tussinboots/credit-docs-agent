"""Классификация типа документа по содержимому.

Подход — взвешенное правиловое голосование, а не ML. Обоснование:

* обучающей выборки нет (6 документов — это не датасет для обучения);
* типы документов в бухгалтерии жёстко регламентированы, признаки известны
  заранее и не «выучиваются», а просто перечисляются;
* правила объяснимы, а по ТЗ пользователь должен видеть понятную причину
  вывода, а не «модель так решила».

Две независимые защиты от ненадёжного ответа:

1. **Порог уверенности** (`CLASSIFY_MIN_CONFIDENCE`) — «улик» мало в принципе.
   Ловит OCR-мусор, где ни один тип толком не набрал очков.
2. **Порог отрыва** (`CLASSIFY_MIN_MARGIN`) — лидер и второе место набрали
   почти поровну. Ловит гибриды вроде УПД (это одновременно и накладная,
   и счёт-фактура).

Провал любой из двух проверок -> `unknown`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import (
    CLASSIFY_EVIDENCE_SATURATION,
    CLASSIFY_HEADER_BOOST,
    CLASSIFY_HEADER_LINES,
    CLASSIFY_MIN_CONFIDENCE,
    CLASSIFY_MIN_MARGIN,
)
from .text_utils import normalize_for_matching

DOCUMENT_TYPES: tuple[str, ...] = ("contract", "spec", "invoice", "act")
UNKNOWN_TYPE = "unknown"

#: Признаки типов: (регулярное выражение, вес).
#: Вес отражает, насколько признак специфичен именно для этого типа.
#: Слово «договор» встречается во всех документах (как ссылка на основание),
#: поэтому само по себе весит мало; «договор поставки №» в заголовке — много.
_TYPE_PATTERNS: dict[str, tuple[tuple[str, float], ...]] = {
    "contract": (
        (r"\bдоговор\s+поставки\s*№", 4.0),
        (r"\bдоговор\s+на\s+выполнение", 4.0),
        (r"^\s*договор\b", 5.0),
        (r"\bзаключили\s+настоящий\s+договор", 5.0),
        (r"\bпредмет\s+договора\b", 3.0),
        (r"\bсумма\s+договора\b", 3.0),
        (r"\bименуем\w+\s+в\s+дальнейшем", 3.0),
        (r"\bподписи\s+сторон\b", 2.0),
        (r"\bнастоящ\w+\s+договор", 1.5),
        (r"\bдоговор\b", 0.5),
    ),
    "spec": (
        (r"^\s*спецификация\b", 5.0),
        (r"\bспецификация\s*№", 3.5),
        (r"\bк\s+договору\s+поставки", 3.0),
        (r"\bявляющ\w+\s+неотъемлемой\s+частью", 2.0),
        (r"\bусловия\s+поставки\b", 2.0),
        (r"\bсрок\s+поставки\b", 1.5),
        (r"\bноменклатура\b", 1.0),
    ),
    "invoice": (
        (r"\bсч[её]т\s+на\s+оплату\b", 5.0),
        (r"^\s*сч[её]т\b", 4.0),
        (r"\bсч[её]т\s*№", 3.0),
        (r"\bсрок\s+оплаты\b", 2.5),
        (r"\bоплата\s+до\b", 2.5),
        (r"\bбик\b", 2.0),
        (r"\bр/с\b|\bрасч[её]тный\s+сч[её]т", 1.5),
        (r"\bвсего\s+наименований\b", 2.0),
        (r"\bк\s+оплате\b", 1.0),
    ),
    "act": (
        (r"\bакт\s+выполненных\s+работ\b", 5.0),
        (r"\bуниверсальный\s+передаточный\s+документ\b", 5.0),
        (r"\bупд\b", 4.0),
        (r"^\s*акт\b", 4.0),
        (r"\bсч[её]т-фактура\b", 3.0),
        (r"\bтовар\s+передан\b|\bработы\s+выполнены\b", 3.0),
        (r"\bтовар\s+получен\b|\bработы\s+принят\w+", 3.0),
        (r"\bпретензий\s+по\s+качеству\b", 2.5),
        (r"\bосновани\w+\s+передачи\b", 2.5),
        (r"\bпродавец\b", 1.0),
    ),
}

_COMPILED: dict[str, tuple[tuple[re.Pattern[str], float], ...]] = {
    doc_type: tuple(
        (re.compile(pattern, re.IGNORECASE | re.MULTILINE), weight)
        for pattern, weight in patterns
    )
    for doc_type, patterns in _TYPE_PATTERNS.items()
}


@dataclass(frozen=True)
class ClassificationDetails:
    """Подробности классификации — для объяснимости и отладки порогов."""

    doc_type: str
    confidence: float
    scores: dict[str, float]
    probabilities: dict[str, float]
    margin: float
    matched: dict[str, list[str]]
    rejection_reason: str | None


def _header_of(text: str) -> str:
    """Первые строки документа — самый информативный участок."""
    lines = text.splitlines()[:CLASSIFY_HEADER_LINES]
    return "\n".join(lines)


def score_types(text: str) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Считает «вес улик» для каждого типа документа.

    Совпадение в шапке усиливается: «СЧЁТ НА ОПЛАТУ» в первой строке значит
    больше, чем слово «счёт» посреди реквизитов.
    """
    normalized = normalize_for_matching(text)
    header = normalize_for_matching(_header_of(text))

    scores: dict[str, float] = {doc_type: 0.0 for doc_type in DOCUMENT_TYPES}
    matched: dict[str, list[str]] = {doc_type: [] for doc_type in DOCUMENT_TYPES}

    for doc_type, patterns in _COMPILED.items():
        for pattern, weight in patterns:
            if not pattern.search(normalized):
                continue
            multiplier = CLASSIFY_HEADER_BOOST if pattern.search(header) else 1.0
            scores[doc_type] += weight * multiplier
            matched[doc_type].append(pattern.pattern)

    return scores, matched


def classify_detailed(text: str) -> ClassificationDetails:
    """Классифицирует документ и возвращает полную раскладку по типам."""
    scores, matched = score_types(text)
    total = sum(scores.values())

    if total <= 0:
        return ClassificationDetails(
            doc_type=UNKNOWN_TYPE,
            confidence=0.0,
            scores=scores,
            probabilities={doc_type: 0.0 for doc_type in DOCUMENT_TYPES},
            margin=0.0,
            matched=matched,
            rejection_reason="не найдено ни одного признака известного типа",
        )

    probabilities = {doc_type: score / total for doc_type, score in scores.items()}
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)

    top_type, top_probability = ranked[0]
    second_probability = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_probability - second_probability

    # Уверенность = доля лидера, приглушённая нехваткой «улик».
    # Без приглушения документ с единственным слабым совпадением получал бы
    # confidence = 1.0, что было бы враньём.
    evidence_factor = min(1.0, total / CLASSIFY_EVIDENCE_SATURATION)
    confidence = top_probability * evidence_factor

    rejection_reason: str | None = None
    if confidence < CLASSIFY_MIN_CONFIDENCE:
        rejection_reason = (
            f"уверенность {confidence:.2f} ниже порога {CLASSIFY_MIN_CONFIDENCE}"
        )
    elif margin < CLASSIFY_MIN_MARGIN:
        rejection_reason = (
            f"отрыв лидера {margin:.2f} ниже порога {CLASSIFY_MIN_MARGIN}: "
            f"типы '{ranked[0][0]}' и '{ranked[1][0]}' неразличимы"
        )

    return ClassificationDetails(
        doc_type=UNKNOWN_TYPE if rejection_reason else top_type,
        confidence=confidence,
        scores=scores,
        probabilities=probabilities,
        margin=margin,
        matched=matched,
        rejection_reason=rejection_reason,
    )


def classify(text: str) -> tuple[str, float]:
    """Определяет тип документа и уверенность в выводе.

    Возвращает `(тип, уверенность)`, где тип — один из
    `contract`, `spec`, `invoice`, `act`, `unknown`.

    `unknown` возвращается не только когда признаков нет вовсе, но и когда
    два типа набрали почти одинаково — лучше честно отправить документ на
    ручную проверку, чем выдать ненадёжный ответ.

    >>> doc_type, confidence = classify("Счёт на оплату №12 от 01.03.2025")
    >>> doc_type
    'invoice'
    >>> confidence > 0.5
    True
    """
    details = classify_detailed(text)
    return details.doc_type, round(details.confidence, 4)
