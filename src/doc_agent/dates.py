"""Извлечение дат.

Как и с суммами, задача не «найти дату», а «понять, какая из дат — дата
документа». В одном счёте одновременно есть: дата самого счёта, дата договора-
основания и срок оплаты. Смешивать их нельзя: специалист казначейства проверяет
именно нарушение срока, и ошибка в роли даты — это пропущенное нарушение.

Роли:
    document  — дата самого документа («Счёт № 12 от 03.03.2025»);
    payment   — срок оплаты («не позднее 10.03.2025», «Оплата до: 28/02/25»);
    delivery  — срок поставки («Срок поставки: не позднее 25.03.2025»);
    reference — дата другого документа («Основание: Договор ... от 01.03.2025»);
    signature — дата рядом с подписью;
    unknown   — роль не определена.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .config import (
    DATE_CONTEXT_WINDOW,
    DATE_POLICY,
    SLASH_DATE_AMBIGUOUS_ORDER,
    TWO_DIGIT_YEAR_PIVOT,
)
from .text_utils import normalize_for_matching, normalize_whitespace

_MONTHS: dict[str, int] = {
    "января": 1, "январь": 1,
    "февраля": 2, "февраль": 2,
    "марта": 3, "март": 3,
    "апреля": 4, "апрель": 4,
    "мая": 5, "май": 5,
    "июня": 6, "июнь": 6,
    "июля": 7, "июль": 7,
    "августа": 8, "август": 8,
    "сентября": 9, "сентябрь": 9,
    "октября": 10, "октябрь": 10,
    "ноября": 11, "ноябрь": 11,
    "декабря": 12, "декабрь": 12,
}

_DOTTED_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})\b")
_SLASHED_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_VERBAL_RE = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r")\s+(\d{4})",
    re.IGNORECASE,
)

#: Ключевые слова ролей. Проверяются в порядке убывания специфичности.
_ROLE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reference", ("основание", "к договору", "договор поставки №",
                   "договор на выполнение", "спецификация №", "дог. №")),
    ("delivery", ("срок поставки", "поставка товара", "условия поставки")),
    ("payment", ("срок оплаты", "оплата до", "оплата производится",
                 "порядок оплаты", "не позднее")),
    ("signature", ("подпись", "передан", "получен", "принят", "выполнен")),
    ("document", ("от", "дата составления", "дата:", "№")),
)


@dataclass(frozen=True)
class DateCandidate:
    """Найденная дата с ролью и признаком неоднозначности формата."""

    value: date
    role: str
    position: int
    ambiguous_format: bool


def _expand_two_digit_year(year: int) -> int:
    """Раскрывает двузначный год: 25 -> 2025, 98 -> 1998."""
    if year >= 100:
        return year
    return 2000 + year if year < TWO_DIGIT_YEAR_PIVOT else 1900 + year


def _safe_date(day: int, month: int, year: int) -> date | None:
    """Собирает дату, возвращая None при некорректных компонентах."""
    try:
        return date(_expand_two_digit_year(year), month, day)
    except ValueError:
        return None


def _parse_slashed(first: int, second: int, year: int) -> tuple[date | None, bool]:
    """Разбирает дату со слешами, разрешая неоднозначность DD/MM или MM/DD.

    Формат `03/01/25` принципиально неоднозначен. Правила:

    * первая компонента > 12 -> это точно день (`28/02/25` -> 28 февраля);
    * вторая компонента > 12 -> это точно день (`03/28/25` -> 28 марта);
    * обе <= 12 -> неоднозначно, применяем настройку из конфига и помечаем
      дату флагом `ambiguous_format`, чтобы понизить уверенность.

    В ТЗ пример `03/01/25` перечислен в одном ряду с «1 марта 2025», поэтому
    по умолчанию неоднозначный случай трактуется как MM/DD/YY.

    Возвращает `(дата, неоднозначен_ли_формат)`.
    """
    if first > 12:
        return _safe_date(first, second, year), False
    if second > 12:
        return _safe_date(second, first, year), False

    if SLASH_DATE_AMBIGUOUS_ORDER == "MDY":
        return _safe_date(second, first, year), True
    return _safe_date(first, second, year), True


def _role_for_context(context: str) -> str:
    """Определяет роль даты по тексту слева от неё."""
    lowered = normalize_for_matching(context)
    for role, keywords in _ROLE_PATTERNS:
        if any(keyword in lowered for keyword in keywords):
            return role
    return "unknown"


def _find_raw_dates(text: str) -> list[tuple[int, int, date, bool]]:
    """Находит все даты как `(начало, конец, значение, неоднозначен_ли_формат)`."""
    found: list[tuple[int, int, date, bool]] = []

    for match in _DOTTED_RE.finditer(text):
        day, month, year = (int(group) for group in match.groups())
        value = _safe_date(day, month, year)
        if value is not None:
            found.append((match.start(), match.end(), value, False))

    for match in _SLASHED_RE.finditer(text):
        first, second, year = (int(group) for group in match.groups())
        value, ambiguous = _parse_slashed(first, second, year)
        if value is not None:
            found.append((match.start(), match.end(), value, ambiguous))

    for match in _VERBAL_RE.finditer(text):
        day = int(match.group(1))
        month = _MONTHS[match.group(2).lower()]
        year = int(match.group(3))
        value = _safe_date(day, month, year)
        if value is not None:
            found.append((match.start(), match.end(), value, False))

    found.sort(key=lambda item: item[0])
    return found


def find_date_candidates(text: str) -> list[DateCandidate]:
    """Находит все даты документа и размечает их ролями.

    Окно контекста обрезается предыдущей найденной датой. Без этого в
    спецификации окно даты составления дотягивалось бы до строки «к Договору
    поставки № 47/2025 от 01.03.2025», ловило слово «Договору» и ошибочно
    помечало собственную дату документа как ссылку на другой документ.
    """
    text = normalize_whitespace(text)
    candidates: list[DateCandidate] = []
    previous_end = 0

    for start, end, value, ambiguous in _find_raw_dates(text):
        window_start = max(0, start - DATE_CONTEXT_WINDOW, previous_end)
        context = text[window_start:start]
        previous_end = end

        candidates.append(
            DateCandidate(
                value=value,
                role=_role_for_context(context),
                position=start,
                ambiguous_format=ambiguous,
            )
        )

    return candidates


def extract_dates(text: str) -> dict[str, date | None]:
    """Извлекает все значимые даты документа по ролям.

    Возвращает словарь с ключами `document`, `payment_due`, `delivery_due`.
    """
    candidates = find_date_candidates(text)

    def first_with_role(*roles: str) -> date | None:
        for candidate in candidates:
            if candidate.role in roles:
                return candidate.value
        return None

    document = first_with_role("document")
    if document is None:
        # Запасной вариант: самая ранняя дата, не являющаяся ссылкой на другой
        # документ и не сроком. В шапке документа дата часто стоит без анкера
        # («г. Краснодар      01.03.2025»).
        neutral = [
            candidate for candidate in candidates
            if candidate.role in {"unknown", "signature"}
        ]
        if neutral:
            document = neutral[0].value
        else:
            # Совсем крайний случай: берём любую дату, кроме ссылки на чужой
            # документ. Лучше вернуть дату со сниженной уверенностью, чем None.
            own = [item for item in candidates if item.role != "reference"]
            document = own[0].value if own else None

    return {
        "document": document,
        "payment_due": first_with_role("payment"),
        "delivery_due": first_with_role("delivery"),
    }


def extract_date(text: str) -> tuple[date | None, float]:
    """Извлекает основную дату документа согласно политике из конфига.

    Возвращает `(дата, уверенность)`. Уверенность понижается, если формат даты
    был неоднозначным (`03/01/25`).

    >>> extract_date("Счёт № 12 от 03.03.2025")[0].isoformat()
    '2025-03-03'
    >>> extract_date("без даты")[0]
    """
    dates = extract_dates(text)

    if DATE_POLICY == "payment_due":
        value = dates["payment_due"] or dates["document"]
    else:
        value = dates["document"]

    if value is None:
        return None, 0.0

    ambiguous = any(
        candidate.ambiguous_format and candidate.value == value
        for candidate in find_date_candidates(text)
    )
    confidence = 0.6 if ambiguous else 1.0
    return value, confidence
