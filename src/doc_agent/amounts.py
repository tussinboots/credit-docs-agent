"""Извлечение денежных сумм.

Главная проблема — не «найти число», а «понять, какое из чисел является итогом
платежа». В одном документе одновременно встречаются: цена за единицу, сумма без
НДС, сам НДС, итог с НДС, номер ГОСТа и площадь в гектарах.

Решение: каждому числу присваивается РОЛЬ по ключевым словам в окне слева от
него, и итогом считается число с максимальным весом роли (см. config).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import (
    AMOUNT_AMBIGUITY_PENALTY,
    AMOUNT_CONTEXT_WINDOW,
    AMOUNT_CURRENCY_WINDOW,
    AMOUNT_ROLE_CONFIDENCE,
    AMOUNT_ROLE_WEIGHTS,
    AMOUNT_WORDS_CONFIDENCE,
)
from .numerals_ru import find_amount_in_words
from .text_utils import normalize_for_matching, normalize_whitespace

#: Число с необязательными разделителями разрядов и дробной частью.
#: Первая ветка требует хотя бы одну группу разрядов («1 250 000,00»,
#: «1,250,000.00»), вторая покрывает слитную запись («500000.00»). Порядок
#: важен: без него «500000.00» разрезалось бы на «500» и «000.00».
_NUMBER_RE = re.compile(
    r"\d{1,3}(?:[ ,.]\d{3})+(?:[.,]\d{1,2})?"
    r"|\d+(?:[.,]\d{1,2})?"
)

#: Валютный маркер справа от числа. Между числом и валютой допускается
#: вставка в скобках — в договоре это расшифровка суммы прописью:
#: «1 250 000,00 (Один миллион двести пятьдесят тысяч) рублей».
_CURRENCY_RE = re.compile(
    r"^\s*(?:\([^)]*\)\s*)?(?:руб|рубл|₽|rub|р\.)",
    re.IGNORECASE,
)

#: Маркер копеек справа от числа: «00 коп.» — это не сумма, а её хвост.
_KOPECK_RE = re.compile(r"^[\s]*(?:коп|копе)", re.IGNORECASE)

#: Ключевые слова роли. Порядок КРИТИЧЕН: идём от самых специфичных сочетаний
#: к общим. Если проверить «ндс» раньше, чем «итого с ндс», то строка
#: «Итого с НДС: 1 250 000,00» будет опознана как сам налог и итог потеряется.
_ROLE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("total_without_vat", ("итого без ндс", "ст-ть без", "стоимость без ндс",
                           "всего без ндс")),
    ("total_with_vat", ("итого к оплате", "итого с ндс", "всего к оплате",
                        "итого стоимость", "итого:")),
    ("vat", ("ндс",)),
    ("total", ("итого", "всего", "на сумму", "к оплате")),
    ("value", ("общая стоимость", "стоимость", "сумма")),
)

#: Слова, при которых число заведомо не является денежной суммой.
_NON_MONETARY_MARKERS: tuple[str, ...] = (
    "гост", "бик", "р/с", "к/с", "кпп", "инн", "№", "статус",
)


@dataclass(frozen=True)
class AmountCandidate:
    """Кандидат на сумму с его ролью и весом."""

    value: float
    role: str
    weight: float
    position: int


def parse_number(raw: str) -> float | None:
    """Разбирает числовой токен, определяя роль точки и запятой.

    Неоднозначность реальная: в «1,250,000.00» запятая — разделитель разрядов,
    а в «1 250 000,00» — десятичный разделитель. Разрешается по правилу:
    последний встреченный разделитель является десятичным, если после него
    ровно 1-2 цифры и это не группа из трёх.

    >>> parse_number("1 250 000,00")
    1250000.0
    >>> parse_number("1,250,000.00")
    1250000.0
    >>> parse_number("500000.00")
    500000.0
    >>> parse_number("1 250 000")
    1250000.0
    """
    token = normalize_whitespace(raw).strip().replace(" ", "")
    if not token:
        return None

    has_comma = "," in token
    has_dot = "." in token

    if has_comma and has_dot:
        # Десятичным считается тот разделитель, который стоит правее.
        decimal_sep = "," if token.rfind(",") > token.rfind(".") else "."
        thousands_sep = "." if decimal_sep == "," else ","
        token = token.replace(thousands_sep, "").replace(decimal_sep, ".")
    elif has_comma or has_dot:
        separator = "," if has_comma else "."
        tail = token.rsplit(separator, 1)[1]
        if len(tail) == 3 and token.count(separator) >= 1 and len(token.split(separator)[0]) <= 3:
            # Группа ровно из трёх цифр -> это разделитель разрядов.
            token = token.replace(separator, "")
        else:
            token = token.replace(separator, ".")

    try:
        return float(token)
    except ValueError:
        return None


def _role_for_context(context: str) -> str:
    """Определяет роль числа по тексту слева от него."""
    lowered = normalize_for_matching(context)
    for role, keywords in _ROLE_PATTERNS:
        if any(keyword in lowered for keyword in keywords):
            return role
    return "other"


def _is_enumeration(text: str, start: int, end: int) -> bool:
    """Число является номером пункта списка («2.1.», «1.»), а не суммой.

    Признак: число стоит в начале строки и сразу за ним идёт точка.
    """
    if text[end:end + 1] != ".":
        return False
    line_start = text.rfind("\n", 0, start) + 1
    return text[line_start:start].strip() == ""


def _is_part_of_date(text: str, start: int, end: int) -> bool:
    """Число является компонентом даты («01» в «01.03.2025»).

    Признак: слева или справа вплотную стоит разделитель даты, за которым
    следует ещё одна цифра.
    """
    after = text[end:end + 2]
    if len(after) == 2 and after[0] in "./" and after[1].isdigit():
        return True
    before = text[max(0, start - 2):start]
    return len(before) == 2 and before[1] in "./" and before[0].isdigit()


def _context_before(text: str, start: int, previous_end: int) -> str:
    """Окно слева от числа, не заходящее за предыдущее число.

    Окно намеренно пересекает границы строк: в договоре слово «составляет»
    стоит строкой выше самой суммы.
    """
    window_start = max(0, start - AMOUNT_CONTEXT_WINDOW, previous_end)
    return text[window_start:start]


def find_amount_candidates(text: str) -> list[AmountCandidate]:
    """Находит все числа документа и размечает их ролями."""
    text = normalize_whitespace(text)
    candidates: list[AmountCandidate] = []
    previous_end = 0

    for match in _NUMBER_RE.finditer(text):
        raw = match.group()
        after = text[match.end():match.end() + AMOUNT_CURRENCY_WINDOW]
        context = _context_before(text, match.start(), previous_end)
        previous_end = match.end()

        if _KOPECK_RE.match(after):
            continue  # «00 коп.» — хвост предыдущей суммы, не самостоятельная сумма.

        if _is_enumeration(text, match.start(), match.end()):
            continue  # «2.1. Общая стоимость...» — номер пункта договора.

        if _is_part_of_date(text, match.start(), match.end()):
            continue  # компонент даты, а не сумма.

        lowered_context = normalize_for_matching(context)
        if any(marker in lowered_context for marker in _NON_MONETARY_MARKERS):
            continue

        has_currency = bool(_CURRENCY_RE.match(after))
        role = _role_for_context(context)

        # Число считается денежным, если рядом валюта ИЛИ контекст говорит об
        # итоге. Иначе это площадь в гектарах, номер пункта или цифра из таблицы.
        if not has_currency and role in {"other", "vat"}:
            continue

        value = parse_number(raw)
        if value is None or value <= 0:
            continue

        weight = AMOUNT_ROLE_WEIGHTS.get(role, 0.0)
        candidates.append(
            AmountCandidate(value=value, role=role, weight=weight, position=match.start())
        )

    return candidates


def extract_amount(text: str) -> tuple[float | None, float]:
    """Извлекает итоговую сумму документа.

    Возвращает `(сумма, уверенность)`. Уверенность отражает, насколько явно
    сумма помечена в тексте как итоговая:

    * найден явный «итого к оплате» -> высокая;
    * сумма выведена из числительного прописью -> средняя;
    * ничего не найдено -> 0.0.

    >>> extract_amount("Сумма: 1 250 000,00 руб.")[0]
    1250000.0
    >>> extract_amount("без цифр")[0]
    """
    candidates = find_amount_candidates(text)
    scored = [item for item in candidates if item.weight > 0]

    if scored:
        best = max(scored, key=lambda item: (item.weight, -item.position))
        confidence = AMOUNT_ROLE_CONFIDENCE.get(best.role, AMOUNT_WORDS_CONFIDENCE)

        # Документ противоречив: два равнозначных кандидата дают разные суммы.
        rivals = [
            item for item in scored
            if item.weight == best.weight and item.value != best.value
        ]
        if rivals:
            confidence -= AMOUNT_AMBIGUITY_PENALTY

        return best.value, max(0.0, round(confidence, 3))

    # Ни одно число не помечено как итог -> пробуем сумму прописью.
    in_words = find_amount_in_words(text)
    if in_words is not None:
        return in_words, AMOUNT_WORDS_CONFIDENCE

    # Последний шанс: единственное число с валютой в документе.
    with_currency = [item for item in candidates if item.value > 0]
    if len(with_currency) == 1:
        return with_currency[0].value, 0.5

    return None, 0.0
