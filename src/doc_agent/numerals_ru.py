"""Разбор русских числительных, записанных прописью.

Нужен потому, что в реальных счетах сумма нередко существует ТОЛЬКО прописью
(см. dataset/invoice_002.txt: «девятьсот тысяч рублей 00/100»). Регулярками
такое не берётся в принципе.

Поддерживаются словоформы разных падежей и родов, т.к. в документах встречается
и «один миллион», и «одна тысяча», и «двести пятьдесят тысяч».
"""

from __future__ import annotations

import re

from .text_utils import normalize_for_matching

#: Единицы, десятки, сотни. Ключи — основы слов, чтобы покрыть падежи.
_UNITS: dict[str, int] = {
    "ноль": 0, "нуль": 0,
    "один": 1, "одна": 1, "одного": 1, "одну": 1,
    "два": 2, "две": 2, "двух": 2,
    "три": 3, "трех": 3, "трёх": 3,
    "четыре": 4, "четырех": 4,
    "пять": 5, "пяти": 5,
    "шесть": 6, "шести": 6,
    "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8,
    "девять": 9, "девяти": 9,
    "десять": 10, "десяти": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900,
}

#: Множители. Ключи — префиксы, чтобы ловить «тысяч», «тысячи», «тысяча»,
#: «миллионов», «миллиона» и т.д.
_SCALES: tuple[tuple[str, int], ...] = (
    ("миллиард", 1_000_000_000),
    ("миллион", 1_000_000),
    ("тысяч", 1_000),
)

#: Слова-маркеры валюты, на которых разбор числительного прекращается.
_CURRENCY_STOP_WORDS: tuple[str, ...] = (
    "рубл", "руб", "коп", "копе",
)

_WORD_RE = re.compile(r"[а-я]+")


def _word_value(word: str) -> int | None:
    """Числовое значение слова-числительного или None."""
    return _UNITS.get(word)


def _scale_value(word: str) -> int | None:
    """Множитель для слова-разряда или None."""
    for prefix, multiplier in _SCALES:
        if word.startswith(prefix):
            return multiplier
    return None


def parse_numeral_words(text: str) -> float | None:
    """Преобразует числительное прописью в число.

    Возвращает None, если в тексте нет ни одного числительного.

    Алгоритм — классический аккумулятор: копим «текущую группу» до появления
    разряда (тысяча/миллион), при разряде переносим группу в итог с
    множителем.

    >>> parse_numeral_words("девятьсот тысяч рублей")
    900000.0
    >>> parse_numeral_words("Один миллион двести пятьдесят тысяч рублей")
    1250000.0
    >>> parse_numeral_words("без цифр и слов")
    """
    words = _WORD_RE.findall(normalize_for_matching(text))

    total = 0
    current = 0
    found_any = False

    for word in words:
        if any(word.startswith(stop) for stop in _CURRENCY_STOP_WORDS):
            break

        value = _word_value(word)
        if value is not None:
            current += value
            found_any = True
            continue

        multiplier = _scale_value(word)
        if multiplier is not None:
            # «миллион» без предшествующего числа означает «один миллион».
            current = current or 1
            total += current * multiplier
            current = 0
            found_any = True
            continue

        # Незначащее слово внутри числительного («и») — пропускаем,
        # любое другое — разрыв: числительное закончилось.
        if word not in {"и"} and found_any and (total or current):
            break

    if not found_any:
        return None

    return float(total + current)


def find_amount_in_words(text: str) -> float | None:
    """Ищет в тексте сумму прописью, привязанную к слову «рубл…».

    В отличие от `parse_numeral_words`, работает по всему документу: находит
    фрагменты, оканчивающиеся на «рублей/рубля/рублей 00 копеек», и разбирает
    числительное прямо перед валютой. Это отсекает ложные срабатывания вроде
    «в течение пяти рабочих дней».

    >>> find_amount_in_words("Стоимость услуг составляет девятьсот тысяч рублей 00/100.")
    900000.0
    >>> find_amount_in_words("Оплата в течение 5 (пяти) рабочих дней")
    """
    normalized = normalize_for_matching(text)
    best: float | None = None

    for match in re.finditer(r"\bрубл\w*", normalized):
        # Берём до 12 слов слева от слова «рублей» — этого хватает даже на
        # «один миллион двести пятьдесят тысяч».
        prefix = normalized[:match.start()]
        preceding_words = _WORD_RE.findall(prefix)[-12:]
        if not preceding_words:
            continue

        value = _parse_trailing_numeral(preceding_words)
        if value is not None and value > 0:
            # Берём максимум: итоговая сумма прописью почти всегда крупнейшая.
            best = value if best is None else max(best, value)

    return best


def _parse_trailing_numeral(words: list[str]) -> float | None:
    """Разбирает числительное, стоящее в самом конце списка слов."""
    # Отрезаем всё, что стоит до последнего непрерывного блока числительных.
    tail: list[str] = []
    for word in reversed(words):
        if _word_value(word) is not None or _scale_value(word) is not None:
            tail.append(word)
        elif tail:
            break

    if not tail:
        return None

    tail.reverse()
    return parse_numeral_words(" ".join(tail))
