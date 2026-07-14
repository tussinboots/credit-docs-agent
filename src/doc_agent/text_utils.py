"""Нормализация текста, в том числе восстановление OCR-искажений.

Главная сложность: OCR путает визуально похожие символы между алфавитами
(латиница/кириллица) и между буквами/цифрами. Нормализация обязана быть
контекстно-зависимой — нельзя глобально заменить `O` на `0`, иначе слово
«Основание» превратится в «0снование».
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

#: Латинские буквы, которые OCR подставляет вместо кириллических.
#: Применяется только к токенам, которые «в основном буквенные».
_LATIN_TO_CYRILLIC: dict[str, str] = {
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
}

#: Цифры/буквы, которые OCR подставляет вместо цифр.
#: Применяется только к токенам, которые «в основном цифровые».
_GLYPH_TO_DIGIT: dict[str, str] = {
    "O": "0", "o": "0", "О": "0", "о": "0",
    "l": "1", "I": "1", "|": "1", "З": "3", "З": "3",
    "S": "5", "b": "6", "B": "8",
}

#: Буквы, которые OCR подставляет вместо цифр в начале слова-организации:
#: «3АО» вместо «ЗАО». Обратное направление к _GLYPH_TO_DIGIT.
_DIGIT_TO_CYRILLIC: dict[str, str] = {"3": "З", "0": "О", "1": "І"}

#: Разделители разрядов, которые нужно схлопнуть перед разбором чисел.
_SPACE_CHARS = "\u00a0\u2007\u202f\u2009\u200a"

_TOKEN_RE = re.compile(r"[^\s]+")
_WORD_RE = re.compile(r"[а-яёa-z]+", re.IGNORECASE)


def normalize_whitespace(text: str) -> str:
    """Приводит все виды пробелов к обычному и убирает лишние.

    >>> normalize_whitespace("1\u00a0250\u00a0000")
    '1 250 000'
    """
    for char in _SPACE_CHARS:
        text = text.replace(char, " ")
    return text


def _digit_ratio(token: str) -> float:
    """Доля символов токена, которые уверенно являются цифрами."""
    if not token:
        return 0.0
    digits = sum(1 for char in token if char.isdigit())
    return digits / len(token)


def _fix_numeric_token(token: str) -> str:
    """Чинит токен, который по контексту должен быть числом."""
    return "".join(_GLYPH_TO_DIGIT.get(char, char) for char in token)


def _fix_alpha_token(token: str) -> str:
    """Чинит токен, который по контексту должен быть словом."""
    fixed = "".join(_LATIN_TO_CYRILLIC.get(char, char) for char in token)
    # «3АО» -> «ЗАО»: цифра в начале буквенного токена почти наверняка буква.
    if fixed and fixed[0] in _DIGIT_TO_CYRILLIC and len(fixed) > 1:
        rest = fixed[1:]
        if _digit_ratio(rest) == 0.0:
            fixed = _DIGIT_TO_CYRILLIC[fixed[0]] + rest
    return fixed


#: Символы, которые сами по себе не позволяют понять, буква это или цифра.
#: «OOO» может быть и «ООО» (организация), и «000» (разряд суммы).
_AMBIGUOUS_CHARS = set("OoОоlI|ЗSbB")

_PUNCTUATION = ".,:;()«»\"'№-/"

#: Токен, следующий за неоднозначным, начинается с кавычки -> перед нами
#: название организации («ООО «ТехАгро»»), а не число.
_QUOTE_CHARS = "«\"'„"

_TYPE_NUMERIC = "numeric"
_TYPE_ALPHA = "alpha"
_TYPE_AMBIGUOUS = "ambiguous"


def _classify_token(token: str) -> str:
    """Определяет, чем токен является: числом, словом или чем-то неоднозначным."""
    stripped = token.strip(_PUNCTUATION)
    if not stripped:
        return _TYPE_ALPHA

    has_real_digit = any(char.isdigit() for char in stripped)
    has_real_letter = any(
        char.isalpha() and char not in _AMBIGUOUS_CHARS for char in stripped
    )

    if has_real_digit and _digit_ratio(stripped) >= 0.5:
        return _TYPE_NUMERIC
    if not has_real_digit and not has_real_letter:
        # Только неоднозначные символы: «OOO», «l», «lOO».
        return _TYPE_AMBIGUOUS
    if has_real_digit and not has_real_letter:
        return _TYPE_NUMERIC
    return _TYPE_ALPHA


def _is_currency_token(token: str) -> bool:
    """Токен похож на обозначение валюты (уже после починки букв)."""
    word = _fix_alpha_token(token).strip(_PUNCTUATION).lower()
    return word.startswith(("руб", "коп")) or word in {"₽", "rub"}


def normalize_ocr(text: str) -> str:
    """Восстанавливает текст, испорченный OCR-подстановкой гомоглифов.

    Работает в два прохода, потому что одного взгляда на токен не хватает:
    строка ``l 25O OOO`` состоит из токенов, два из которых (``l`` и ``OOO``)
    не содержат ни одной настоящей цифры и «в одиночку» неотличимы от слов.

    1. Классификация каждого токена: число / слово / неоднозначный.
    2. Разрешение неоднозначных по соседям: если слева или справа стоит
       уверенное число (или знак валюты) — токен числовой.

    Название организации при этом не страдает: перед кавычкой («ООО «ТехАгро»»)
    неоднозначный токен остаётся словом.

    Функция идемпотентна: на чистом тексте ничего не меняет.

    >>> normalize_ocr('Cyммa: l 25O OOO pyб')
    'Сумма: 1 250 000 руб'
    >>> normalize_ocr('Основание: договор')
    'Основание: договор'
    >>> normalize_ocr('1. ООО «ТехАгро»')
    '1. ООО «ТехАгро»'
    """
    text = normalize_whitespace(text)
    matches = list(_TOKEN_RE.finditer(text))
    tokens = [match.group() for match in matches]
    types = [_classify_token(token) for token in tokens]

    for index, token_type in enumerate(types):
        if token_type is not _TYPE_AMBIGUOUS:
            continue

        previous_type = types[index - 1] if index > 0 else None
        next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
        next_type = types[index + 1] if index + 1 < len(tokens) else None

        # Название организации: «ООО «ТехАгро»» — следующий токен в кавычках.
        if next_token[:1] in _QUOTE_CHARS:
            types[index] = _TYPE_ALPHA
            continue

        neighbour_is_numeric = (
            previous_type == _TYPE_NUMERIC
            or next_type == _TYPE_NUMERIC
            or _is_currency_token(next_token)
        )
        types[index] = _TYPE_NUMERIC if neighbour_is_numeric else _TYPE_ALPHA

    result: list[str] = []
    position = 0
    for match, token, token_type in zip(matches, tokens, types):
        result.append(text[position:match.start()])
        position = match.end()
        if token_type == _TYPE_NUMERIC:
            result.append(_fix_numeric_token(token))
        else:
            result.append(_fix_alpha_token(token))

    result.append(text[position:])
    return "".join(result)


def normalize_for_matching(text: str) -> str:
    """Приводит текст к форме для сравнения: lower, ё->е, без диакритики."""
    text = unicodedata.normalize("NFKC", text)
    text = normalize_whitespace(text).lower().replace("ё", "е")
    return text


def tokenize(text: str, min_length: int = 1) -> list[str]:
    """Разбивает текст на слова-токены в нижнем регистре.

    >>> tokenize("Поставка минеральных удобрений", min_length=4)
    ['поставка', 'минеральных', 'удобрений']
    """
    normalized = normalize_for_matching(text)
    return [word for word in _WORD_RE.findall(normalized) if len(word) >= min_length]


def fuzzy_contains(token: str, candidates: tuple[str, ...], threshold: float) -> bool:
    """Есть ли среди `candidates` элемент, похожий на `token`.

    Сначала дешёвая проверка на префикс (покрывает словоформы:
    «удобрен» + «ия»/«ий»/«иями»), затем — нечёткое сравнение (покрывает
    опечатки и OCR-мусор).
    """
    for candidate in candidates:
        if token.startswith(candidate) or candidate.startswith(token):
            return True
        if SequenceMatcher(None, token, candidate).ratio() >= threshold:
            return True
    return False
