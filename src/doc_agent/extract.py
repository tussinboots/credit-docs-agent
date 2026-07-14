"""Извлечение структурированных полей из текста документа.

Публичная точка входа — `extract(text) -> dict` с полями из ТЗ:
`amount`, `date`, `inn`, `contractor`, `subject`. Поля, которые не удалось
найти, равны None.

Дополнительно доступен `extract_detailed`, который возвращает те же поля плюс
пофилдовые уверенности и служебные даты (срок оплаты, срок поставки). Именно
он используется пайплайном, потому что бизнес-требование ТЗ — «модель выдаёт не
только результат, но и степень уверенности».
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .amounts import extract_amount
from .dates import extract_date, extract_dates
from .entities import extract_contractor, extract_inn, extract_subject
from .text_utils import normalize_ocr

#: Поля, которые обязана вернуть функция extract по ТЗ.
REQUIRED_FIELDS: tuple[str, ...] = ("amount", "date", "inn", "contractor", "subject")


@dataclass
class ExtractionResult:
    """Извлечённые поля вместе с пофилдовой уверенностью."""

    amount: float | None = None
    date: str | None = None
    inn: str | None = None
    contractor: str | None = None
    subject: str | None = None

    payment_due: str | None = None
    delivery_due: str | None = None

    confidences: dict[str, float] = field(default_factory=dict)
    ocr_normalised: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Полный словарь со всеми полями и уверенностями."""
        return asdict(self)

    def to_required_dict(self) -> dict[str, Any]:
        """Только те поля, которые требует ТЗ от функции extract."""
        return {name: getattr(self, name) for name in REQUIRED_FIELDS}

    @property
    def overall_confidence(self) -> float:
        """Минимальная уверенность среди заполненных полей.

        Берётся именно минимум, а не среднее: пакет документов настолько
        надёжен, насколько надёжно его самое слабое звено. Усреднение
        замаскировало бы одно катастрофически плохо извлечённое поле.
        """
        values = [
            self.confidences[name]
            for name in REQUIRED_FIELDS
            if getattr(self, name) is not None and name in self.confidences
        ]
        return min(values) if values else 0.0


def looks_like_ocr(text: str) -> bool:
    """Эвристика: похоже ли, что текст пришёл из OCR и содержит искажения.

    Признак — латинские буквы, вкраплённые в кириллические слова. В нормальном
    русском документе такого не бывает (кроме отдельных брендов, поэтому порог
    ставится не на единичное вхождение).

    >>> looks_like_ocr('Cyммa: l 25O OOO pyб')
    True
    >>> looks_like_ocr('Сумма: 1 250 000 руб')
    False
    """
    suspicious = 0
    for token in text.split():
        has_cyrillic = any("а" <= char.lower() <= "я" for char in token)
        has_latin = any("a" <= char.lower() <= "z" for char in token)
        if has_cyrillic and has_latin:
            suspicious += 1

    return suspicious >= 2


def extract_detailed(text: str, normalise_ocr: bool = True) -> ExtractionResult:
    """Извлекает все поля с уверенностями.

    Если текст похож на OCR-выхлоп, он предварительно нормализуется
    (гомоглифы `O`->`0`, `l`->`1`), а уверенность по всем полям снижается:
    восстановленный текст — это гипотеза, а не факт, и такой документ должен
    уйти на ручную проверку.
    """
    was_ocr = normalise_ocr and looks_like_ocr(text)
    working_text = normalize_ocr(text) if was_ocr else text

    amount, amount_confidence = extract_amount(working_text)
    date_value, date_confidence = extract_date(working_text)
    inn, inn_confidence = extract_inn(working_text)
    contractor, contractor_confidence = extract_contractor(working_text)
    subject, subject_confidence = extract_subject(working_text)

    all_dates = extract_dates(working_text)

    #: Штраф за OCR: даже безупречно разобранный скан остаётся гипотезой.
    ocr_penalty = 0.5 if was_ocr else 1.0

    result = ExtractionResult(
        amount=amount,
        date=date_value.isoformat() if date_value else None,
        inn=inn,
        contractor=contractor,
        subject=subject,
        payment_due=(
            all_dates["payment_due"].isoformat() if all_dates["payment_due"] else None
        ),
        delivery_due=(
            all_dates["delivery_due"].isoformat() if all_dates["delivery_due"] else None
        ),
        confidences={
            "amount": round(amount_confidence * ocr_penalty, 3),
            "date": round(date_confidence * ocr_penalty, 3),
            "inn": round(inn_confidence * ocr_penalty, 3),
            "contractor": round(contractor_confidence * ocr_penalty, 3),
            "subject": round(subject_confidence * ocr_penalty, 3),
        },
        ocr_normalised=was_ocr,
    )
    return result


def extract(text: str) -> dict[str, Any]:
    """Извлекает ключевые поля из текста документа.

    Возвращает словарь с ключами `amount` (число), `date` (ISO-строка),
    `inn`, `contractor`, `subject`. Ненайденные поля — None.

    >>> extract("Сумма: 1 250 000,00 руб.")["amount"]
    1250000.0
    >>> extract("ИНН 7701234567")["inn"]
    '7701234567'
    >>> extract("без цифр")["amount"] is None
    True
    """
    return extract_detailed(text).to_required_dict()
