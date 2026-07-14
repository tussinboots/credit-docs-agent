"""Пайплайн обработки пакета документов и формирование JSON-отчёта.

Реализует сценарий TO BE из ТЗ:

1. получить набор файлов пакета;
2. классифицировать документы по типам;
3. извлечь ключевые поля;
4. проверить предмет оплаты на соответствие льготной программе;
5. провести пост-контроль — сопоставить документы между собой по сумме;
6. выдать структурированный отчёт с причинами несоответствий и статусом,
   где при низкой уверенности статус — «требуется ручная проверка».

Причины формулируются человеческим языком («Отсутствует спецификация к
договору»), а не техническими кодами — это прямое требование user story
специалиста казначейства.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .classify import classify_detailed
from .extract import ExtractionResult, extract_detailed
from .subjects import SubjectVerdict, check_subject_detailed, needs_manual_review

#: Статусы документа/пакета.
STATUS_OK = "ОК"
STATUS_ERROR = "Ошибка"
STATUS_REVIEW = "требуется ручная проверка"

#: Пакет считается комплектным, если в нём есть договор и хотя бы один
#: закрывающий или платёжный документ.
REQUIRED_TYPES: tuple[str, ...] = ("contract",)

#: Допустимое расхождение сумм между документами пакета, в рублях.
#: Ноль был бы слишком жёстким: округления НДС дают копеечные расхождения.
AMOUNT_TOLERANCE_RUB: float = 1.0

#: Порог уверенности, ниже которого документ уходит на ручную проверку.
DOCUMENT_REVIEW_THRESHOLD: float = 0.6


@dataclass
class DocumentReport:
    """Отчёт по одному документу пакета."""

    filename: str
    doc_type: str
    type_confidence: float
    fields: dict[str, Any]
    field_confidences: dict[str, float]
    subject_check: dict[str, Any] | None
    status: str
    reasons: list[str] = field(default_factory=list)
    ocr_normalised: bool = False


@dataclass
class PackageReport:
    """Отчёт по пакету документов целиком."""

    documents: list[DocumentReport]
    status: str
    reasons: list[str] = field(default_factory=list)
    manual_review_share: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Сериализует отчёт в структуру, готовую к выдаче бэкенду."""
        return {
            "status": self.status,
            "reasons": self.reasons,
            "manual_review_share": round(self.manual_review_share, 3),
            "documents": [
                {
                    "filename": document.filename,
                    "doc_type": document.doc_type,
                    "type_confidence": round(document.type_confidence, 3),
                    "status": document.status,
                    "reasons": document.reasons,
                    "ocr_normalised": document.ocr_normalised,
                    "fields": document.fields,
                    "field_confidences": document.field_confidences,
                    "subject_check": document.subject_check,
                }
                for document in self.documents
            ],
        }

    def to_json(self) -> str:
        """JSON-представление отчёта."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def _document_status(
    extraction: ExtractionResult,
    type_confidence: float,
    subject: SubjectVerdict | None,
) -> tuple[str, list[str]]:
    """Определяет статус документа и человекочитаемые причины."""
    reasons: list[str] = []

    if extraction.ocr_normalised:
        reasons.append(
            "Документ распознан как скан с OCR-искажениями: значения "
            "восстановлены автоматически и требуют визуальной сверки"
        )

    missing = [
        name for name in ("amount", "date", "inn", "contractor")
        if getattr(extraction, name) is None
    ]
    if missing:
        human = {
            "amount": "сумма", "date": "дата",
            "inn": "ИНН контрагента", "contractor": "наименование контрагента",
        }
        listed = ", ".join(human[name] for name in missing)
        reasons.append(f"Не удалось извлечь обязательные реквизиты: {listed}")

    # Статус не может быть выставлен без объяснения: специалист казначейства
    # должен видеть, ПОЧЕМУ документ ушёл на проверку, а не только факт этого.
    human_names = {
        "amount": "сумма", "date": "дата", "inn": "ИНН контрагента",
        "contractor": "наименование контрагента", "subject": "предмет оплаты",
    }
    for name, confidence in extraction.confidences.items():
        if getattr(extraction, name) is None:
            continue
        if confidence < DOCUMENT_REVIEW_THRESHOLD:
            reasons.append(
                f"Низкая уверенность в поле «{human_names[name]}» "
                f"({confidence:.2f}): значение извлечено косвенно"
            )

    if type_confidence < DOCUMENT_REVIEW_THRESHOLD:
        reasons.append(
            f"Тип документа определён неуверенно (уверенность "
            f"{type_confidence:.2f}): требуется подтверждение оператора"
        )

    if subject is not None and subject.needs_review:
        reasons.append(f"Предмет оплаты спорный: {subject.reason}")
    elif subject is not None and not subject.matches:
        reasons.append(f"Предмет оплаты не соответствует программе: {subject.reason}")

    if subject is not None and not subject.matches and not subject.needs_review:
        return STATUS_ERROR, reasons

    low_confidence = (
        extraction.overall_confidence < DOCUMENT_REVIEW_THRESHOLD
        or type_confidence < DOCUMENT_REVIEW_THRESHOLD
        or (subject is not None and subject.needs_review)
        or extraction.ocr_normalised
    )
    if low_confidence or missing:
        return STATUS_REVIEW, reasons

    return STATUS_OK, reasons


def process_document(filename: str, text: str) -> DocumentReport:
    """Обрабатывает один документ: тип, поля, предмет, статус."""
    classification = classify_detailed(text)
    extraction = extract_detailed(text)

    subject_verdict: SubjectVerdict | None = None
    if extraction.subject:
        subject_verdict = check_subject_detailed(extraction.subject)

    status, reasons = _document_status(
        extraction, classification.confidence, subject_verdict
    )

    if classification.rejection_reason:
        reasons.append(f"Классификатор: {classification.rejection_reason}")

    return DocumentReport(
        filename=filename,
        doc_type=classification.doc_type,
        type_confidence=classification.confidence,
        fields=extraction.to_required_dict()
        | {
            "payment_due": extraction.payment_due,
            "delivery_due": extraction.delivery_due,
        },
        field_confidences=extraction.confidences,
        subject_check=(
            {
                "matches": subject_verdict.matches,
                "confidence": round(subject_verdict.confidence, 3),
                "reason": subject_verdict.reason,
                "needs_review": subject_verdict.needs_review,
                "provider": subject_verdict.provider,
            }
            if subject_verdict
            else None
        ),
        status=status,
        reasons=reasons,
        ocr_normalised=extraction.ocr_normalised,
    )


def _cross_check(documents: list[DocumentReport]) -> list[str]:
    """Пост-контроль: сопоставляет документы пакета между собой.

    Реализует требование ТЗ «сопоставить данные из авансового платежа с данными
    закрывающих документов по сумме».
    """
    reasons: list[str] = []
    present_types = {document.doc_type for document in documents}

    for required in REQUIRED_TYPES:
        if required not in present_types:
            human = {"contract": "договор"}
            reasons.append(f"Отсутствует обязательный документ: {human[required]}")

    if "contract" in present_types and "spec" not in present_types:
        reasons.append("Отсутствует спецификация к договору")

    # Сверка сумм ведётся ВНУТРИ сделки, а не по всему пакету: в один пакет
    # могут попасть документы по разным контрагентам, и сравнивать сумму
    # договора с ТехАгро и акта от ИП Смирнова бессмысленно. Идентификатор
    # сделки — ИНН контрагента.
    deals: dict[str, list[tuple[str, float]]] = {}
    for document in documents:
        amount = document.fields.get("amount")
        inn = document.fields.get("inn")
        if amount is None or inn is None:
            continue
        deals.setdefault(inn, []).append((document.filename, amount))

    for inn, entries in sorted(deals.items()):
        if len(entries) < 2:
            continue
        values = [value for _, value in entries]
        spread = max(values) - min(values)
        if spread <= AMOUNT_TOLERANCE_RUB:
            continue
        details = "; ".join(
            f"{name} — {value:.2f} руб." for name, value in entries
        )
        reasons.append(
            f"Суммы документов по контрагенту с ИНН {inn} расходятся на "
            f"{spread:.2f} руб. ({details})"
        )

    return reasons


def process_package(paths: list[Path]) -> PackageReport:
    """Обрабатывает пакет документов и формирует итоговый отчёт."""
    documents = [
        process_document(path.name, path.read_text(encoding="utf-8"))
        for path in paths
    ]

    reasons = _cross_check(documents)

    review_count = sum(
        1 for document in documents if document.status == STATUS_REVIEW
    )
    error_count = sum(1 for document in documents if document.status == STATUS_ERROR)
    manual_review_share = review_count / len(documents) if documents else 0.0

    if error_count or any("Отсутствует" in reason for reason in reasons):
        status = STATUS_ERROR
    elif review_count or reasons:
        status = STATUS_REVIEW
    else:
        status = STATUS_OK

    return PackageReport(
        documents=documents,
        status=status,
        reasons=reasons,
        manual_review_share=manual_review_share,
    )


__all__ = [
    "DocumentReport",
    "PackageReport",
    "process_document",
    "process_package",
    "STATUS_OK",
    "STATUS_ERROR",
    "STATUS_REVIEW",
    "needs_manual_review",
]
