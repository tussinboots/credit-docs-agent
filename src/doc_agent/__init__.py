"""AI-агент проверки целевого использования льготных кредитов.

Публичный API:

    from doc_agent import extract, classify, check_subject

    extract("Сумма: 1 250 000,00 руб.")   # -> {"amount": 1250000.0, ...}
    classify("Счёт на оплату № 12")        # -> ("invoice", 0.98)
    check_subject("удобрения")             # -> (True, 0.9, "...агрохимия...")
"""

from __future__ import annotations

from .classify import classify, classify_detailed
from .extract import extract, extract_detailed
from .pipeline import process_document, process_package
from .subjects import check_subject, check_subject_detailed, needs_manual_review

__version__ = "0.1.0"

__all__ = [
    "extract",
    "extract_detailed",
    "classify",
    "classify_detailed",
    "check_subject",
    "check_subject_detailed",
    "needs_manual_review",
    "process_document",
    "process_package",
    "__version__",
]
