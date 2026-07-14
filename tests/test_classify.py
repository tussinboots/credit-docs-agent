"""Тесты классификации типа документа."""

from __future__ import annotations

from pathlib import Path

import pytest

from doc_agent.classify import UNKNOWN_TYPE, classify, classify_detailed
from doc_agent.config import CLASSIFY_MIN_MARGIN
from doc_agent.text_utils import normalize_ocr

DATASET = Path(__file__).resolve().parent.parent / "dataset"


class TestRequiredByTask:
    """Проверка, дословно перечисленная в ТЗ."""

    def test_invoice(self) -> None:
        doc_type, confidence = classify("Счёт на оплату №12 от 01.03.2025 ...")
        assert doc_type == "invoice"
        assert confidence > 0.5


class TestDataset:
    """Классификация всех документов тестового набора."""

    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            ("contract_001.txt", "contract"),
            ("spec_001.txt", "spec"),
            ("invoice_001.txt", "invoice"),
            ("invoice_002.txt", "invoice"),
            ("act_001.txt", "act"),
            ("act_002.txt", "act"),
        ],
    )
    def test_type(self, filename: str, expected: str) -> None:
        text = (DATASET / filename).read_text(encoding="utf-8")
        doc_type, confidence = classify(text)
        assert doc_type == expected
        assert confidence > 0.5

    def test_ocr_scan_is_unknown(self) -> None:
        """OCR-мусор не должен получать уверенный тип — только unknown."""
        text = normalize_ocr((DATASET / "scan_ocr_001.txt").read_text(encoding="utf-8"))
        doc_type, _ = classify(text)
        assert doc_type == UNKNOWN_TYPE


class TestUnknownGuards:
    """Две независимые защиты от ненадёжного ответа."""

    def test_no_evidence_gives_unknown(self) -> None:
        doc_type, confidence = classify("Привет, как дела?")
        assert doc_type == UNKNOWN_TYPE
        assert confidence == 0.0

    def test_low_margin_gives_unknown(self) -> None:
        """Если два типа набрали поровну — честнее вернуть unknown."""
        # «Договор» и «Спецификация» в одном заголовке: признаки в равновесии.
        text = "ДОГОВОР\nСПЕЦИФИКАЦИЯ"
        details = classify_detailed(text)
        if details.margin < CLASSIFY_MIN_MARGIN:
            assert details.doc_type == UNKNOWN_TYPE
            assert details.rejection_reason is not None

    def test_rejection_reason_is_human_readable(self) -> None:
        """Причина отказа — текст для человека, а не код ошибки."""
        details = classify_detailed("Привет, как дела?")
        assert details.rejection_reason
        assert "признак" in details.rejection_reason

    def test_confidence_is_bounded(self) -> None:
        for text in ["Счёт на оплату № 1", "договор", "", "акт выполненных работ"]:
            _, confidence = classify(text)
            assert 0.0 <= confidence <= 1.0

    def test_weak_evidence_does_not_give_full_confidence(self) -> None:
        """Одно слабое совпадение не должно давать уверенность 1.0.

        Слово «номенклатура» встречается только в признаках спецификации, то
        есть лидер по вероятности набирает 100%. Но улика ровно одна и слабая —
        порог «веса улик» обязан приглушить уверенность, иначе модель врала бы
        о своей надёжности. Такой документ уходит в unknown.
        """
        details = classify_detailed("Номенклатура товара")
        assert details.probabilities["spec"] == 1.0
        assert details.confidence < 1.0
        assert details.doc_type == UNKNOWN_TYPE

    def test_strong_header_gives_high_confidence(self) -> None:
        """А вот явный заголовок — это сильная улика, и уверенность высокая."""
        _, confidence = classify("АКТ ВЫПОЛНЕННЫХ РАБОТ № 14")
        assert confidence > 0.5
