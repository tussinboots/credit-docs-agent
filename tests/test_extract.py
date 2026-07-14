"""Тесты извлечения полей."""

from __future__ import annotations

import pytest

from doc_agent.amounts import parse_number
from doc_agent.extract import extract, extract_detailed
from doc_agent.numerals_ru import find_amount_in_words


class TestRequiredByTask:
    """Проверки, дословно перечисленные в ТЗ."""

    def test_amount_with_spaces_and_comma(self) -> None:
        assert extract("Сумма: 1 250 000,00 руб.")["amount"] == 1_250_000.0

    def test_inn(self) -> None:
        assert extract("ИНН 7701234567")["inn"] == "7701234567"

    def test_missing_amount_is_none(self) -> None:
        assert extract("без цифр")["amount"] is None


class TestAmountFormats:
    """Суммы встречаются в разных форматах — покрываем основные."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Итого: 1 250 000,00 руб.", 1_250_000.0),
            ("Итого: 1250000.00 ₽", 1_250_000.0),
            ("Всего на сумму 1,250,000.00 RUB", 1_250_000.0),
            ("Итого стоимость работ: 500000.00 ₽", 500_000.0),
            ("Итого: 1 250 000 руб. 00 коп.", 1_250_000.0),
        ],
    )
    def test_formats(self, text: str, expected: float) -> None:
        assert extract(text)["amount"] == expected

    @pytest.mark.parametrize(
        ("token", "expected"),
        [
            ("1 250 000,00", 1_250_000.0),
            ("1,250,000.00", 1_250_000.0),
            ("500000.00", 500_000.0),
            ("20833,33", 20_833.33),
        ],
    )
    def test_parse_number(self, token: str, expected: float) -> None:
        assert parse_number(token) == expected

    def test_amount_in_words_only(self) -> None:
        """Сумма существует только прописью — регулярки тут бессильны."""
        text = "Стоимость услуг составляет девятьсот тысяч рублей 00/100."
        assert extract(text)["amount"] == 900_000.0

    def test_words_ignore_non_monetary_numerals(self) -> None:
        """«В течение пяти рабочих дней» — это не сумма."""
        assert find_amount_in_words("Оплата в течение 5 (пяти) рабочих дней") is None

    def test_vat_is_not_the_total(self) -> None:
        """НДС не должен побеждать итоговую сумму."""
        text = "Итого к оплате: 1 250 000,00 руб., в т.ч. НДС 208 333,33 руб."
        assert extract(text)["amount"] == 1_250_000.0

    def test_total_with_vat_beats_total_without_vat(self) -> None:
        text = (
            "Итого без НДС:  1 041 666,67 руб.\n"
            "НДС 20%:          208 333,33 руб.\n"
            "Итого с НДС:    1 250 000,00 руб."
        )
        assert extract(text)["amount"] == 1_250_000.0

    def test_section_number_is_not_an_amount(self) -> None:
        """«2.1.» — номер пункта договора, а не сумма."""
        text = "2. СУММА ДОГОВОРА\n2.1. Общая стоимость составляет 1 250 000,00 рублей."
        assert extract(text)["amount"] == 1_250_000.0


class TestDateFormats:
    """Даты в разных форматах."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Счёт № 12 от 01.03.2025", "2025-03-01"),
            ("Акт № 14 от 1 марта 2025 г.", "2025-03-01"),
            ("Дата: 03/01/25", "2025-03-01"),
        ],
    )
    def test_formats(self, text: str, expected: str) -> None:
        assert extract(text)["date"] == expected

    def test_unambiguous_slash_date(self) -> None:
        """28 не может быть месяцем — порядок определяется однозначно."""
        assert extract("Оплата до: 28/02/25")["date"] == "2025-02-28"

    def test_ambiguous_slash_date_lowers_confidence(self) -> None:
        """Формат 03/01/25 неоднозначен — уверенность обязана просесть."""
        result = extract_detailed("Дата: 03/01/25")
        assert result.confidences["date"] < 1.0

    def test_document_date_wins_over_reference_date(self) -> None:
        """Дата договора-основания не должна подменять дату счёта."""
        text = (
            "СЧЁТ НА ОПЛАТУ № 12 от 03.03.2025\n"
            "Основание: Договор поставки № 47/2025 от 01.03.2025"
        )
        assert extract(text)["date"] == "2025-03-03"

    def test_missing_date_is_none(self) -> None:
        assert extract("без даты")["date"] is None


class TestContractorAndInn:
    """Контрагент — сторона, которой платят, а не сам заёмщик."""

    def test_contractor_from_label(self) -> None:
        text = "Поставщик: ООО «ТехАгро»\nПокупатель: УК «Русское поле»"
        assert extract(text)["contractor"] == "ООО «ТехАгро»"

    def test_contractor_from_inline_form(self) -> None:
        text = (
            "ООО «ТехАгро», ИНН 7701234567, именуемое в дальнейшем «Поставщик», "
            "и УК «Русское поле», именуемое в дальнейшем «Покупатель»"
        )
        assert extract(text)["contractor"] == "ООО «ТехАгро»"

    def test_individual_entrepreneur(self) -> None:
        text = "Исполнитель: ИП Смирнов В.А., ИНН 504712345678"
        assert extract(text)["contractor"] == "ИП Смирнов В.А."

    def test_inn_of_contractor_not_client(self) -> None:
        """Из двух ИНН нужно взять ИНН поставщика, а не покупателя."""
        text = (
            "Продавец:   ООО «ТехАгро», ИНН 7701234567\n"
            "Покупатель: УК «Русское поле», ИНН 2310198754"
        )
        assert extract(text)["inn"] == "7701234567"

    def test_twelve_digit_inn(self) -> None:
        assert extract("ИП Смирнов В.А., ИНН 504712345678")["inn"] == "504712345678"

    def test_missing_inn_is_none(self) -> None:
        assert extract("нет реквизитов")["inn"] is None


class TestSubject:
    """Предмет оплаты."""

    def test_explicit_label(self) -> None:
        text = "Предмет: поставка семян подсолнечника сорта «Командор»"
        assert extract(text)["subject"] == "поставка семян подсолнечника сорта «Командор»"

    def test_missing_subject_is_none(self) -> None:
        assert extract("1 250 000,00 руб.")["subject"] is None


class TestOcr:
    """OCR-искажения: восстановление и обязательное снижение уверенности."""

    OCR_TEXT = (
        '3АО "ТexАгро" ИНН 770l234567\n'
        "Дата: O1.O3.2O25\n"
        "Cyммa: l 25O OOO pyб\n"
    )

    def test_amount_recovered(self) -> None:
        assert extract(self.OCR_TEXT)["amount"] == 1_250_000.0

    def test_date_recovered(self) -> None:
        assert extract(self.OCR_TEXT)["date"] == "2025-03-01"

    def test_confidence_is_penalised(self) -> None:
        """Восстановленный скан — гипотеза, а не факт: уверенность обязана упасть."""
        result = extract_detailed(self.OCR_TEXT)
        assert result.ocr_normalised is True
        assert result.overall_confidence < 0.6

    def test_clean_text_is_not_treated_as_ocr(self) -> None:
        result = extract_detailed("Поставщик: ООО «ТехАгро», ИНН 7701234567")
        assert result.ocr_normalised is False
