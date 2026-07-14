"""Тесты проверки предмета оплаты на соответствие льготной программе."""

from __future__ import annotations

from pathlib import Path

import pytest

from doc_agent.llm import NullProvider, get_provider, reset_provider_cache
from doc_agent.subjects import (
    check_subject,
    check_subject_detailed,
    check_subject_offline,
    needs_manual_review,
)

DATASET = Path(__file__).resolve().parent.parent / "dataset"


def load_subjects() -> list[tuple[str, str]]:
    """Читает dataset/subjects_test.txt в пары `(ожидаемый_статус, предмет)`."""
    rows: list[tuple[str, str]] = []
    for line in (DATASET / "subjects_test.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        status, subject = (part.strip() for part in line.split("|", 1))
        rows.append((status, subject))
    return rows


class TestExamplesFromTask:
    """Примеры прямо из ТЗ."""

    def test_fertilisers_pass(self) -> None:
        matches, confidence, reason = check_subject("удобрения")
        assert matches is True
        assert confidence > 0.5
        assert "агрохимия" in reason

    def test_office_rent_fails(self) -> None:
        matches, confidence, reason = check_subject("аренда офиса")
        assert matches is False
        assert confidence > 0.5
        assert reason


class TestTraps:
    """Ловушки датасета, на которых ломается наивный keyword overlap."""

    def test_training_with_agri_object_still_fails(self) -> None:
        """«Техника» есть, но обучение под программу не подпадает."""
        matches, _, reason = check_subject("Обучение механизаторов работе с новой техникой")
        assert matches is False
        assert "обучение" in reason.lower()

    def test_office_cleaning_not_confused_with_harvesting(self) -> None:
        """«Уборка здания» не должна быть перепутана с «уборкой урожая»."""
        matches, _, _ = check_subject(
            "Услуги клининговой компании, уборка административного здания"
        )
        assert matches is False

    def test_legal_consulting_fails_but_agronomist_is_edge(self) -> None:
        """Слово «консультации» само по себе ничего не решает — решает объект."""
        legal = check_subject_detailed(
            "Юридическое сопровождение сделки, консультационные услуги"
        )
        agronomist = check_subject_detailed(
            "Услуги агронома-консультанта по подбору схемы удобрений"
        )
        assert legal.matches is False
        assert legal.needs_review is False
        assert agronomist.needs_review is True

    def test_office_rent_versus_equipment_rent(self) -> None:
        """Слово «аренда» само по себе ничего не решает — решает объект."""
        office = check_subject_detailed("Аренда офисного помещения, г. Краснодар")
        equipment = check_subject_detailed(
            "Аренда сельскохозяйственной техники на период уборки урожая"
        )
        assert office.matches is False
        assert office.needs_review is False
        assert equipment.needs_review is True

    def test_crop_insurance_passes(self) -> None:
        """Страхование — финансовая услуга, но объект сельхозный: это PASS."""
        matches, _, _ = check_subject("Страхование урожая от неблагоприятных погодных условий")
        assert matches is True


class TestDatasetSubjects:
    """Прогон по всем предметам из dataset/subjects_test.txt."""

    @pytest.mark.parametrize(("expected", "subject"), load_subjects())
    def test_verdict(self, expected: str, subject: str) -> None:
        verdict = check_subject_offline(subject)

        if expected == "EDGE":
            # Спорный кейс обязан уйти на ручную проверку, а не получить
            # жёсткий вердикт: именно это контролирует руководитель.
            assert verdict.needs_review is True, (
                f"EDGE-кейс получил жёсткий вердикт: {subject}"
            )
            return

        assert verdict.needs_review is False, (
            f"однозначный кейс ушёл на ручную проверку: {subject}"
        )
        assert verdict.matches is (expected == "PASS")

    def test_every_verdict_has_an_explanation(self) -> None:
        """Пользователю нужна причина, а не технический код."""
        for _, subject in load_subjects():
            _, _, reason = check_subject(subject)
            assert len(reason) > 20


class TestReviewBand:
    """Полоса ручной проверки."""

    @pytest.mark.parametrize(
        ("confidence", "expected"),
        [(0.95, False), (0.55, True), (0.40, True), (0.70, True), (0.20, False)],
    )
    def test_band(self, confidence: float, expected: bool) -> None:
        assert needs_manual_review(confidence) is expected


class TestFallback:
    """Код обязан работать без ключей — это требование ТЗ."""

    def test_offline_provider_when_no_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "gigachat")
        reset_provider_cache()

        provider = get_provider()
        assert isinstance(provider, NullProvider)
        assert provider.is_available() is False

        reset_provider_cache()

    def test_check_subject_works_without_llm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "keyword")
        reset_provider_cache()

        matches, confidence, reason = check_subject("Поставка минеральных удобрений")
        assert matches is True
        assert confidence > 0.5
        assert reason

        reset_provider_cache()
