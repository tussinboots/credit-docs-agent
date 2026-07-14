"""Построение графиков для отчёта.

Ключевой график — `threshold_sweep`: он отвечает на прямой вопрос ТЗ «почему
выбран именно такой порог и что будет, если сделать его больше или меньше».
Ответ на такой вопрос словами неубедителен, а кривой — очевиден.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # рендер без дисплея: скрипт запускается в CI и в консоли

import matplotlib.pyplot as plt

from .classify import DOCUMENT_TYPES, UNKNOWN_TYPE, classify_detailed
from .config import CLASSIFY_MIN_MARGIN
from .extract import REQUIRED_FIELDS, extract_detailed
from .subjects import check_subject_offline

#: Ожидаемые значения полей по dataset/README.md.
EXPECTED_FIELDS: dict[str, dict[str, object]] = {
    "contract_001.txt": {"amount": 1_250_000.0, "date": "2025-03-01",
                         "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
    "invoice_001.txt": {"amount": 1_250_000.0, "date": "2025-03-03",
                        "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
    "invoice_002.txt": {"amount": 900_000.0, "date": "2025-02-15",
                        "inn": "5047123456", "contractor": "АО «АгроСнаб»"},
    "act_001.txt": {"amount": 1_250_000.0, "date": "2025-03-24",
                    "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
    "act_002.txt": {"amount": 500_000.0, "date": "2025-04-01",
                    "inn": "504712345678", "contractor": "ИП Смирнов В.А."},
    "spec_001.txt": {"amount": 1_250_000.0, "date": "2025-03-01",
                     "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
}

EXPECTED_TYPES: dict[str, str] = {
    "contract_001.txt": "contract",
    "spec_001.txt": "spec",
    "invoice_001.txt": "invoice",
    "invoice_002.txt": "invoice",
    "act_001.txt": "act",
    "act_002.txt": "act",
    "scan_ocr_001.txt": UNKNOWN_TYPE,
}

_PALETTE = {
    "ok": "#2e7d32",
    "warn": "#ef6c00",
    "bad": "#c62828",
    "neutral": "#1565c0",
    "muted": "#90a4ae",
}


def _documents(dataset: Path) -> dict[str, str]:
    """Читает документы пакета (без файла с предметами)."""
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(dataset.glob("*.txt"))
        if path.name != "subjects_test.txt"
    }


def plot_extraction_quality(dataset: Path, output: Path) -> Path:
    """Доля корректно извлечённых полей по каждому документу."""
    documents = _documents(dataset)
    fields = [name for name in REQUIRED_FIELDS if name != "subject"]

    names: list[str] = []
    correct_counts: list[int] = []
    colours: list[str] = []

    for filename, text in documents.items():
        expected = EXPECTED_FIELDS.get(filename)
        if expected is None:
            continue
        result = extract_detailed(text)
        correct = sum(
            1 for field in fields if getattr(result, field) == expected[field]
        )
        names.append(filename.replace(".txt", ""))
        correct_counts.append(correct)
        colours.append(_PALETTE["ok"] if correct == len(fields) else _PALETTE["warn"])

    figure, axes = plt.subplots(figsize=(9, 4.5))
    bars = axes.bar(names, correct_counts, color=colours)
    axes.axhline(len(fields), color=_PALETTE["muted"], linestyle="--", linewidth=1)
    axes.set_ylim(0, len(fields) + 0.6)
    axes.set_ylabel(f"Корректных полей из {len(fields)}")
    axes.set_title("Качество извлечения полей (amount, date, inn, contractor)")
    axes.bar_label(bars, padding=2)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output


def plot_classifier_confidence(dataset: Path, output: Path) -> Path:
    """Уверенность классификатора по документам, с порогом ручной проверки."""
    documents = _documents(dataset)

    names: list[str] = []
    confidences: list[float] = []
    colours: list[str] = []

    for filename, text in documents.items():
        details = classify_detailed(text)
        expected = EXPECTED_TYPES.get(filename)
        names.append(filename.replace(".txt", ""))
        confidences.append(details.confidence)
        colours.append(
            _PALETTE["ok"] if details.doc_type == expected else _PALETTE["bad"]
        )

    figure, axes = plt.subplots(figsize=(9, 4.5))
    bars = axes.barh(names, confidences, color=colours)
    axes.axvline(
        CLASSIFY_MIN_MARGIN, color=_PALETTE["muted"], linestyle="--", linewidth=1,
        label=f"порог отрыва = {CLASSIFY_MIN_MARGIN}",
    )
    axes.set_xlim(0, 1.05)
    axes.set_xlabel("Уверенность классификатора")
    axes.set_title("Уверенность по документам (зелёный — тип определён верно)")
    axes.bar_label(bars, fmt="%.2f", padding=3)
    axes.legend(loc="lower right")
    plt.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output


def plot_threshold_sweep(dataset: Path, output: Path) -> Path:
    """Как порог отрыва влияет на точность и на долю ручной проверки.

    Это ответ на вопрос ТЗ «что произойдёт, если сделать порог больше или
    меньше». Видно ровно два эффекта:

    * порог растёт -> растёт доля `unknown` (больше работы человеку);
    * порог падает -> модель начинает уверенно врать на неразличимых случаях.
    """
    documents = _documents(dataset)
    precomputed = {
        filename: classify_detailed(text) for filename, text in documents.items()
    }

    thresholds = [index / 100 for index in range(0, 61, 2)]
    accuracies: list[float] = []
    unknown_shares: list[float] = []

    for threshold in thresholds:
        correct = 0
        unknown = 0
        for filename, details in precomputed.items():
            expected = EXPECTED_TYPES[filename]

            ranked = sorted(details.probabilities.values(), reverse=True)
            margin = ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0]

            predicted = details.doc_type
            if predicted != UNKNOWN_TYPE and margin < threshold:
                predicted = UNKNOWN_TYPE

            if predicted == UNKNOWN_TYPE:
                unknown += 1
            if predicted == expected:
                correct += 1

        total = len(precomputed)
        accuracies.append(correct / total)
        unknown_shares.append(unknown / total)

    figure, axes = plt.subplots(figsize=(9, 4.8))
    axes.plot(thresholds, accuracies, marker="o", markersize=3,
              color=_PALETTE["ok"], label="Точность (совпал ожидаемый тип)")
    axes.plot(thresholds, unknown_shares, marker="s", markersize=3,
              color=_PALETTE["warn"], label="Доля unknown (ручная проверка)")
    axes.axvline(
        CLASSIFY_MIN_MARGIN, color=_PALETTE["neutral"], linestyle="--",
        linewidth=1.5, label=f"выбранный порог = {CLASSIFY_MIN_MARGIN}",
    )
    axes.set_xlabel("Порог минимального отрыва лидера от второго места")
    axes.set_ylabel("Доля")
    axes.set_ylim(-0.05, 1.08)
    axes.set_title("Подбор порога: точность против доли ручной проверки")
    axes.grid(alpha=0.25)
    axes.legend(loc="center right")
    plt.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output


def plot_subject_results(dataset: Path, output: Path) -> Path:
    """Результаты check_subject по предметам из subjects_test.txt."""
    rows: list[tuple[str, str]] = []
    for line in (dataset / "subjects_test.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        status, subject = (part.strip() for part in line.split("|", 1))
        rows.append((status, subject))

    labels: list[str] = []
    confidences: list[float] = []
    colours: list[str] = []

    for status, subject in rows:
        verdict = check_subject_offline(subject)
        short = subject if len(subject) <= 46 else subject[:43] + "..."
        labels.append(f"[{status}] {short}")
        confidences.append(verdict.confidence)

        if status == "EDGE":
            colours.append(_PALETTE["warn"] if verdict.needs_review else _PALETTE["bad"])
        else:
            expected_match = status == "PASS"
            ok = verdict.matches == expected_match and not verdict.needs_review
            colours.append(_PALETTE["ok"] if ok else _PALETTE["bad"])

    figure, axes = plt.subplots(figsize=(11, 6.5))
    low, high = 0.40, 0.70
    axes.axvspan(low, high, color=_PALETTE["warn"], alpha=0.12,
                 label="полоса ручной проверки")
    axes.barh(labels, confidences, color=colours)
    axes.set_xlim(0, 1.0)
    axes.set_xlabel("Уверенность")
    axes.set_title(
        "Проверка предмета оплаты: EDGE-кейсы обязаны попасть в полосу ручной проверки"
    )
    axes.invert_yaxis()
    axes.legend(loc="lower right")
    plt.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output


def build_all(dataset: Path, reports: Path) -> list[Path]:
    """Строит все графики и возвращает пути к ним."""
    reports.mkdir(parents=True, exist_ok=True)
    return [
        plot_extraction_quality(dataset, reports / "extraction_quality.png"),
        plot_classifier_confidence(dataset, reports / "classifier_confidence.png"),
        plot_threshold_sweep(dataset, reports / "threshold_sweep.png"),
        plot_subject_results(dataset, reports / "subject_results.png"),
    ]
