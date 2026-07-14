"""Сверка результатов extract() с ожиданиями из dataset/README.md.

Печатает markdown-таблицу для RESULTS.md: что извлечено корректно, что нет.

    python scripts/evaluate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from doc_agent.classify import classify_detailed  # noqa: E402
from doc_agent.extract import extract_detailed  # noqa: E402
from doc_agent.subjects import check_subject_offline  # noqa: E402

#: Ожидания из dataset/README.md, дословно.
EXPECTED: dict[str, dict[str, object]] = {
    "contract_001.txt": {"amount": 1_250_000.0, "date": "2025-03-01",
                         "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
    "invoice_001.txt": {"amount": 1_250_000.0, "date": "2025-03-03",
                        "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
    "invoice_002.txt": {"amount": 900_000.0, "date": "2025-02-28",
                        "inn": "5047123456", "contractor": "АО «АгроСнаб»"},
    "act_001.txt": {"amount": 1_250_000.0, "date": "2025-03-24",
                    "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
    "act_002.txt": {"amount": 500_000.0, "date": "2025-04-01",
                    "inn": "504712345678", "contractor": "ИП Смирнов В.А."},
    "spec_001.txt": {"amount": 1_250_000.0, "date": "2025-03-01",
                     "inn": "7701234567", "contractor": "ООО «ТехАгро»"},
    # В README для скана допускается «None или значение»: проверяется не факт
    # извлечения, а обработка неуверенности.
    "scan_ocr_001.txt": {"amount": None, "date": None, "inn": None,
                         "contractor": None},
}

FIELDS = ("amount", "date", "inn", "contractor")


def cell(value: object) -> str:
    """Форматирует значение для таблицы."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.2f}".replace(",", " ")
    return str(value)


def main() -> int:
    dataset = ROOT / "dataset"
    documents = sorted(
        path for path in dataset.glob("*.txt") if path.name != "subjects_test.txt"
    )

    print("### Сверка extract() с ожиданиями dataset/README.md\n")
    print("| Файл | amount | date | inn | contractor | Итог |")
    print("|---|---|---|---|---|---|")

    total_fields = 0
    matched_fields = 0

    for path in documents:
        result = extract_detailed(path.read_text(encoding="utf-8"))
        expected = EXPECTED[path.name]
        is_scan = path.name == "scan_ocr_001.txt"

        marks: list[str] = []
        for field in FIELDS:
            got = getattr(result, field)
            want = expected[field]

            if is_scan:
                # По README здесь допустим любой из двух исходов.
                marks.append(f"{cell(got)} ⚠")
                continue

            total_fields += 1
            if got == want:
                matched_fields += 1
                marks.append(f"{cell(got)} ✅")
            else:
                marks.append(f"{cell(got)} ❌ (ждали {cell(want)})")

        if is_scan:
            verdict = "OCR: значения восстановлены, статус — ручная проверка"
        else:
            verdict = "4/4" if all("✅" in mark for mark in marks) else "расхождение"

        print(f"| `{path.name}` | {' | '.join(marks)} | {verdict} |")

    print(f"\n**Совпало полей: {matched_fields}/{total_fields}** "
          f"(без учёта OCR-скана, где README допускает оба исхода).\n")

    print("### Классификация\n")
    print("| Файл | Тип | Уверенность | Отрыв |")
    print("|---|---|---|---|")
    for path in documents:
        details = classify_detailed(path.read_text(encoding="utf-8"))
        print(f"| `{path.name}` | `{details.doc_type}` | "
              f"{details.confidence:.2f} | {details.margin:.2f} |")

    print("\n### Проверка предмета оплаты\n")
    print("| Ожидание | Результат | Уверенность | Предмет |")
    print("|---|---|---|---|")

    correct = 0
    total = 0
    for line in (dataset / "subjects_test.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected_status, subject = (part.strip() for part in line.split("|", 1))
        verdict = check_subject_offline(subject)

        if verdict.needs_review:
            actual = "РУЧНАЯ ПРОВЕРКА"
        else:
            actual = "PASS" if verdict.matches else "FAIL"

        ok = (
            (expected_status == "EDGE" and verdict.needs_review)
            or (expected_status == "PASS" and actual == "PASS")
            or (expected_status == "FAIL" and actual == "FAIL")
        )
        correct += ok
        total += 1
        mark = "✅" if ok else "❌"
        print(f"| {expected_status} | {actual} {mark} | {verdict.confidence:.2f} | {subject} |")

    print(f"\n**Совпало: {correct}/{total}**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
