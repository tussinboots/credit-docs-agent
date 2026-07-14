"""CLI для запуска пайплайна.

    python -m doc_agent.cli process   dataset/            # JSON-отчёт по пакету
    python -m doc_agent.cli extract   dataset/act_001.txt # поля одного документа
    python -m doc_agent.cli classify  dataset/spec_001.txt
    python -m doc_agent.cli subjects  dataset/subjects_test.txt
    python -m doc_agent.cli plots     dataset/ -o reports/
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from .classify import classify_detailed
from .extract import extract_detailed
from .llm import get_provider
from .pipeline import process_package
from .plots import build_all
from .subjects import check_subject_detailed

_DEFAULT_DATASET = Path("dataset")
_DEFAULT_REPORTS = Path("reports")


@click.group()
def cli() -> None:
    """AI-агент проверки целевого использования льготных кредитов."""


@cli.command()
@click.argument("dataset", type=click.Path(exists=True, path_type=Path),
                default=_DEFAULT_DATASET)
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None,
              help="Куда сохранить JSON-отчёт (по умолчанию — в stdout).")
def process(dataset: Path, output: Path | None) -> None:
    """Обработать пакет документов и выдать JSON-отчёт."""
    paths = sorted(
        path for path in dataset.glob("*.txt") if path.name != "subjects_test.txt"
    )
    if not paths:
        raise click.ClickException(f"В {dataset} не найдено документов")

    report = process_package(paths)
    payload = report.to_json()

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        click.echo(f"Отчёт сохранён: {output}")
    else:
        click.echo(payload)

    click.echo(
        f"\nСтатус пакета: {report.status} | "
        f"доля ручной проверки: {report.manual_review_share:.0%}",
        err=True,
    )


@cli.command()
@click.argument("document", type=click.Path(exists=True, path_type=Path))
def extract(document: Path) -> None:
    """Извлечь поля из одного документа."""
    result = extract_detailed(document.read_text(encoding="utf-8"))
    click.echo(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


@cli.command()
@click.argument("document", type=click.Path(exists=True, path_type=Path))
def classify(document: Path) -> None:
    """Определить тип одного документа."""
    details = classify_detailed(document.read_text(encoding="utf-8"))
    click.echo(f"Тип: {details.doc_type}")
    click.echo(f"Уверенность: {details.confidence:.3f}")
    click.echo(f"Отрыв от второго места: {details.margin:.3f}")
    click.echo(f"Очки: { {key: round(value, 1) for key, value in details.scores.items()} }")
    if details.rejection_reason:
        click.echo(f"Причина unknown: {details.rejection_reason}")


@cli.command()
@click.argument("subjects_file", type=click.Path(exists=True, path_type=Path),
                default=_DEFAULT_DATASET / "subjects_test.txt")
def subjects(subjects_file: Path) -> None:
    """Прогнать проверку предмета оплаты по тестовому файлу."""
    provider = get_provider()
    click.echo(f"Провайдер: {provider.name}\n")

    correct = 0
    total = 0

    for line in subjects_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        expected, subject = (part.strip() for part in line.split("|", 1))
        verdict = check_subject_detailed(subject)

        if verdict.needs_review:
            actual = "РУЧНАЯ ПРОВЕРКА"
        else:
            actual = "PASS" if verdict.matches else "FAIL"

        ok = (
            (expected == "EDGE" and verdict.needs_review)
            or (expected == "PASS" and actual == "PASS")
            or (expected == "FAIL" and actual == "FAIL")
        )
        correct += ok
        total += 1

        mark = click.style("✓", fg="green") if ok else click.style("✗", fg="red")
        click.echo(f"{mark} {expected:5} -> {actual:16} ({verdict.confidence:.2f})  {subject}")
        click.echo(f"       {verdict.reason}")

    click.echo(f"\nСовпало с ожиданием: {correct}/{total}")


@cli.command()
@click.argument("dataset", type=click.Path(exists=True, path_type=Path),
                default=_DEFAULT_DATASET)
@click.option("--output", "-o", type=click.Path(path_type=Path),
              default=_DEFAULT_REPORTS, help="Каталог для графиков.")
def plots(dataset: Path, output: Path) -> None:
    """Построить графики отчёта."""
    for path in build_all(dataset, output):
        click.echo(f"Сохранено: {path}")


if __name__ == "__main__":
    cli()
