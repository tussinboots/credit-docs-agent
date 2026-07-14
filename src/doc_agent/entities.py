"""Извлечение реквизитов: ИНН, контрагент, предмет оплаты.

Ключевая тонкость с контрагентом: в каждом документе ДВЕ стороны, и нужна не
любая, а именно контрагент (поставщик/продавец/исполнитель) — тот, кому платят.
Заказчик («УК Русское поле») — это сам заёмщик, и подставлять его в отчёт
нельзя.

Осложняется тем, что роль стороны может стоять и до названия («Поставщик: ООО
"ТехАгро"» в счёте), и после него («ООО "ТехАгро", ИНН ..., именуемое в
дальнейшем "Поставщик"» в договоре). Поэтому роль ищется в окне по обе стороны
от названия организации.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import (
    CONTRACTOR_ROLE_WINDOW,
    SUBJECT_FROM_TABLE_CONFIDENCE,
    INN_CHECKSUM_IS_FILTER,
    INN_CHECKSUM_PENALTY,
    INN_LENGTH_INDIVIDUAL,
    INN_LENGTH_LEGAL_ENTITY,
)
from .text_utils import normalize_for_matching, normalize_whitespace

#: Организация в кавычках: ООО «ТехАгро», АО "АгроСнаб", УК «Русское поле».
_ORG_QUOTED_RE = re.compile(
    r"\b(ООО|АО|ЗАО|ПАО|ОАО|УК|НКО|КФХ)\s*[«\"„]([^»\"“]{2,60})[»\"“]"
)

#: Индивидуальный предприниматель: ИП Смирнов В.А.
_ORG_INDIVIDUAL_RE = re.compile(
    r"\b(ИП)\s+([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ]\.\s?[А-ЯЁ]\.)?)"
)

_INN_RE = re.compile(r"ИНН[/КПС\s:]*(\d{10,12})", re.IGNORECASE)

#: Роли сторон. `contractor` — тот, кому платят; `client` — сам заёмщик.
_CONTRACTOR_ROLES: tuple[str, ...] = (
    "поставщик", "продавец", "исполнитель", "подрядчик", "агент",
)
_CLIENT_ROLES: tuple[str, ...] = (
    "покупатель", "заказчик", "плательщик", "клиент",
)

#: Организации, которые не являются стороной сделки (банки в реквизитах).
_NON_PARTY_MARKERS: tuple[str, ...] = (
    "банк", "сбербанк", "россельхозбанк", "втб", "альфа",
)

#: Маркеры предмета оплаты, от самых явных к косвенным.
_SUBJECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Предмет(?:\s+оплаты)?\s*:\s*(.+)", re.IGNORECASE),
    re.compile(r"Наименование(?:\s+товара)?\s*:\s*(.+)", re.IGNORECASE),
    re.compile(r"обязуется\s+передать[^,]*?Покупателя\s+(.+?)(?:,\s*а\s+Покупатель|\.)",
               re.IGNORECASE | re.DOTALL),
)


@dataclass(frozen=True)
class Organisation:
    """Найденная организация с её ролью в сделке."""

    name: str
    role: str
    position: int


def validate_inn_checksum(inn: str) -> bool:
    """Проверяет контрольную сумму ИНН по алгоритму ФНС.

    ВАЖНО: результат используется только как сигнал уверенности, а не как
    фильтр (см. INN_CHECKSUM_IS_FILTER в config). Причина: все ИНН в тестовом
    датасете синтетические и контрольную сумму не проходят, при этом ТЗ прямо
    требует, чтобы extract("ИНН 7701234567")["inn"] вернул этот номер.
    Жёсткая валидация сломала бы обязательный тест.

    >>> validate_inn_checksum("7830002293")
    True
    >>> validate_inn_checksum("7701234567")
    False
    """
    if not inn.isdigit():
        return False

    def control_digit(digits: str, weights: tuple[int, ...]) -> int:
        total = sum(int(digit) * weight for digit, weight in zip(digits, weights))
        return total % 11 % 10

    if len(inn) == INN_LENGTH_LEGAL_ENTITY:
        weights = (2, 4, 10, 3, 5, 9, 4, 6, 8)
        return control_digit(inn[:9], weights) == int(inn[9])

    if len(inn) == INN_LENGTH_INDIVIDUAL:
        weights_11 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
        weights_12 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
        return (
            control_digit(inn[:10], weights_11) == int(inn[10])
            and control_digit(inn[:11], weights_12) == int(inn[11])
        )

    return False


def find_organisations(text: str) -> list[Organisation]:
    """Находит все организации документа и определяет их роль в сделке."""
    text = normalize_whitespace(text)
    lowered = normalize_for_matching(text)
    organisations: list[Organisation] = []

    matches: list[tuple[int, str]] = []
    for match in _ORG_QUOTED_RE.finditer(text):
        legal_form, name = match.group(1), match.group(2).strip()
        matches.append((match.start(), f"{legal_form} «{name}»"))
    for match in _ORG_INDIVIDUAL_RE.finditer(text):
        matches.append((match.start(), f"{match.group(1)} {match.group(2).strip()}"))

    parties = [
        (position, name) for position, name in matches
        if not any(marker in name.lower() for marker in _NON_PARTY_MARKERS)
    ]
    parties.sort()

    roles = _assign_roles(lowered, parties)
    for position, name in parties:
        organisations.append(
            Organisation(name=name, role=roles.get(position, "unknown"),
                         position=position)
        )

    return organisations


def _find_role_keywords(lowered: str) -> list[tuple[int, str, bool]]:
    """Все упоминания ролей: `(позиция, роль, это_ярлык)`.

    Ярлык — форма «Поставщик:» с двоеточием. Она указывает на организацию
    СПРАВА и является самой надёжной привязкой.
    """
    found: list[tuple[int, str, bool]] = []
    for role_name, keywords in (("contractor", _CONTRACTOR_ROLES),
                                ("client", _CLIENT_ROLES)):
        for keyword in keywords:
            for match in re.finditer(re.escape(keyword), lowered):
                tail = lowered[match.end():match.end() + 2]
                is_label = tail.lstrip("»\"")[:1] == ":"
                found.append((match.start(), role_name, is_label))
    return found


def _assign_roles(
    lowered: str, parties: list[tuple[int, str]]
) -> dict[int, str]:
    """Связывает ролевые слова с организациями.

    Порядок важен, потому что формы записи роли конфликтуют:

    1. Ярлыки («Поставщик: ООО "ТехАгро"») — привязка ВПЕРЁД, авторитетная.
    2. Вводные обороты («ООО "ТехАгро" ... именуемое в дальнейшем "Поставщик"»)
       — привязка НАЗАД, только для организаций без роли.

    Без приоритета ярлыков акт ломается: фраза «Исполнитель выполнил, а
    Заказчик принял» стоит ниже реквизитов, и привязка назад приписала бы роль
    исполнителя заказчику.
    """
    keywords = _find_role_keywords(lowered)
    roles: dict[int, str] = {}
    positions = [position for position, _ in parties]

    def nearest_after(anchor: int) -> int | None:
        candidates = [item for item in positions if 0 <= item - anchor <= CONTRACTOR_ROLE_WINDOW]
        return min(candidates, default=None)

    def nearest_before(anchor: int) -> int | None:
        candidates = [item for item in positions if 0 <= anchor - item <= CONTRACTOR_ROLE_WINDOW]
        return max(candidates, default=None)

    for position, role, is_label in sorted(keywords):
        if not is_label:
            continue
        target = nearest_after(position)
        if target is not None and target not in roles:
            roles[target] = role

    for position, role, is_label in sorted(keywords):
        if is_label:
            continue
        target = nearest_before(position)
        if target is not None and target not in roles:
            roles[target] = role

    return roles


def extract_contractor(text: str) -> tuple[str | None, float]:
    """Извлекает контрагента — сторону, которой платят.

    >>> extract_contractor("Поставщик: ООО «ТехАгро», ИНН 7701234567")[0]
    'ООО «ТехАгро»'
    """
    organisations = find_organisations(text)
    if not organisations:
        return None, 0.0

    contractors = [org for org in organisations if org.role == "contractor"]
    if contractors:
        # Самое частое упоминание среди контрагентов — основное название.
        names = [org.name for org in contractors]
        best = max(set(names), key=names.count)
        return best, 1.0

    # Роль не определена: берём первую организацию, но с низкой уверенностью.
    non_clients = [org for org in organisations if org.role != "client"]
    if non_clients:
        return non_clients[0].name, 0.4

    return None, 0.0


def extract_inn(text: str) -> tuple[str | None, float]:
    """Извлекает ИНН контрагента (не заёмщика).

    Стратегия: находим все ИНН, для каждого определяем, рядом с какой
    организацией он стоит, и берём тот, что принадлежит контрагенту.

    >>> extract_inn("ИНН 7701234567")[0]
    '7701234567'
    """
    text = normalize_whitespace(text)
    matches = list(_INN_RE.finditer(text))
    if not matches:
        return None, 0.0

    organisations = find_organisations(text)
    contractor_positions = [
        org.position for org in organisations if org.role == "contractor"
    ]
    client_positions = [
        org.position for org in organisations if org.role == "client"
    ]

    def owner_role(position: int) -> str:
        """К какой стороне ближе стоит этот ИНН."""
        def nearest(positions: list[int]) -> int:
            return min((abs(position - item) for item in positions), default=10**9)

        if nearest(contractor_positions) < nearest(client_positions):
            return "contractor"
        if nearest(client_positions) < nearest(contractor_positions):
            return "client"
        return "unknown"

    candidates = [
        (match.group(1), owner_role(match.start())) for match in matches
    ]

    preferred = [inn for inn, role in candidates if role == "contractor"]
    chosen = preferred[0] if preferred else candidates[0][0]

    if INN_CHECKSUM_IS_FILTER and not validate_inn_checksum(chosen):
        return None, 0.0

    confidence = 1.0
    if not validate_inn_checksum(chosen):
        confidence -= INN_CHECKSUM_PENALTY
    if not preferred:
        confidence -= INN_CHECKSUM_PENALTY

    return chosen, max(0.0, confidence)


def extract_subject(text: str) -> tuple[str | None, float]:
    """Извлекает предмет оплаты — то, за что платят.

    >>> extract_subject("Предмет: поставка семян подсолнечника")[0]
    'поставка семян подсолнечника'
    """
    text = normalize_whitespace(text)

    for pattern in _SUBJECT_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        subject = " ".join(match.group(1).split()).strip(" .,;:")
        if subject:
            return subject, 1.0

    # Запасной вариант: первая содержательная строка таблицы товаров.
    table_item = _first_table_item(text)
    if table_item:
        return table_item, SUBJECT_FROM_TABLE_CONFIDENCE

    return None, 0.0


def _first_table_item(text: str) -> str | None:
    """Достаёт наименование из первой строки псевдотаблицы (`| 1 | Товар |...`)."""
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        # Первая ячейка — номер строки, вторая — наименование.
        if cells[0].isdigit() and cells[1]:
            return cells[1]
    return None
