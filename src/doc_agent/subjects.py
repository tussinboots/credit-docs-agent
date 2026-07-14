"""Проверка соответствия предмета оплаты льготной сельхоз-программе.

Наивный keyword overlap здесь ЛОМАЕТСЯ, и это видно прямо на тестовом наборе:

    FAIL | Обучение механизаторов работе с новой техникой

Строка содержит слово «техника», а «техника» — разрешённая категория из ТЗ.
Пересечение по словам даст ложный PASS. Симметрично:

    FAIL  | Юридическое сопровождение сделки, консультационные услуги
    EDGE  | Услуги агронома-консультанта по подбору схемы удобрений

Слово «консультации» есть в обоих, но вердикты разные. То же с «арендой»
(офиса — FAIL, сельхозтехники — EDGE) и с «уборкой» (урожая — сельхоз,
административного здания — нет).

Отсюда модель решения из ДВУХ осей:

* **Объект** — на что тратятся деньги (удобрения, семена, комбайн, урожай).
* **Действие** — что с ним делают (поставка, ремонт, аренда, обучение).

Правила:

    объект сельхоз + профильное действие      -> PASS  (высокая уверенность)
    объект не сельхоз                          -> FAIL  (высокая уверенность)
    запрещённое действие (обучение, юруслуги)  -> FAIL  даже при сельхоз-объекте
    объект сельхоз + вспомогательное действие  -> ЗОНА РУЧНОЙ ПРОВЕРКИ

Последняя строка — главное. EDGE-кейсы не должны получать жёсткий вердикт:
они обязаны попадать в полосу неуверенности и уходить человеку. Ровно этого
требует бизнес-часть ТЗ: «при низкой уверенности статус — требуется ручная
проверка», и руководитель контролирует долю таких кейсов.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import (
    SUBJECT_CONFIDENCE_EDGE,
    SUBJECT_CONFIDENCE_HIGH,
    SUBJECT_FUZZY_THRESHOLD,
    SUBJECT_MIN_TOKEN_LENGTH,
    SUBJECT_REVIEW_BAND,
)
from .llm import get_provider
from .text_utils import fuzzy_contains, normalize_for_matching, tokenize

#: Разрешённые категории сельхоз-объектов. Ключ — человекочитаемое название
#: категории, оно попадает прямо в объяснение вердикта.
AGRI_CATEGORIES: dict[str, tuple[str, ...]] = {
    "агрохимия": (
        "удобрен", "карбамид", "селитра", "аммиач", "агрохими", "кас",
        "подкормк", "минеральн",
    ),
    "средства защиты растений": (
        "гербицид", "фунгицид", "инсектицид", "пестицид", "протравител",
        "амистар", "защит",
    ),
    "семена и посадочный материал": (
        "семен", "посевн", "посадочн", "саженц", "подсолнечник", "рассад",
        "сорт",
    ),
    "сельхозтехника": (
        "трактор", "комбайн", "сеялк", "культиватор", "борон", "жатк",
        "сельхозтехник", "зерноуборочн", "механизатор",
    ),
    "топливо и ГСМ": (
        "топлив", "дизельн", "гсм", "солярк", "бензин", "смазочн",
    ),
    "запчасти": (
        "запчаст", "запасн", "деталь", "детал", "комплектующ",
    ),
    "работы на полях": (
        "внесение", "предпосевн", "обработка", "почв", "поле", "полев",
        "урожа", "уборка урожая", "посев", "вспашк", "угодь", "агроном",
    ),
    "сельхозпродукция": (
        "зерн", "пшениц", "кукуруз", "сельхозпродукц", "сельскохозяйствен",
        "сельхоз", "растен", "животноводств",
    ),
}

#: Действия, которые сами по себе допустимы для льготной программы.
CORE_ACTIONS: tuple[str, ...] = (
    "поставка", "поставк", "приобретен", "покупк", "закупк",
    "выполнение", "ремонт", "обслуживание", "техническое",
    "страхован", "внесение", "обработк",
)

#: Действия, которые ЗАПРЕЩЕНЫ независимо от объекта. Даже если в тексте есть
#: «техника» или «удобрения» — обучение и юруслуги под льготную программу
#: не подпадают.
EXCLUDED_ACTIONS: dict[str, tuple[str, ...]] = {
    "обучение и подготовка кадров": (
        "обучен", "тренинг", "семинар", "квалификац", "курс", "переподготовк",
    ),
    "юридические и консалтинговые услуги": (
        "юридическ", "юруслуг", "сопровожден", "аудит",
    ),
    "IT и маркетинг": (
        "сайт", "seo", "продвижен", "реклам", "разработка сайта", "маркетинг",
    ),
    "клининг и хозобслуживание": (
        "клининг", "уборка помещен", "уборка администрат", "уборка здани",
    ),
    "офисные расходы": (
        "офисн", "офис", "канцеляр", "мебель", "административн",
    ),
}

#: Действия, которые «сами по себе не сельхоз», но становятся спорными, если
#: применены к сельхоз-объекту. Именно они дают EDGE-кейсы.
AUXILIARY_ACTIONS: dict[str, tuple[str, ...]] = {
    "аренда": ("аренд", "лизинг", "прокат"),
    "транспорт и логистика": ("транспорт", "доставк", "перевозк", "логистик"),
    "консультационные услуги": ("консультант", "консультац", "консалтинг"),
}


@dataclass(frozen=True)
class SubjectVerdict:
    """Развёрнутый вердикт по предмету оплаты."""

    matches: bool
    confidence: float
    reason: str
    needs_review: bool
    categories: tuple[str, ...]
    provider: str


def needs_manual_review(confidence: float) -> bool:
    """Попадает ли уверенность в полосу «требуется ручная проверка»."""
    low, high = SUBJECT_REVIEW_BAND
    return low <= confidence <= high


def _match_groups(
    tokens: list[str], groups: dict[str, tuple[str, ...]], raw: str
) -> list[str]:
    """Какие группы (категории/действия) сработали на предмете.

    Сначала проверяются многословные маркеры целиком по строке («уборка
    административного здания»), затем — потокенно с нечётким сравнением,
    чтобы пережить словоформы и опечатки.
    """
    found: list[str] = []

    for group_name, keywords in groups.items():
        multiword = tuple(word for word in keywords if " " in word)
        single = tuple(word for word in keywords if " " not in word)

        if any(marker in raw for marker in multiword):
            found.append(group_name)
            continue

        if any(
            fuzzy_contains(token, single, SUBJECT_FUZZY_THRESHOLD)
            for token in tokens
        ):
            found.append(group_name)

    return found


def check_subject_detailed(subject: str, use_llm: bool = True) -> SubjectVerdict:
    """Полный вердикт по предмету оплаты.

    Если доступен LLM-провайдер — используется он, иначе автоматически
    работает офлайн-логика на правилах. Fallback обязателен по ТЗ: код должен
    запускаться без ключей.
    """
    if use_llm:
        provider = get_provider()
        llm_verdict = provider.check_subject(subject)
        if llm_verdict is not None:
            return llm_verdict

    return check_subject_offline(subject)


def check_subject_offline(subject: str) -> SubjectVerdict:
    """Офлайн-проверка предмета: две оси, без внешних API."""
    raw = normalize_for_matching(subject)
    tokens = tokenize(subject, min_length=SUBJECT_MIN_TOKEN_LENGTH)

    agri_categories = _match_groups(tokens, AGRI_CATEGORIES, raw)
    excluded = _match_groups(tokens, EXCLUDED_ACTIONS, raw)
    auxiliary = _match_groups(tokens, AUXILIARY_ACTIONS, raw)
    has_core_action = any(
        fuzzy_contains(token, CORE_ACTIONS, SUBJECT_FUZZY_THRESHOLD)
        for token in tokens
    )

    # 1. Запрещённое действие перевешивает всё. «Обучение механизаторов работе
    #    с новой техникой» содержит сельхоз-объект, но льготе не подлежит.
    if excluded:
        reason = (
            f"{_quote(subject)} относится к категории «{excluded[0]}», "
            f"которая не подпадает под льготную программу"
        )
        if agri_categories:
            reason += (
                f" (сельхоз-контекст «{agri_categories[0]}» присутствует, "
                f"но определяющим является характер услуги)"
            )
        return SubjectVerdict(
            matches=False,
            confidence=SUBJECT_CONFIDENCE_HIGH,
            reason=reason,
            needs_review=False,
            categories=tuple(excluded),
            provider="keyword",
        )

    # 2. Нет сельхоз-объекта — не о чем говорить.
    if not agri_categories:
        return SubjectVerdict(
            matches=False,
            confidence=SUBJECT_CONFIDENCE_HIGH,
            reason=(
                f"в предмете {_quote(subject)} не обнаружено объектов "
                f"сельхоз-назначения ни по одной из разрешённых категорий"
            ),
            needs_review=False,
            categories=(),
            provider="keyword",
        )

    # 3. Сельхоз-объект + вспомогательное действие -> спорно, нужен человек.
    if auxiliary and not has_core_action:
        return SubjectVerdict(
            matches=True,
            confidence=SUBJECT_CONFIDENCE_EDGE,
            reason=(
                f"объект относится к категории «{agri_categories[0]}», однако "
                f"характер операции — «{auxiliary[0]}» — является вспомогательным: "
                f"отнесение к целевому использованию требует решения человека"
            ),
            needs_review=True,
            categories=tuple(agri_categories),
            provider="keyword",
        )

    # 4. Сельхоз-объект без вспомогательных оговорок -> целевое использование.
    #    Отсутствие глагола действия НЕ делает предмет спорным: строка
    #    номенклатуры «Карбамид марки Б» — это просто товар, и он профильный.
    #    Спорным предмет делает именно вспомогательный характер операции,
    #    который обработан веткой 3 выше.
    confidence = SUBJECT_CONFIDENCE_HIGH
    return SubjectVerdict(
        matches=True,
        confidence=confidence,
        reason=(
            f"{_quote(subject)} относится к категории «{agri_categories[0]}», "
            f"которая входит в перечень целевого использования льготного кредита"
        ),
        needs_review=needs_manual_review(confidence),
        categories=tuple(agri_categories),
        provider="keyword",
    )


def _quote(subject: str) -> str:
    """Аккуратно обрезает предмет для вставки в объяснение."""
    cleaned = " ".join(subject.split())
    if len(cleaned) > 60:
        cleaned = cleaned[:57] + "..."
    return f"«{cleaned}»"


def check_subject(subject: str) -> tuple[bool, float, str]:
    """Проверяет, подпадает ли предмет оплаты под льготную программу.

    Возвращает `(соответствует, уверенность, объяснение)` — сигнатура из ТЗ.

    Уверенность в полосе `SUBJECT_REVIEW_BAND` означает, что автоматическому
    вердикту доверять нельзя и кейс должен уйти на ручную проверку. Проверить
    это можно функцией `needs_manual_review`.

    >>> matches, confidence, reason = check_subject("Поставка минеральных удобрений")
    >>> matches
    True
    >>> "агрохимия" in reason
    True
    """
    verdict = check_subject_detailed(subject)
    return verdict.matches, round(verdict.confidence, 4), verdict.reason
