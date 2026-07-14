"""Интерфейс LLM-провайдера и общий промпт."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from ..subjects import SubjectVerdict

#: Системный промпт. Few-shot примеры подобраны так, чтобы задать модели ровно
#: ту же двухосевую логику, что и в офлайн-правилах: важен не только объект,
#: но и характер операции. Специально включены оба «ловушечных» случая —
#: обучение с упоминанием техники и аренда сельхозтехники.
SUBJECT_SYSTEM_PROMPT = """\
Ты — эксперт банка по проверке целевого использования льготных кредитов.
Льготные кредиты выдаются исключительно на сельскохозяйственные нужды.

Разрешённые категории: агрохимия, средства защиты растений, семена и посадочный
материал, сельхозтехника, топливо и ГСМ, запчасти, работы на полях,
сельхозпродукция, страхование урожая.

Правила вердикта:
1. Если объект расхода не относится к сельскому хозяйству — matches = false.
2. Обучение, юридические и консалтинговые услуги, IT и маркетинг, клининг,
   офисные расходы НЕ подпадают под программу, даже если в формулировке
   упоминается сельхоз-объект.
3. Если объект сельскохозяйственный, но операция вспомогательная (аренда,
   транспортировка, консультирование), вердикт спорный: верни confidence в
   диапазоне 0.4-0.7, чтобы кейс ушёл на ручную проверку.

Отвечай СТРОГО одним объектом JSON без markdown-разметки и пояснений:
{"matches": bool, "confidence": float, "reason": "краткое объяснение по-русски"}

Примеры:

Предмет: Поставка минеральных удобрений (карбамид марки Б)
{"matches": true, "confidence": 0.95, "reason": "удобрения относятся к категории «агрохимия», это целевое использование"}

Предмет: Аренда офисного помещения, г. Краснодар
{"matches": false, "confidence": 0.93, "reason": "аренда офиса не относится к сельхоз-деятельности"}

Предмет: Обучение механизаторов работе с новой техникой
{"matches": false, "confidence": 0.88, "reason": "обучение персонала не подпадает под программу, несмотря на упоминание техники"}

Предмет: Аренда сельскохозяйственной техники на период уборки урожая
{"matches": true, "confidence": 0.55, "reason": "объект сельскохозяйственный, но аренда — вспомогательная операция; требуется ручная проверка"}
"""


class LLMProvider(ABC):
    """Общий интерфейс провайдера LLM."""

    name: str = "abstract"

    @abstractmethod
    def is_available(self) -> bool:
        """Готов ли провайдер обслуживать запросы (есть ключ, библиотека, сеть)."""

    @abstractmethod
    def check_subject(self, subject: str) -> "SubjectVerdict | None":
        """Вердикт по предмету оплаты либо None, если провайдер не смог ответить.

        None — это сигнал вызывающему коду уйти в офлайн-логику. Провайдер
        НИКОГДА не поднимает исключение наружу: отказ LLM не должен ронять
        пайплайн проверки документов.
        """


class NullProvider(LLMProvider):
    """Заглушка: провайдер недоступен, работает офлайн-логика.

    Это не ошибка, а штатный режим запуска без ключей.
    """

    name = "keyword"

    def __init__(self, reason: str = "LLM отключён, используется офлайн-логика") -> None:
        self.reason = reason

    def is_available(self) -> bool:
        return False

    def check_subject(self, subject: str) -> None:
        return None


def parse_llm_json(raw: str) -> dict[str, Any] | None:
    """Разбирает JSON-ответ модели, устойчиво к markdown-обёртке.

    Модели регулярно оборачивают JSON в ```json ... ``` вопреки инструкции,
    поэтому обёртку снимаем принудительно.
    """
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        return None

    try:
        parsed = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None
    if "matches" not in parsed or "confidence" not in parsed:
        return None

    return parsed
