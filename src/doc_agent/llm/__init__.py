"""Слой доступа к LLM.

Провайдер абстрагирован намеренно. В ТЗ рекомендован `langchain-openai`, но для
банковского контура это неприменимо: в документах — реквизиты и персональные
данные контрагентов, а значит действуют требования 152-ФЗ к локализации
обработки; плюс сам API OpenAI недоступен из РФ без обходных путей. Поэтому
провайдером по умолчанию выбран GigaChat, а LangChain используется ровно по
своему назначению — как единый интерфейс, позволяющий сменить модель одной
строкой.

Fallback обязателен по ТЗ: без ключа код должен запускаться локально. Здесь он
не «затычка», а полноценный офлайн-путь на правилах, который и даёт основные
результаты в RESULTS.md.
"""

from __future__ import annotations

import os
from functools import lru_cache

from ..config import DEFAULT_LLM_PROVIDER
from .base import LLMProvider, NullProvider

_PROVIDER_ENV = "LLM_PROVIDER"


@lru_cache(maxsize=1)
def get_provider() -> LLMProvider:
    """Возвращает активный LLM-провайдер.

    Порядок разрешения:

    1. Переменная окружения `LLM_PROVIDER` (`gigachat` | `keyword`).
    2. Значение `DEFAULT_LLM_PROVIDER` из конфига.
    3. Если провайдер недоступен (нет ключа, нет библиотеки, нет сети) —
       молча возвращается `NullProvider`, и вызывающий код уходит в офлайн-логику.

    Именно поэтому проект запускается «из коробки» без каких-либо ключей.
    """
    requested = os.getenv(_PROVIDER_ENV, DEFAULT_LLM_PROVIDER).strip().lower()

    if requested in {"keyword", "none", "offline"}:
        return NullProvider()

    if requested == "gigachat":
        from .gigachat_provider import GigaChatProvider

        provider = GigaChatProvider()
        if provider.is_available():
            return provider
        return NullProvider(reason=provider.unavailable_reason)

    return NullProvider(reason=f"неизвестный провайдер: {requested!r}")


def reset_provider_cache() -> None:
    """Сбрасывает кэш провайдера (нужно в тестах при подмене окружения)."""
    get_provider.cache_clear()


__all__ = ["LLMProvider", "NullProvider", "get_provider", "reset_provider_cache"]
