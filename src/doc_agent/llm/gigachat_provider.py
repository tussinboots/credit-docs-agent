"""Провайдер GigaChat (Сбер) через LangChain.

Почему GigaChat, а не OpenAI из ТЗ — см. docstring пакета `llm` и README.

Ключ авторизации GigaChat — это НЕ обычный API-ключ: это base64-строка из
Client ID и Client Secret, которую нужно обменивать на access token со сроком
жизни 30 минут. Обмен и обновление токена берёт на себя библиотека, от нас
требуется только передать credentials.

Ключ кладётся в переменную окружения:

    export GIGACHAT_CREDENTIALS="<Authorization Key из личного кабинета>"

Если ключа нет, библиотека не установлена или сеть недоступна — провайдер
сообщает о недоступности, и пайплайн уходит в офлайн-логику. Падений нет.
"""

from __future__ import annotations

import logging
import os

from ..config import (
    GIGACHAT_CREDENTIALS_ENV,
    GIGACHAT_MODEL,
    GIGACHAT_SCOPE,
    GIGACHAT_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    SUBJECT_REVIEW_BAND,
)
from .base import SUBJECT_SYSTEM_PROMPT, LLMProvider, parse_llm_json

logger = logging.getLogger(__name__)


class GigaChatProvider(LLMProvider):
    """Обёртка над GigaChat с мягкой деградацией до офлайн-логики."""

    name = "gigachat"

    def __init__(self) -> None:
        self._client = None
        self.unavailable_reason: str = ""
        self._initialise()

    def _initialise(self) -> None:
        """Пытается собрать клиента, не поднимая исключений наружу."""
        credentials = os.getenv(GIGACHAT_CREDENTIALS_ENV, "").strip()
        if not credentials:
            self.unavailable_reason = (
                f"переменная окружения {GIGACHAT_CREDENTIALS_ENV} не задана"
            )
            return

        try:
            from langchain_gigachat import GigaChat
        except ImportError:
            self.unavailable_reason = (
                "пакет langchain-gigachat не установлен "
                "(pip install langchain-gigachat)"
            )
            return

        try:
            self._client = GigaChat(
                credentials=credentials,
                scope=GIGACHAT_SCOPE,
                model=GIGACHAT_MODEL,
                temperature=GIGACHAT_TEMPERATURE,
                timeout=LLM_TIMEOUT_SECONDS,
                # Сертификаты НУЦ Минцифры в тестовом окружении обычно не
                # установлены. В продакшене их ставят и флаг убирают.
                verify_ssl_certs=False,
            )
        except Exception as error:  # noqa: BLE001 - клиент не должен ронять пайплайн
            self.unavailable_reason = f"не удалось инициализировать GigaChat: {error}"
            self._client = None

    def is_available(self) -> bool:
        return self._client is not None

    def check_subject(self, subject: str):  # noqa: ANN201 - тип уточняется в subjects
        """Спрашивает у GigaChat вердикт по предмету оплаты.

        Возвращает None при любой проблеме — вызывающий код тогда уходит в
        офлайн-логику. Отказ LLM не должен ломать проверку документов.
        """
        from ..subjects import SubjectVerdict, needs_manual_review

        if self._client is None:
            return None

        messages = [
            ("system", SUBJECT_SYSTEM_PROMPT),
            ("human", f"Предмет: {subject}"),
        ]

        try:
            response = self._client.invoke(messages)
        except Exception as error:  # noqa: BLE001 - сеть/квоты/таймаут
            logger.warning("GigaChat недоступен (%s), откат в офлайн-логику", error)
            return None

        parsed = parse_llm_json(getattr(response, "content", "") or "")
        if parsed is None:
            logger.warning("GigaChat вернул неразбираемый ответ, откат в офлайн-логику")
            return None

        try:
            matches = bool(parsed["matches"])
            confidence = float(parsed["confidence"])
        except (KeyError, TypeError, ValueError):
            return None

        confidence = min(1.0, max(0.0, confidence))
        reason = str(parsed.get("reason", "")).strip() or "объяснение не предоставлено"

        return SubjectVerdict(
            matches=matches,
            confidence=confidence,
            reason=reason,
            needs_review=needs_manual_review(confidence),
            categories=(),
            provider=self.name,
        )


#: Экспортируем для читаемости импортов в тестах.
REVIEW_BAND = SUBJECT_REVIEW_BAND
