"""Exception hierarchy for llmrouter.

Every failure raised by the library derives from :class:`LLMError`, so callers can
write a single ``except LLMError`` and never mistake an error message for model output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyllmrouter.base import ProviderStatus


class LLMError(RuntimeError):
    """A chat backend failed to produce a response."""


class TransientLLMError(LLMError):
    """A failure that is worth retrying (connection refused, HTTP 429/5xx, server busy).

    Raised by providers; :class:`pyllmrouter.base.BaseChat` retries it with exponential backoff
    **only if no output chunk was produced yet**, so a retry can never duplicate text.
    """


class InvalidRequestError(LLMError, ValueError):
    """The caller passed an invalid argument (empty message, bad ``max_tokens``, ...)."""


class ChatBusyError(LLMError):
    """The same thread tried to start or modify a turn while one of its own turns is still open.

    Other threads simply wait for the running turn; only same-thread re-entry (which would
    deadlock) raises this error. Finish or close the open stream first.
    """


class ProviderUnavailableError(LLMError):
    """A provider cannot be used: missing SDK, missing credential, unreachable server."""


class UnknownProviderError(LLMError, ValueError):
    """A provider name did not match any known provider or alias."""


class NoProviderAvailableError(ProviderUnavailableError):
    """Auto-detection probed every provider and none is usable.

    Attributes:
        statuses: The probe result of every provider, in priority order.
    """

    def __init__(self, statuses: Sequence[ProviderStatus]) -> None:
        """Build the error message from the per-provider probe results.

        Args:
            statuses: Probe result of every provider that was checked.
        """
        self.statuses = tuple(statuses)
        lines = [f"  - {s.provider.value}: {s.detail}" for s in self.statuses]
        super().__init__("No LLM provider is available. Probe results:\n" + "\n".join(lines))
