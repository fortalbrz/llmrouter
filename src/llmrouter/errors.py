"""Exception hierarchy for llmrouter.

Every failure raised by the library derives from :class:`LLMError`, so callers can
write a single ``except LLMError`` and never mistake an error message for model output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from llmrouter.base import ProviderStatus


class LLMError(RuntimeError):
    """A chat backend failed to produce a response."""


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
