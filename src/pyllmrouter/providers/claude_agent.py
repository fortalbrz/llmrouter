"""Claude via the Claude Agent SDK (``claude-agent-sdk``).

Two tiers share one implementation and differ only in how the bundled Claude Code CLI
authenticates:

* :class:`ClaudeAgentTokenChat` - ``CLAUDE_CODE_OAUTH_TOKEN`` (create one with ``claude setup-token``).
* :class:`ClaudeAgentLoginChat` - the interactive ``claude`` / ``claude auth login`` session.

The SDK is used as a *plain chat* engine: every built-in tool is disabled, a single turn
is allowed and project/user settings are not loaded. ``temperature`` and ``max_tokens``
are not exposed by the Agent SDK and are ignored.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from abc import abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from pyllmrouter._util import blank_env, find_executable, getenv_first, module_available, require_module
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus, render_prompt, split_system
from pyllmrouter.bridge import iterate_async
from pyllmrouter.errors import LLMError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

logger = logging.getLogger(__name__)

TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
_CONFLICTING_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
_STATUS_TIMEOUT_S = 15


def _claude_cli() -> str | None:
    """Locate a ``claude`` executable (``CLAUDE_CLI_PATH``, ``PATH``, then the SDK-bundled one).

    Returns:
        Path to the executable, or ``None``.
    """
    found = find_executable(os.environ.get("CLAUDE_CLI_PATH"), "claude")
    if found:
        return found
    if module_available("claude_agent_sdk"):
        import claude_agent_sdk

        bundled = Path(claude_agent_sdk.__file__).parent / "_bundled"
        for name in ("claude.exe", "claude"):
            if (bundled / name).is_file():
                return str(bundled / name)
    return None


def claude_login_status() -> tuple[bool, str]:
    """Report whether the Claude CLI holds an interactive (``claude auth login``) session.

    API-key and token variables are blanked for the probe so that only the stored login
    is examined. Falls back to the credentials file when the CLI cannot be run.

    Returns:
        ``(logged_in, detail)``.
    """
    cli = _claude_cli()
    if cli:
        env = {**os.environ, **blank_env((TOKEN_ENV, *_CONFLICTING_CREDENTIALS))}
        try:
            proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell
                [cli, "auth", "status"],
                capture_output=True,
                text=True,
                timeout=_STATUS_TIMEOUT_S,
                env=env,
                check=False,
            )
            data = json.loads(proc.stdout or "{}")
            if data.get("loggedIn"):
                return True, f"logged in via {data.get('authMethod', 'claude login')} ({cli})"
            return False, "claude CLI is not logged in (run: claude auth login)"
        except (OSError, subprocess.SubprocessError, ValueError):
            logger.debug("claude auth status failed", exc_info=True)
    if (Path.home() / ".claude" / ".credentials.json").is_file():
        return True, "credentials file found at ~/.claude/.credentials.json"
    return False, "no claude CLI login found (run: claude auth login)"


class _ClaudeAgentChat(BaseChat):
    """Shared Agent-SDK chat; subclasses supply the credential environment."""

    extra: ClassVar[str] = "claude-agent"
    default_model: ClassVar[str] = ""  # empty -> the CLI's own default model
    model_env: ClassVar[tuple[str, ...]] = ("CLAUDE_AGENT_MODEL", "CLAUDE_MODEL")

    @abstractmethod
    def _credential_env(self) -> dict[str, str]:
        """Environment overrides that select this tier's credential.

        Returns:
            Variables to merge over the inherited environment.
        """

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Stream the reply through ``claude_agent_sdk.query``.

        Args:
            messages: Full message list to send.
            temperature: Ignored (not exposed by the Agent SDK).
            max_tokens: Ignored (not exposed by the Agent SDK).

        Returns:
            Iterator over text chunks.
        """
        require_module("claude_agent_sdk", self.extra)
        if temperature is not None or max_tokens is not None:
            logger.debug("%s ignores temperature/max_tokens", self.provider.value)
        system, turns = split_system(messages)
        prompt = render_prompt(turns)
        return iterate_async(lambda: self._query(prompt, system))

    async def _query(self, prompt: str, system: str) -> AsyncGenerator[str, None]:
        """Run one ``query`` and yield text deltas.

        Args:
            prompt: Rendered user prompt.
            system: System prompt ("" for none).

        Yields:
            Text chunks.

        Raises:
            LLMError: If the SDK reports an error result.
        """
        from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, TextBlock, query
        from claude_agent_sdk.types import StreamEvent

        options = ClaudeAgentOptions(
            system_prompt=system,
            tools=[],  # plain chat: no Read/Bash/Edit/...
            max_turns=1,
            setting_sources=[],  # do not load CLAUDE.md / user settings
            include_partial_messages=True,
            model=self.model or None,
            env=self._credential_env(),
        )
        streamed = False
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, StreamEvent):
                delta = message.event.get("delta") or {}
                if message.event.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                    streamed = True
                    yield delta.get("text", "")
            elif isinstance(message, AssistantMessage) and not streamed:
                for block in message.content:
                    if isinstance(block, TextBlock):
                        yield block.text
            elif isinstance(message, ResultMessage) and message.is_error:
                raise LLMError(f"Claude Agent SDK error: {message.result or message.subtype}")


class ClaudeAgentTokenChat(_ClaudeAgentChat):
    """Claude Agent SDK authenticated with ``CLAUDE_CODE_OAUTH_TOKEN`` (priority 1)."""

    provider: ClassVar[Provider] = Provider.CLAUDE_AGENT_TOKEN

    def __init__(self, model: str | None = None) -> None:
        """Create the chat, failing fast when the token is not set.

        Args:
            model: Optional Claude model alias or id; blank uses the CLI default.

        Raises:
            ProviderUnavailableError: If ``CLAUDE_CODE_OAUTH_TOKEN`` is unset.
        """
        from pyllmrouter.errors import ProviderUnavailableError

        super().__init__(model)
        if not getenv_first(TOKEN_ENV):
            raise ProviderUnavailableError(f"{TOKEN_ENV} is not set (create one with: claude setup-token)")

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: token variable set and ``claude-agent-sdk`` installed.

        Returns:
            The probe result.
        """
        if not getenv_first(TOKEN_ENV):
            return ProviderStatus(cls.provider, False, f"{TOKEN_ENV} is not set")
        if not module_available("claude_agent_sdk"):
            return ProviderStatus(
                cls.provider, False, "claude-agent-sdk not installed (pip install 'pyllmrouter[claude-agent]')"
            )
        return ProviderStatus(cls.provider, True, f"{TOKEN_ENV} is set")

    def _credential_env(self) -> dict[str, str]:
        """Pass the OAuth token and blank API-key variables that would take precedence.

        Returns:
            Environment overrides for the CLI subprocess.
        """
        return {**blank_env(_CONFLICTING_CREDENTIALS), TOKEN_ENV: getenv_first(TOKEN_ENV) or ""}


class ClaudeAgentLoginChat(_ClaudeAgentChat):
    """Claude Agent SDK using the interactive CLI login (``claude auth login``) (priority 2)."""

    provider: ClassVar[Provider] = Provider.CLAUDE_AGENT_LOGIN

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: SDK installed and the Claude CLI holds a stored login.

        Returns:
            The probe result.
        """
        if not module_available("claude_agent_sdk"):
            return ProviderStatus(
                cls.provider, False, "claude-agent-sdk not installed (pip install 'pyllmrouter[claude-agent]')"
            )
        logged_in, detail = claude_login_status()
        return ProviderStatus(cls.provider, logged_in, detail)

    def _credential_env(self) -> dict[str, str]:
        """Blank every explicit credential so the stored login is the only one left.

        Returns:
            Environment overrides for the CLI subprocess.
        """
        return blank_env((TOKEN_ENV, *_CONFLICTING_CREDENTIALS))
