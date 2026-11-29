"""Provider registry: names, priority order, probing, auto-detection and the factory.

Auto-detection runs **only** when no provider is requested (argument or
``LLMROUTER_PROVIDER``). It walks all eight providers in priority order and picks the
first one whose cheap probe succeeds::

    1 claude-agent-token   2 claude-agent-login   3 anthropic   4 gemini
    5 antigravity          6 codex                7 ollama      8 llamacpp
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

from llmrouter._util import getenv_first
from llmrouter.base import BaseChat, Provider, ProviderStatus
from llmrouter.errors import LLMError, NoProviderAvailableError, UnknownProviderError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

logger = logging.getLogger(__name__)

ModelMap = Union["Mapping[str, str]", "Mapping[Provider, str]"]
"""Per-provider model names keyed by provider name/alias (``str``) or :class:`Provider`."""

PROVIDER_ENV = "LLMROUTER_PROVIDER"
AUTO = "auto"


@dataclass(frozen=True)
class ProviderSpec:
    """Static, immutable description of one provider.

    Attributes:
        provider: Canonical identifier.
        module: Dotted module that defines the chat class (imported lazily).
        class_name: Chat class name inside ``module``.
        aliases: Extra accepted spellings of the identifier.
        summary: One-line description.
        auth: How the backend authenticates.
        env_vars: Environment variables the backend reads.
        extra: pip extra that installs its SDK ("" when none is needed).
    """

    provider: Provider
    module: str
    class_name: str
    aliases: tuple[str, ...]
    summary: str
    auth: str
    env_vars: tuple[str, ...]
    extra: str = ""


_P = "llmrouter.providers"
SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        Provider.CLAUDE_AGENT_TOKEN,
        f"{_P}.claude_agent",
        "ClaudeAgentTokenChat",
        ("claude-oauth", "claude-oauth-token", "claude-token", "agent-token"),
        "Claude Agent SDK, long-lived OAuth token (claude setup-token)",
        "CLAUDE_CODE_OAUTH_TOKEN",
        ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_AGENT_MODEL", "CLAUDE_MODEL"),
        "claude-agent",
    ),
    ProviderSpec(
        Provider.CLAUDE_AGENT_LOGIN,
        f"{_P}.claude_agent",
        "ClaudeAgentLoginChat",
        ("claude-login", "claude-cli", "claude-code", "claude-agent", "agent-login"),
        "Claude Agent SDK, interactive Claude CLI login (claude auth login)",
        "stored Claude CLI login",
        ("CLAUDE_CLI_PATH", "CLAUDE_AGENT_MODEL", "CLAUDE_MODEL"),
        "claude-agent",
    ),
    ProviderSpec(
        Provider.ANTHROPIC,
        f"{_P}.anthropic_api",
        "AnthropicChat",
        ("claude", "claude-api", "anthropic-api"),
        "Claude through the Anthropic Messages API",
        "ANTHROPIC_API_KEY",
        ("ANTHROPIC_API_KEY", "CLAUDE_TOKEN", "CLAUDE_MODEL", "ANTHROPIC_MODEL"),
        "anthropic",
    ),
    ProviderSpec(
        Provider.GEMINI,
        f"{_P}.gemini_api",
        "GeminiChat",
        ("google", "google-genai", "gemini-api", "genai"),
        "Gemini through the official google-genai SDK",
        "GEMINI_API_KEY",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"),
        "gemini",
    ),
    ProviderSpec(
        Provider.ANTIGRAVITY,
        f"{_P}.antigravity_cli",
        "AntigravityChat",
        ("agy", "antigravity-cli", "google-antigravity", "gemini-cli"),
        "Gemini models through the Antigravity CLI (agy) via subprocess, signed in with a Google account (OAuth)",
        "Antigravity CLI sign-in (Google AI Pro/Ultra quota)",
        ("AGY_CLI_PATH", "AGY_CLI_TIMEOUT", "AGY_CLI_MODEL", "AGY_CLI_MODE"),
    ),
    ProviderSpec(
        Provider.CODEX,
        f"{_P}.codex",
        "CodexChat",
        ("openai-codex", "codex-cli", "codex-sdk", "chatgpt"),
        "OpenAI Codex via the official Python SDK (openai_codex) or the Codex CLI, on a ChatGPT Plus/Pro/Business plan",
        "Codex sign-in with ChatGPT (OAuth) or API key",
        ("CODEX_CLI_PATH", "CODEX_MODEL", "CODEX_HOME", "CODEX_TIMEOUT"),
        "codex",
    ),
    ProviderSpec(
        Provider.OLLAMA,
        f"{_P}.ollama",
        "OllamaChat",
        ("ollama-server",),
        "Local models served by Ollama",
        "none (local server)",
        ("OLLAMA_SERVER", "OLLAMA_HOST", "OLLAMA_MODEL"),
        "ollama",
    ),
    ProviderSpec(
        Provider.LLAMACPP,
        f"{_P}.llamacpp",
        "LlamaCppChat",
        ("llama.cpp", "llama-cpp", "llama-server", "llamacpp-server"),
        "Local models served by llama.cpp llama-server (--jinja)",
        "none (optional LLAMACPP_API_KEY)",
        ("LLAMACPP_SERVER", "LLAMACPP_MODEL", "LLAMACPP_API_KEY", "LLAMACPP_CLI_PATH"),
    ),
)
PROVIDER_ORDER: tuple[Provider, ...] = tuple(spec.provider for spec in SPECS)
_BY_PROVIDER: dict[Provider, ProviderSpec] = {spec.provider: spec for spec in SPECS}


def _canon(name: str) -> str:
    """Normalise a provider spelling for lookup.

    Args:
        name: Raw user input.

    Returns:
        Lower-cased name with ``_`` and spaces turned into ``-``.
    """
    return name.strip().lower().replace("_", "-").replace(" ", "-")


_LOOKUP: dict[str, Provider] = {
    _canon(alias): spec.provider for spec in SPECS for alias in (spec.provider.value, *spec.aliases)
}


def provider_names() -> list[str]:
    """List canonical provider identifiers in priority order.

    Returns:
        Identifiers such as ``["claude-agent-token", ...]``.
    """
    return [p.value for p in PROVIDER_ORDER]


def normalize_provider(provider: str | Provider) -> Provider:
    """Resolve a name, alias or :class:`Provider` to the canonical provider.

    Args:
        provider: e.g. ``"claude"``, ``"Gemini_CLI"``, ``"llama.cpp"``.

    Returns:
        The canonical :class:`Provider`.

    Raises:
        UnknownProviderError: If nothing matches.
    """
    if isinstance(provider, Provider):
        return provider
    if _canon(provider) == "gemini-cli":
        logger.warning(
            "provider 'gemini-cli' is deprecated: the legacy Gemini CLI no longer supports Google sign-in for "
            "individual accounts; using 'antigravity' (agy)"
        )
    try:
        return _LOOKUP[_canon(provider)]
    except KeyError:
        valid = ", ".join(provider_names())
        raise UnknownProviderError(f"Unknown provider {provider!r}. Valid providers: {valid}") from None


def get_chat_class(provider: str | Provider) -> type[BaseChat]:
    """Import and return the chat class of a provider.

    Args:
        provider: Provider name, alias or enum member.

    Returns:
        The :class:`BaseChat` subclass.
    """
    spec = _BY_PROVIDER[normalize_provider(provider)]
    module = importlib.import_module(spec.module)
    return getattr(module, spec.class_name)


def probe_provider(provider: str | Provider) -> ProviderStatus:
    """Probe one provider; never raises.

    Args:
        provider: Provider name, alias or enum member.

    Returns:
        The probe result (``available=False`` with the reason on any failure).
    """
    canonical = normalize_provider(provider)
    try:
        return get_chat_class(canonical).check_available()
    except Exception as exc:
        logger.debug("probe of %s crashed", canonical.value, exc_info=True)
        return ProviderStatus(canonical, False, f"probe failed: {type(exc).__name__}: {exc}")


def probe_providers(providers: Iterable[str | Provider] | None = None) -> list[ProviderStatus]:
    """Probe several providers concurrently (all seven by default).

    Args:
        providers: Subset to probe; ``None`` probes every provider.

    Returns:
        One status per provider, in the order given (priority order by default).
    """
    order = [normalize_provider(p) for p in (providers or PROVIDER_ORDER)]
    with ThreadPoolExecutor(max_workers=len(order) or 1, thread_name_prefix="llmrouter-probe") as pool:
        return list(pool.map(probe_provider, order))


def detect_provider(order: Iterable[str | Provider] | None = None) -> Provider:
    """Auto-detect the first usable provider.

    Args:
        order: Custom priority order; ``None`` uses :data:`PROVIDER_ORDER`.

    Returns:
        The first provider whose probe succeeds.

    Raises:
        NoProviderAvailableError: If no provider is usable (the message lists every reason).
    """
    candidates = [normalize_provider(p) for p in (order or PROVIDER_ORDER)]
    statuses: list[ProviderStatus] = []
    for candidate in candidates:
        status = probe_provider(candidate)
        statuses.append(status)
        if status.available:
            logger.info("llmrouter auto-detected provider %s (%s)", candidate.value, status.detail)
            return candidate
        logger.debug("llmrouter skipped %s: %s", candidate.value, status.detail)
    raise NoProviderAvailableError(statuses)


def resolve_provider(provider: str | Provider | None = None) -> Provider:
    """Resolve the provider to use: explicit > ``LLMROUTER_PROVIDER`` > auto-detection.

    Args:
        provider: Requested provider; ``None``/blank/``"auto"`` means "not set".

    Returns:
        The provider to instantiate.
    """
    requested: str | Provider | None = provider
    if isinstance(requested, str) and (not requested.strip() or _canon(requested) == AUTO):
        requested = None
    if requested is None:
        env_value = getenv_first(PROVIDER_ENV)
        if env_value and _canon(env_value) != AUTO:
            requested = env_value
    if requested is not None:
        return normalize_provider(requested)
    return detect_provider()


def create_chat(
    provider: str | Provider | None = None,
    model: str | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
    **kwargs: Any,
) -> BaseChat:
    """Create a chat session on the requested (or auto-detected) provider.

    Args:
        provider: Provider name/alias/enum. When ``None``, blank or ``"auto"`` the
            ``LLMROUTER_PROVIDER`` variable is consulted, then auto-detection runs.
        model: Model for the selected provider (blank = provider default / env).
        models: Per-provider model names; useful with auto-detection because the
            winner is unknown in advance. Takes precedence over ``model``.
        default_models: Application-level per-provider defaults. Lowest precedence: used only
            when neither ``models``/``model`` nor the provider's model environment variable
            (``OLLAMA_MODEL``, ``CLAUDE_MODEL``, ...) names a model; otherwise the class default applies.
        **kwargs: Provider-specific constructor options (``base_url``, ``timeout``, ...).

    Returns:
        A ready :class:`BaseChat`.

    Raises:
        LLMError: Subclasses describe unknown, unavailable or undetectable providers.
    """
    chosen = resolve_provider(provider)
    per_provider = {normalize_provider(k): v for k, v in (models or {}).items()}
    effective_model = per_provider.get(chosen) or model
    cls = get_chat_class(chosen)
    if not (effective_model or "").strip() and not getenv_first(*cls.model_env):
        fallback = {normalize_provider(k): v for k, v in (default_models or {}).items()}
        effective_model = fallback.get(chosen)
    try:
        return cls(effective_model, **kwargs)
    except TypeError as exc:
        raise LLMError(f"Invalid options for provider {chosen.value}: {exc}") from exc


def complete(
    prompt: str,
    *,
    system: str | None = None,
    provider: str | Provider | None = None,
    model: str | None = None,
    temperature: float | None = 0.7,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> str:
    """One-shot completion: create a chat, ask once, return the reply.

    Args:
        prompt: The user prompt.
        system: Optional system prompt.
        provider: Provider (see :func:`create_chat`).
        model: Model for the selected provider.
        temperature: Sampling temperature (ignored by backends without the knob).
        max_tokens: Output cap; ``None`` uses the backend default.
        **kwargs: Provider-specific constructor options.

    Returns:
        The reply text.
    """
    chat = create_chat(provider, model, **kwargs)
    if system:
        chat.set_system_message(system)
    return chat.chat(prompt, temperature=temperature, max_tokens=max_tokens)


async def acreate_chat(
    provider: str | Provider | None = None,
    model: str | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
    **kwargs: Any,
) -> BaseChat:
    """Async :func:`create_chat`: auto-detection probes run off the event loop.

    Args:
        provider: Provider name/alias/enum (see :func:`create_chat`).
        model: Model for the selected provider.
        models: Per-provider models (highest precedence).
        default_models: Application defaults (lowest precedence).
        **kwargs: Provider-specific constructor options.

    Returns:
        A ready :class:`BaseChat`.
    """
    return await asyncio.to_thread(
        lambda: create_chat(provider, model, models=models, default_models=default_models, **kwargs)
    )


async def aprobe_providers(providers: Iterable[str | Provider] | None = None) -> list[ProviderStatus]:
    """Async :func:`probe_providers`.

    Args:
        providers: Subset to probe; ``None`` probes every provider.

    Returns:
        One status per provider.
    """
    return await asyncio.to_thread(probe_providers, providers)


async def adetect_provider(order: Iterable[str | Provider] | None = None) -> Provider:
    """Async :func:`detect_provider`.

    Args:
        order: Custom priority order.

    Returns:
        The first usable provider.
    """
    return await asyncio.to_thread(detect_provider, order)


async def acomplete(
    prompt: str,
    *,
    system: str | None = None,
    provider: str | Provider | None = None,
    model: str | None = None,
    temperature: float | None = 0.7,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> str:
    """Async :func:`complete`: one-shot completion that never blocks the event loop.

    Args:
        prompt: The user prompt.
        system: Optional system prompt.
        provider: Provider (see :func:`create_chat`).
        model: Model for the selected provider.
        temperature: Sampling temperature (ignored by backends without the knob).
        max_tokens: Output cap; ``None`` uses the backend default.
        **kwargs: Provider-specific constructor options.

    Returns:
        The reply text.
    """
    chat = await acreate_chat(provider, model, **kwargs)
    if system:
        chat.set_system_message(system)
    return await chat.achat(prompt, temperature=temperature, max_tokens=max_tokens)


def describe() -> dict[str, Any]:
    """Return machine-readable metadata about every provider (for tools and LLM agents).

    Returns:
        A JSON-serialisable dict: selection rules plus one entry per provider in priority order.
    """
    return {
        "name": "llmrouter",
        "selection": {
            "explicit": "create_chat(provider=...) or --provider; also LLMROUTER_PROVIDER",
            "auto": "only when no provider is set: first available in priority order",
            "order": provider_names(),
        },
        "providers": [
            {
                "priority": index,
                "id": spec.provider.value,
                "aliases": list(spec.aliases),
                "summary": spec.summary,
                "auth": spec.auth,
                "env_vars": list(spec.env_vars),
                "install": f"pip install 'llmrouter[{spec.extra}]'" if spec.extra else "pip install llmrouter",
            }
            for index, spec in enumerate(SPECS, start=1)
        ],
    }
