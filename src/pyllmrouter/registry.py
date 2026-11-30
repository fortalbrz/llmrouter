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

from pyllmrouter._util import getenv_first
from pyllmrouter.base import BaseChat, Provider, ProviderStatus
from pyllmrouter.embeddings import BaseEmbedder, Vector
from pyllmrouter.errors import LLMError, NoProviderAvailableError, ProviderUnavailableError, UnknownProviderError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

logger = logging.getLogger(__name__)

ModelMap = Union["Mapping[str, str]", "Mapping[Provider, str]"]
"""Per-provider model names keyed by provider name/alias (``str``) or :class:`Provider`."""

PROVIDER_ENV = "LLMROUTER_PROVIDER"
EMBEDDING_PROVIDER_ENV = "LLMROUTER_EMBEDDING_PROVIDER"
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
        embedder: Embedder class name in :mod:`pyllmrouter.providers.embedders` ("" = no embeddings API).
    """

    provider: Provider
    module: str
    class_name: str
    aliases: tuple[str, ...]
    summary: str
    auth: str
    env_vars: tuple[str, ...]
    extra: str = ""
    embedder: str = ""


_P = "pyllmrouter.providers"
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
        ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_EMBED_MODEL"),
        "gemini",
        embedder="GeminiEmbedder",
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
        ("OLLAMA_SERVER", "OLLAMA_HOST", "OLLAMA_MODEL", "OLLAMA_EMBED_MODEL"),
        "ollama",
        embedder="OllamaEmbedder",
    ),
    ProviderSpec(
        Provider.LLAMACPP,
        f"{_P}.llamacpp",
        "LlamaCppChat",
        ("llama.cpp", "llama-cpp", "llama-server", "llamacpp-server"),
        "Local models served by llama.cpp llama-server (--jinja)",
        "none (optional LLAMACPP_API_KEY)",
        (
            "LLAMACPP_SERVER",
            "LLAMACPP_MODEL",
            "LLAMACPP_API_KEY",
            "LLAMACPP_CLI_PATH",
            "LLAMACPP_EMBED_SERVER",
            "LLAMACPP_EMBED_MODEL",
        ),
        embedder="LlamaCppEmbedder",
    ),
)
PROVIDER_ORDER: tuple[Provider, ...] = tuple(spec.provider for spec in SPECS)
_BY_PROVIDER: dict[Provider, ProviderSpec] = {spec.provider: spec for spec in SPECS}
EMBEDDING_PROVIDER_ORDER: tuple[Provider, ...] = tuple(spec.provider for spec in SPECS if spec.embedder)
"""Providers that can embed text, in the same relative priority as the chat providers."""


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
    with ThreadPoolExecutor(max_workers=len(order) or 1, thread_name_prefix="pyllmrouter-probe") as pool:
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


def embedding_provider_names() -> list[str]:
    """List the identifiers of the providers that can embed text, in priority order.

    Returns:
        Identifiers such as ``["gemini", "ollama", "llamacpp"]``.
    """
    return [p.value for p in EMBEDDING_PROVIDER_ORDER]


def get_embedder_class(provider: str | Provider) -> type[BaseEmbedder]:
    """Import and return the embedder class of a provider.

    Args:
        provider: Provider name, alias or enum member.

    Returns:
        The :class:`BaseEmbedder` subclass.

    Raises:
        ProviderUnavailableError: If the provider has no embeddings API.
    """
    canonical = normalize_provider(provider)
    spec = _BY_PROVIDER[canonical]
    if not spec.embedder:
        raise ProviderUnavailableError(
            f"Provider '{canonical.value}' has no embeddings API. "
            f"Providers that can embed text: {', '.join(embedding_provider_names())}"
        )
    module = importlib.import_module(f"{_P}.embedders")
    return getattr(module, spec.embedder)


def _embedding_model(
    cls: type[BaseEmbedder],
    provider: Provider,
    model: str | None,
    models: ModelMap | None,
    default_models: ModelMap | None,
) -> str | None:
    """Apply the model precedence (explicit ``models`` > ``model`` > env var > ``default_models`` > class default).

    Args:
        cls: The embedder class (provides the env var names).
        provider: The chosen provider.
        model: Explicit single model.
        models: Per-provider explicit models.
        default_models: Per-provider application defaults.

    Returns:
        The model to request, or ``None`` to let the class resolve env/default.
    """
    per_provider = {normalize_provider(k): v for k, v in (models or {}).items()}
    chosen = per_provider.get(provider) or model
    if (chosen or "").strip() or getenv_first(*cls.model_env):
        return chosen
    fallback = {normalize_provider(k): v for k, v in (default_models or {}).items()}
    return fallback.get(provider)


def probe_embedder(
    provider: str | Provider,
    model: str | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
) -> ProviderStatus:
    """Probe one provider's embeddings; never raises.

    Args:
        provider: Provider name, alias or enum member.
        model: Embedding model that will be used (so the probe can check it exists).
        models: Per-provider explicit models.
        default_models: Per-provider application defaults.

    Returns:
        The probe result (``available=False`` with the reason on any failure, including "no embeddings API").
    """
    canonical = normalize_provider(provider)
    try:
        cls = get_embedder_class(canonical)
        return cls.check_available(_embedding_model(cls, canonical, model, models, default_models))
    except ProviderUnavailableError as exc:
        return ProviderStatus(canonical, False, str(exc))
    except Exception as exc:
        logger.debug("embedding probe of %s crashed", canonical.value, exc_info=True)
        return ProviderStatus(canonical, False, f"probe failed: {type(exc).__name__}: {exc}")


def probe_embedders(
    providers: Iterable[str | Provider] | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
) -> list[ProviderStatus]:
    """Probe the embedding backends concurrently (all embedding-capable providers by default).

    Args:
        providers: Subset to probe; ``None`` probes every provider that can embed text.
        models: Per-provider explicit models.
        default_models: Per-provider application defaults.

    Returns:
        One status per provider, in the order given (priority order by default).
    """
    order = [normalize_provider(p) for p in (providers or EMBEDDING_PROVIDER_ORDER)]
    with ThreadPoolExecutor(max_workers=len(order) or 1, thread_name_prefix="pyllmrouter-embed-probe") as pool:
        return list(pool.map(lambda p: probe_embedder(p, models=models, default_models=default_models), order))


def detect_embedding_provider(
    order: Iterable[str | Provider] | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
) -> Provider:
    """Auto-detect the first usable embedding provider.

    Args:
        order: Custom priority order; ``None`` uses :data:`EMBEDDING_PROVIDER_ORDER`.
        models: Per-provider explicit models (the probe checks that the model exists).
        default_models: Per-provider application defaults.

    Returns:
        The first provider whose embedding probe succeeds.

    Raises:
        NoProviderAvailableError: If none is usable (the message lists every reason).
    """
    candidates = [normalize_provider(p) for p in (order or EMBEDDING_PROVIDER_ORDER)]
    statuses: list[ProviderStatus] = []
    for candidate in candidates:
        status = probe_embedder(candidate, models=models, default_models=default_models)
        statuses.append(status)
        if status.available:
            logger.info("llmrouter auto-detected embedding provider %s (%s)", candidate.value, status.detail)
            return candidate
        logger.debug("llmrouter skipped embeddings of %s: %s", candidate.value, status.detail)
    raise NoProviderAvailableError(statuses)


def resolve_embedding_provider(
    provider: str | Provider | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
) -> Provider:
    """Resolve the embedding provider: explicit > ``LLMROUTER_EMBEDDING_PROVIDER`` > auto-detection.

    Args:
        provider: Requested provider; ``None``/blank/``"auto"`` means "not set".
        models: Per-provider explicit models (used only by auto-detection probes).
        default_models: Per-provider application defaults (used only by auto-detection probes).

    Returns:
        The provider to instantiate.
    """
    requested: str | Provider | None = provider
    if isinstance(requested, str) and (not requested.strip() or _canon(requested) == AUTO):
        requested = None
    if requested is None:
        env_value = getenv_first(EMBEDDING_PROVIDER_ENV)
        if env_value and _canon(env_value) != AUTO:
            requested = env_value
    if requested is not None:
        return normalize_provider(requested)
    return detect_embedding_provider(models=models, default_models=default_models)


def create_embedder(
    provider: str | Provider | None = None,
    model: str | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
    **kwargs: Any,
) -> BaseEmbedder:
    """Create a text embedder on the requested (or auto-detected) provider.

    Same selection rules as :func:`create_chat`: an explicit provider (argument or
    ``LLMROUTER_EMBEDDING_PROVIDER``) is used without probing; auto-detection runs only when none
    is set and considers only providers that can embed (``gemini``, ``ollama``, ``llamacpp``).

    Args:
        provider: Provider name/alias/enum; ``None``, blank or ``"auto"`` means "not set".
        model: Embedding model for the selected provider.
        models: Per-provider models; beat ``model``.
        default_models: Application defaults; lowest precedence (below the model env var).
        **kwargs: Provider-specific options (``base_url``, ``batch_size``, ``task_type``, ...).

    Returns:
        A ready :class:`BaseEmbedder`.

    Raises:
        LLMError: For an unknown/unusable provider, nothing detected, or invalid options.
    """
    chosen = resolve_embedding_provider(provider, models=models, default_models=default_models)
    cls = get_embedder_class(chosen)
    try:
        return cls(_embedding_model(cls, chosen, model, models, default_models), **kwargs)
    except TypeError as exc:
        raise LLMError(f"Invalid options for the {chosen.value} embedder: {exc}") from exc


def embed(
    texts: list[str],
    *,
    provider: str | Provider | None = None,
    model: str | None = None,
    **kwargs: Any,
) -> list[Vector]:
    """One-shot embedding: create an embedder, embed ``texts``, return the vectors.

    Args:
        texts: Non-blank texts.
        provider: Provider (see :func:`create_embedder`).
        model: Embedding model for the selected provider.
        **kwargs: Provider-specific constructor options.

    Returns:
        One vector per text.
    """
    return create_embedder(provider, model, **kwargs).embed(texts)


async def acreate_embedder(
    provider: str | Provider | None = None,
    model: str | None = None,
    *,
    models: ModelMap | None = None,
    default_models: ModelMap | None = None,
    **kwargs: Any,
) -> BaseEmbedder:
    """Async :func:`create_embedder`: auto-detection probes run off the event loop.

    Args:
        provider: Provider name/alias/enum.
        model: Embedding model.
        models: Per-provider models.
        default_models: Application defaults.
        **kwargs: Provider-specific constructor options.

    Returns:
        A ready :class:`BaseEmbedder`.
    """
    return await asyncio.to_thread(
        lambda: create_embedder(provider, model, models=models, default_models=default_models, **kwargs)
    )


async def aprobe_embedders(providers: Iterable[str | Provider] | None = None) -> list[ProviderStatus]:
    """Async :func:`probe_embedders`.

    Args:
        providers: Subset to probe.

    Returns:
        One status per provider.
    """
    return await asyncio.to_thread(probe_embedders, providers)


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
        "name": "pyllmrouter",
        "selection": {
            "explicit": "create_chat(provider=...) or --provider; also LLMROUTER_PROVIDER",
            "auto": "only when no provider is set: first available in priority order",
            "order": provider_names(),
            "embedding_explicit": "create_embedder(provider=...) or LLMROUTER_EMBEDDING_PROVIDER",
            "embedding_order": embedding_provider_names(),
        },
        "providers": [
            {
                "priority": index,
                "id": spec.provider.value,
                "aliases": list(spec.aliases),
                "summary": spec.summary,
                "auth": spec.auth,
                "env_vars": list(spec.env_vars),
                "embeddings": bool(spec.embedder),
                "install": f"pip install 'pyllmrouter[{spec.extra}]'" if spec.extra else "pip install pyllmrouter",
            }
            for index, spec in enumerate(SPECS, start=1)
        ],
    }
