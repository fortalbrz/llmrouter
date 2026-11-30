"""Small internal helpers shared by the providers (not part of the public API)."""

from __future__ import annotations

import importlib.util
import os
import shutil
from typing import TYPE_CHECKING

from pyllmrouter.errors import ProviderUnavailableError

if TYPE_CHECKING:
    from collections.abc import Iterable


def getenv_first(*names: str) -> str | None:
    """Return the first non-blank environment variable among ``names``.

    Args:
        *names: Environment variable names, in priority order.

    Returns:
        The stripped value, or ``None`` when every variable is unset or blank.
    """
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def module_available(module: str) -> bool:
    """Tell whether ``module`` can be imported, without importing it.

    Args:
        module: Top-level or dotted module name.

    Returns:
        True when an import spec exists.
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def require_module(module: str, extra: str) -> None:
    """Raise a helpful error when an optional SDK is not installed.

    Args:
        module: Module to look for.
        extra: Name of the llmrouter extra that installs it.

    Raises:
        ProviderUnavailableError: If the module is missing.
    """
    if not module_available(module):
        raise ProviderUnavailableError(
            f"Python package '{module}' is not installed. Run: pip install 'pyllmrouter[{extra}]'"
        )


def find_executable(*candidates: str | None) -> str | None:
    """Resolve the first candidate that is an executable on ``PATH`` or an existing path.

    Args:
        *candidates: Executable names or paths; ``None`` and blanks are skipped.

    Returns:
        The resolved path, or ``None``.
    """
    for candidate in candidates:
        if candidate and candidate.strip():
            found = shutil.which(candidate.strip())
            if found:
                return found
    return None


def blank_env(names: Iterable[str]) -> dict[str, str]:
    """Build an environment override that neutralises the given variables.

    Subprocess launchers can only *override* variables, not delete them, so an empty
    string is used (CLIs treat an empty credential variable as unset).

    Args:
        names: Variable names to neutralise.

    Returns:
        Mapping of each name to the empty string.
    """
    return dict.fromkeys(names, "")
