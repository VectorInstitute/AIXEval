"""Pick a judge provider + model: explicitly, or from environment variables.

The library never reads a ``.env`` file itself. The ``aixeval`` CLI and
the Streamlit app load one from the working directory at startup; a
script that wants the same must call ``dotenv.load_dotenv()`` first.

Provider SDKs are optional extras (``aixeval[anthropic]``,
``aixeval[openai]``, ``aixeval[gemini]``). Each is imported only when
its provider is built, so a missing one fails with an install hint
instead of breaking ``import aixeval``.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from aixeval.judge.provider import Provider


PROVIDER_ENV_VAR = "JUDGE_PROVIDER"
DEFAULT_PROVIDER = "anthropic"

_MODEL_ENV_VARS: dict[str, str] = {
    "anthropic": "JUDGE_MODEL_ANTHROPIC",
    "openai": "JUDGE_MODEL_OPENAI",
    "gemini": "JUDGE_MODEL_GEMINI",
    "vllm": "JUDGE_MODEL_VLLM",
    "openai_compatible": "JUDGE_MODEL_OPENAI_COMPATIBLE",
}
_DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-5",
    "openai": "gpt-5.5",
    "gemini": "gemini-flash-latest",
    # "vllm" and "openai_compatible" deliberately have no entry here: a
    # self-hosted server or gateway could be serving anything, so their
    # JUDGE_MODEL_* must always be set explicitly rather than silently
    # defaulting to a model that likely isn't deployed.
}

# (model, api_key, base_url) -> client. Each imports its own module so an
# uninstalled provider SDK is only an error when that provider is chosen.
_Builder = Callable[[str, str | None, str | None], Provider]


def _build_anthropic(model: str, api_key: str | None, base_url: str | None) -> Provider:
    from aixeval.judge.client import ClaudeClient  # noqa: PLC0415

    _reject_base_url("anthropic", base_url)
    return ClaudeClient(model=model, api_key=api_key)


def _build_openai(model: str, api_key: str | None, base_url: str | None) -> Provider:
    from aixeval.judge.openai_client import OpenAIClient  # noqa: PLC0415

    return OpenAIClient(model=model, api_key=api_key, base_url=base_url)


def _build_gemini(model: str, api_key: str | None, base_url: str | None) -> Provider:
    from aixeval.judge.gemini_client import GeminiClient  # noqa: PLC0415

    _reject_base_url("gemini", base_url)
    return GeminiClient(model=model, api_key=api_key)


def _build_vllm(model: str, api_key: str | None, base_url: str | None) -> Provider:
    from aixeval.judge.vllm_client import VLLMClient  # noqa: PLC0415

    return VLLMClient(model=model, api_key=api_key, base_url=base_url)


def _build_openai_compatible(model: str, api_key: str | None, base_url: str | None) -> Provider:
    from aixeval.judge.openai_compatible_client import OpenAICompatibleClient  # noqa: PLC0415

    return OpenAICompatibleClient(model=model, api_key=api_key, base_url=base_url)


def _reject_base_url(provider: str, base_url: str | None) -> None:
    if base_url:
        msg = f"Provider {provider!r} does not take a base_url."
        raise ValueError(msg)


_BUILDERS: dict[str, _Builder] = {
    "anthropic": _build_anthropic,
    "openai": _build_openai,
    "gemini": _build_gemini,
    "vllm": _build_vllm,
    "openai_compatible": _build_openai_compatible,
}


def available_providers() -> tuple[str, ...]:
    """Every provider name ``build_client`` accepts, in a stable order."""
    return tuple(sorted(_BUILDERS))


def provider_from_env() -> str:
    """Return the provider ``JUDGE_PROVIDER`` names (default ``anthropic``).

    Not validated: an unknown name is returned as-is so the caller's
    ``build_client`` raises the usual "Unknown JUDGE_PROVIDER" error.
    """
    return os.environ.get(PROVIDER_ENV_VAR, DEFAULT_PROVIDER).strip().lower()


def default_model_for(provider: str) -> str | None:
    """Return the model this provider uses when none is given.

    Reads its ``JUDGE_MODEL_*`` env var, else the built-in default.
    ``None`` for a provider with no default (``vllm``,
    ``openai_compatible``) whose env var is unset, or for an unknown
    provider.
    """
    env_var = _MODEL_ENV_VARS.get(provider)
    if env_var is None:
        return None
    return os.environ.get(env_var) or _DEFAULT_MODELS.get(provider)


def build_client(
    provider: str,
    model: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
) -> Provider:
    """Build a judge client for an explicitly chosen provider and model.

    Parameters
    ----------
    provider
        One of ``available_providers()``; case and surrounding spaces
        are ignored.
    model
        The model id to send. ``None`` or blank falls back to
        ``default_model_for(provider)``.
    api_key
        The provider's API key. ``None`` falls back to that provider's
        own environment variable (``ANTHROPIC_API_KEY``, ...).
    base_url
        Endpoint override for ``openai``, ``vllm`` and
        ``openai_compatible``. ``None`` falls back to the environment.

    Raises
    ------
    ValueError
        ``provider`` is not one this toolkit knows; it has no default
        model (``vllm``, ``openai_compatible``) and none was given or set
        in its env var; or ``base_url`` was given to a provider that
        does not take one.
    ModuleNotFoundError
        The provider's SDK is not installed; the message names the
        ``aixeval[...]`` extra to install.
    NotImplementedError
        The named provider is known but has no client wired up
        (defensive only; every declared provider currently is).
    """
    provider = provider.strip().lower()
    if provider not in _MODEL_ENV_VARS:
        known = ", ".join(sorted(_MODEL_ENV_VARS))
        msg = f"Unknown {PROVIDER_ENV_VAR}={provider!r}. Known providers: {known}."
        raise ValueError(msg)
    build = _BUILDERS.get(provider)
    if build is None:
        msg = f"Provider {provider!r} is declared but has no client yet."
        raise NotImplementedError(msg)
    chosen = (model or "").strip() or default_model_for(provider)
    if not chosen:
        model_env_var = _MODEL_ENV_VARS[provider]
        msg = f"Set {model_env_var} to name the model your {provider} server is serving; there is no default."
        raise ValueError(msg)
    return build(chosen, api_key, base_url)


def build_client_from_env() -> Provider:
    """Build a judge client from ``JUDGE_PROVIDER`` + ``JUDGE_MODEL_*``.

    Reads ``JUDGE_PROVIDER`` (default ``anthropic``) and that provider's
    model variable (default per provider if unset) from ``os.environ``.
    Does not read a ``.env`` file: call ``dotenv.load_dotenv()`` first if
    your settings live in one.

    Raises
    ------
    ValueError
        ``JUDGE_PROVIDER`` names a provider this toolkit does not know,
        or names ``vllm``/``openai_compatible`` without its
        ``JUDGE_MODEL_*`` set (no sensible default model).
    ModuleNotFoundError
        The provider's SDK extra is not installed.
    NotImplementedError
        The named provider is known but has no client wired up
        (defensive only; every declared provider currently is).
    """
    return build_client(provider_from_env())


def print_config_examples() -> None:
    """Print which provider/model would be selected under a few env states."""
    print(f"{PROVIDER_ENV_VAR} unset -> default provider {DEFAULT_PROVIDER!r}.")
    print("Each provider's model comes from its own env var, else a default:")
    for name, env_var in sorted(_MODEL_ENV_VARS.items()):
        wired = "wired up" if name in _BUILDERS else "not wired up yet"
        default = f"default {_DEFAULT_MODELS[name]!r}" if name in _DEFAULT_MODELS else "no default, must be set"
        print(f"  {name}: {env_var} ({default}) - {wired}")


if __name__ == "__main__":
    print_config_examples()
