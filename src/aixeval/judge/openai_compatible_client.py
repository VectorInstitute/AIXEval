"""Any hosted gateway that speaks OpenAI Chat Completions (a team proxy, LiteLLM, ...).

Same wire format as ``VLLMClient`` but configured as a *hosted* endpoint:
the base URL is required (no localhost default), and it has its own
environment variables so it can sit next to a local vLLM setup.

Environment (each one is a fallback for the matching constructor argument):

``OPENAI_COMPATIBLE_BASE_URL``
    The gateway's ``/v1`` URL. Required.
``OPENAI_COMPATIBLE_API_KEY``
    The gateway's API key, if it needs one.
``OPENAI_COMPATIBLE_SEND_TEMPERATURE``
    ``0``/``false``/``no``/``off`` stops sending ``temperature=0``. Some
    gateways reject an explicit temperature for some models (Claude
    behind an OpenAI-style proxy, reasoning-tier models). Default: sent.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from aixeval.judge.vllm_client import VLLMClient


if TYPE_CHECKING:
    import openai


BASE_URL_ENV_VAR = "OPENAI_COMPATIBLE_BASE_URL"
API_KEY_ENV_VAR = "OPENAI_COMPATIBLE_API_KEY"
SEND_TEMPERATURE_ENV_VAR = "OPENAI_COMPATIBLE_SEND_TEMPERATURE"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def send_temperature_from_env() -> bool:
    """Whether to send ``temperature=0`` (``OPENAI_COMPATIBLE_SEND_TEMPERATURE``)."""
    return os.environ.get(SEND_TEMPERATURE_ENV_VAR, "").strip().lower() not in _FALSE_VALUES


class OpenAICompatibleClient(VLLMClient):
    """Chat Completions client for a hosted OpenAI-compatible gateway."""

    def __init__(
        self,
        *,
        model: str,
        client: openai.OpenAI | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        send_temperature: bool | None = None,
    ) -> None:
        """Build a client for an OpenAI-compatible gateway.

        Parameters
        ----------
        model
            The model id the gateway routes, sent as-is.
        client
            An already-built ``openai.OpenAI``; skips URL/key resolution.
        base_url
            The gateway's ``/v1`` URL. Falls back to ``OPENAI_COMPATIBLE_BASE_URL``.
        api_key
            The gateway's key. Falls back to ``OPENAI_COMPATIBLE_API_KEY``.
        send_temperature
            Whether to send ``temperature=0``. ``None`` reads
            ``OPENAI_COMPATIBLE_SEND_TEMPERATURE`` (default: send).

        Raises
        ------
        ValueError
            No ``client`` was given and no base URL is set either way.
        """
        resolved_temperature = send_temperature_from_env() if send_temperature is None else send_temperature
        if client is None:
            base_url = (base_url or "").strip() or os.environ.get(BASE_URL_ENV_VAR, "").strip()
            if not base_url:
                msg = f"Set {BASE_URL_ENV_VAR} (or pass base_url=) to your gateway's /v1 URL."
                raise ValueError(msg)
        super().__init__(
            model=model,
            client=client,
            base_url=base_url,
            api_key=api_key,
            base_url_env_var=BASE_URL_ENV_VAR,
            api_key_env_var=API_KEY_ENV_VAR,
            send_temperature=resolved_temperature,
        )
