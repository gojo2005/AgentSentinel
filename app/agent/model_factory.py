"""Provider-aware construction of tool-bound chat models."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

from app.core import public
from core.config import get_llm_provider

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, AnyMessage
    from langchain_core.runnables import Runnable


_LLM_REQUEST_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class ChatModelSelection:
    """A tool-bound chat runnable and its non-secret provider identity."""

    model: Runnable[Any, AIMessage]
    provider: str
    model_name: str


# The public ID is the exact LiteLLM route. Keep historical Groq event names.
_PROVIDERS = {
    "groq": ("Groq", ("GROQ_API_KEY",)),
    "gemini": ("Gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    "openai": ("OpenAI", ("OPENAI_API_KEY",)),
    "anthropic": ("Anthropic", ("ANTHROPIC_API_KEY",)),
}
_ALLOWED_MODELS = (
    "groq/openai/gpt-oss-20b",
    "groq/openai/gpt-oss-120b",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
    "openai/gpt-4.1-mini",
    "anthropic/claude-haiku-4-5",
)


@dataclass(frozen=True)
class ModelSpec:
    """Public model metadata only. Never place credentials into graph state."""

    id: str

    @property
    def provider(self) -> str:
        return _PROVIDERS[self.id.split("/", 1)[0]][0]

    @property
    def model(self) -> str:
        return self.id.removeprefix("groq/")

    @property
    def credential_names(self) -> tuple[str, ...]:
        return _PROVIDERS[self.id.split("/", 1)[0]][1]

    def configured(self) -> bool:
        return bool(_credential(self))


def _credential(spec: ModelSpec) -> str | None:
    for name in spec.credential_names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return None


class ModelConfigurationError(ValueError):
    """A backend setting is missing or incompatible with the selected model."""


def default_model() -> ModelSpec:
    """The operator-configured default is also an allowed model for this server."""
    provider = get_llm_provider()
    if provider not in _PROVIDERS:
        raise ModelConfigurationError("Unsupported AGENTSENTINEL_LLM_PROVIDER.")
    setting = "GROQ_MODEL" if provider == "groq" else "LITELLM_MODEL"
    name = os.getenv(setting, "").strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9_.:-]+(?:/[A-Za-z0-9_.:-]+)*", name):
        raise ModelConfigurationError(f"Missing or invalid {setting}.")
    if provider == "groq":
        name = "groq/" + name.removeprefix("groq/")
    if not name.startswith(provider + "/"):
        raise ModelConfigurationError(f"{setting} must use {provider}/<model>.")
    return ModelSpec(name)


def get_model_identity() -> tuple[str, str | None]:
    """Identify the attempted default even if model configuration is incomplete."""
    try:
        spec = default_model()
    except ModelConfigurationError:
        provider = _PROVIDERS.get(get_llm_provider())
        return (provider[0] if provider else "Unknown"), None
    return spec.provider, spec.model


def supported_models() -> list[ModelSpec]:
    """List local choices without contacting providers or loading models."""
    choices = [ModelSpec(name) for name in _ALLOWED_MODELS]
    try:
        default = default_model()
    except ModelConfigurationError:
        return choices
    if default not in choices:
        choices.append(default)
    return choices


def resolve_model(model: str, provider: str | None = None) -> ModelSpec:
    """Resolve a public ID or a provider-qualified native name before execution."""
    for spec in supported_models():
        if provider and provider.casefold() != spec.provider.casefold():
            continue
        if model == spec.id or (provider and model == spec.model):
            return spec
    raise ValueError("Unsupported provider or model.")


def create_unbound_chat_model(spec: ModelSpec | None = None) -> tuple[BaseChatModel, str, str]:
    """Use the same LiteLLM SDK adapter for structured output and agent tools."""
    spec = spec or default_model()
    key = _credential(spec)
    if not key:
        names = " or ".join(spec.credential_names)
        raise ModelConfigurationError(f"{names} is required for {spec.provider}.")
    if public.budget:
        from app.agent.public_model import PublicChatModel as ChatLiteLLM
    else:
        from langchain_litellm import ChatLiteLLM

    chat_model = ChatLiteLLM(
        model=spec.id,
        api_key=key,
        temperature=0,
        request_timeout=_LLM_REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )
    return chat_model, spec.provider, spec.model


def create_chat_model(tools: Sequence[Any], spec: ModelSpec | None = None) -> ChatModelSelection:
    """Bind tools after resolving the per-run provider on the backend."""
    chat_model, provider_name, model_name = create_unbound_chat_model(spec)
    return ChatModelSelection(
        model=chat_model.bind_tools(list(tools)),
        provider=provider_name,
        model_name=model_name,
    )


def invocation_messages(messages: list[AnyMessage], provider: str) -> list[AnyMessage]:
    """Keep Gemini signatures when ChatLiteLLM serializes prior tool calls.

    Its normalized tool calls omit provider-specific fields. On a copy only,
    let the adapter use the original raw calls retained in additional_kwargs.
    LangGraph still sees the parsed tool calls on the original message.
    """
    if provider != "Gemini":
        return messages
    from langchain_core.messages import AIMessage

    return [
        msg.model_copy(update={"tool_calls": []})
        if isinstance(msg, AIMessage) and msg.tool_calls and msg.additional_kwargs.get("tool_calls")
        else msg
        for msg in messages
    ]
