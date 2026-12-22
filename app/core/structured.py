"""On-demand structured LiteLLM calls with separate usage accounting."""

import json
from time import perf_counter

from app.monitoring.pricing import estimate_model_cost
from app.monitoring.usage import extract_token_usage


def structured_call(llm, provider, model, schema: dict, instructions: str, data: dict):
    """Return only parsed output and accounting, never persist the raw response."""
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import HumanMessage, SystemMessage

    include_raw = isinstance(llm, BaseChatModel)
    runnable = llm.with_structured_output(
        schema, method="json_mode", **({"include_raw": True} if include_raw else {}),
    )
    messages = [
        SystemMessage(content=instructions),
        HumanMessage(content=json.dumps(data, ensure_ascii=False)),
    ]
    started = perf_counter()
    response = runnable.invoke(messages)
    duration = (perf_counter() - started) * 1000
    raw = None
    if include_raw and isinstance(response, dict) and "parsed" in response:
        if response.get("parsing_error") is not None:
            raise ValueError("Invalid structured response.")
        raw, response = response.get("raw"), response["parsed"]
    # Some adapters return JSON text even in JSON mode. Decode it before
    # sanitization so quoted credentials cannot invalidate the document.
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            raise ValueError("The model returned malformed JSON.") from None
    usage = extract_token_usage(raw)
    metadata = {
        "duration_ms": duration, "token_usage": usage,
        "estimated_cost": estimate_model_cost(provider, model, usage),
    }
    if provider:
        metadata["provider"] = provider
    if model:
        metadata["model"] = model
    return response, metadata
