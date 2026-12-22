"""LangGraph tool-calling agent for the AgentSentinel sample application."""

import logging
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.model_factory import (
    ModelSpec, create_chat_model, get_model_identity, invocation_messages,
)
from app.agent.tools import calculator, knowledge_base_search, mock_weather
from app.core import public
from app.core.sanitization import redact_configured_secrets
from app.monitoring.event_logger import EventLogger
from app.monitoring.pricing import estimate_model_cost
from app.monitoring.tool_errors import ISSUES, classify_tool_error
from app.monitoring.usage import extract_token_usage as _extract_token_usage


_log = logging.getLogger("agentsentinel.monitoring")
_AGENT_NAME = "AgentSentinel Sample AI Assistant"
_RUN_ID_CONFIG_KEY = "agentsentinel_run_id"
_RUN_ID_METADATA_KEY = "agentsentinel_run_id"
_MODEL_CONFIG_KEY = "agentsentinel_model"
_EVENT_LOGGER_CONFIG_KEY = "agentsentinel_event_logger"


def _time_tool(request, execute):
    """Time a single ToolNode invocation, including parallel calls independently."""
    started = perf_counter()
    result = execute(request)
    if isinstance(result, ToolMessage):
        result.response_metadata["agentsentinel_duration_ms"] = (perf_counter() - started) * 1000
    return result


_TOOLS = [calculator, knowledge_base_search, mock_weather]
_TOOL_NODE = ToolNode(_TOOLS, wrap_tool_call=_time_tool)
_SYSTEM_PROMPT = """\
You are AgentSentinel's sample AI assistant.

You can:
- Perform arithmetic using the calculator tool.
- Search local project documents using the knowledge_base_search tool.
- Retrieve simulated weather using the mock_weather tool.

Use the appropriate tool when it is necessary to answer the user's question.
Never describe mock weather as live or real-time weather. Provide clear,
concise answers.
"""


def _run_id_from_config(config: RunnableConfig) -> UUID:
    """Get this agent invocation's identifier from LangGraph's run config."""
    configurable = config.get("configurable", {})
    run_id = configurable.get(_RUN_ID_CONFIG_KEY)
    if not isinstance(run_id, UUID):
        raise ValueError("The LangGraph run is missing its AgentSentinel run ID.")
    return run_id


def _event_logger_from_config(config: RunnableConfig) -> EventLogger:
    """Get the event logger provided for this LangGraph invocation."""
    configurable = config.get("configurable", {})
    logger = configurable.get(_EVENT_LOGGER_CONFIG_KEY)
    if not isinstance(logger, EventLogger):
        raise ValueError("The LangGraph run is missing its AgentSentinel event logger.")
    return logger


def _safe_error_description(error: Exception, operation: str) -> str:
    """Describe an error without storing potentially sensitive exception text."""
    return f"{operation} failed ({type(error).__name__})."


def _record(logger: EventLogger, **fields: Any) -> None:
    """Agent monitoring is best effort even for caller-supplied strict loggers."""
    try:
        logger.log_event(**fields)
    except Exception as error:
        _log.error(
            "Monitoring failed run_id=%s event_type=%s exception_type=%s",
            fields.get("run_id"), fields.get("event_type"), type(error).__name__,
        )


def call_model(
    state: MessagesState,
    config: RunnableConfig,
) -> dict[str, list[AnyMessage]]:
    """Ask the configured provider model for the next assistant message."""
    run_id = _run_id_from_config(config)
    logger = _event_logger_from_config(config)
    start_time = None
    spec = config.get("configurable", {}).get(_MODEL_CONFIG_KEY)
    provider, model_name = (spec.provider, spec.model) if spec else get_model_identity()
    token_usage = _extract_token_usage(None)
    try:
        selection = create_chat_model(_TOOLS, spec) if spec else create_chat_model(_TOOLS)
        provider = selection.provider
        model_name = selection.model_name
        messages = invocation_messages(state["messages"], provider)
        start_time = perf_counter()
        response = selection.model.invoke(messages, config=config)
        duration_ms = (perf_counter() - start_time) * 1000
    except Exception as error:
        _record(
            logger,
            run_id=run_id,
            event_type="llm_call",
            agent_name=_AGENT_NAME,
            provider=provider,
            model=model_name,
            status="failure",
            input={
                "message_count": len(state["messages"]),
                "message_types": [message.type for message in state["messages"]],
            },
            duration_ms=(perf_counter() - start_time) * 1000 if start_time is not None else None,
            error=_safe_error_description(error, "Model invocation"),
            metadata={
                "token_usage": token_usage,
                "estimated_cost": estimate_model_cost(
                    provider,
                    model_name,
                    token_usage,
                ),
            },
        )
        raise

    try:
        token_usage = _extract_token_usage(response)
    except Exception as error:
        _log.warning("Usage metadata unavailable run_id=%s exception_type=%s",
                     run_id, type(error).__name__)
    _record(
        logger,
        run_id=run_id,
        event_type="llm_call",
        agent_name=_AGENT_NAME,
        provider=provider,
        model=model_name,
        status="success",
        input={
            "message_count": len(state["messages"]),
            "message_types": [message.type for message in state["messages"]],
        },
        output=redact_configured_secrets(response.content),
        duration_ms=duration_ms,
        metadata={
            "token_usage": token_usage,
            "estimated_cost": estimate_model_cost(
                provider,
                model_name,
                token_usage,
            ),
        },
    )
    if public.budget and response.tool_calls:
        turns = 1 + sum(isinstance(msg, AIMessage) for msg in state["messages"])
        if turns >= public.budget.limits.iterations:
            raise public.PublicLimit("iterations", 409)
    return {"messages": [response]}


def call_tools(
    state: MessagesState,
    config: RunnableConfig,
) -> dict[str, list[AnyMessage]]:
    """Run requested tools and log their results for the current agent run."""
    run_id = _run_id_from_config(config)
    logger = _event_logger_from_config(config)
    start_time = perf_counter()
    tool_calls = (
        state["messages"][-1].tool_calls
        if state["messages"] and isinstance(state["messages"][-1], AIMessage)
        else []
    )

    try:
        tool_updates = _TOOL_NODE.invoke(state, config=config)
    except Exception as error:
        duration_ms = (perf_counter() - start_time) * 1000
        _record(
            logger,
            run_id=run_id,
            event_type="tool_call",
            agent_name=_AGENT_NAME,
            tool_name=tool_calls[0]["name"] if len(tool_calls) == 1 else "tool_batch",
            status="failure",
            duration_ms=duration_ms,
            error=_safe_error_description(error, "Tool execution"),
            metadata={
                "duration_scope": "tool_batch",
                "requested_tool_count": len(tool_calls),
                "requested_tool_names": [call["name"] for call in tool_calls],
            },
        )
        raise

    tool_messages = [
        message
        for message in tool_updates.get("messages", [])
        if isinstance(message, ToolMessage)
    ]
    results_by_call_id = {
        message.tool_call_id: message for message in tool_messages
    }

    for tool_call in tool_calls:
        tool_result = results_by_call_id.get(tool_call["id"])
        missing = tool_result is None
        failed = missing or tool_result.status == "error"
        duration_ms = None if missing else tool_result.response_metadata.get(
            "agentsentinel_duration_ms"
        )
        error = category = None
        if failed:
            message = "Missing tool result." if missing else tool_result.content
            category = classify_tool_error(tool_call["name"], message)
            error = ISSUES[category].title + "." if category else "Tool execution returned an error."
        _record(
            logger,
            run_id=run_id,
            event_type="tool_call",
            agent_name=_AGENT_NAME,
            tool_name=tool_call["name"],
            status="failure" if failed else "success",
            input=redact_configured_secrets(tool_call.get("args")),
            output=(
                redact_configured_secrets(tool_result.content)
                if not failed
                else None
            ),
            duration_ms=duration_ms,
            error=error,
            metadata={
                "duration_scope": "individual",
                **({"error_category": category} if category else {}),
                "tool_call_id": tool_call["id"],
                "requested_tool_count": len(tool_calls),
            },
        )

    return tool_updates


def _build_agent():
    """Create and compile the model-and-tools execution graph."""
    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("call_model", call_model)
    graph_builder.add_node("tools", call_tools)

    graph_builder.add_edge(START, "call_model")
    graph_builder.add_conditional_edges(
        "call_model",
        tools_condition,
        {"tools": "tools", END: END},
    )
    graph_builder.add_edge("tools", "call_model")

    return graph_builder.compile()


agent = _build_agent()


def run_agent(
    question: str,
    logger: EventLogger | None = None,
    *,
    model: ModelSpec | None = None,
    run_id: UUID | None = None,
) -> str:
    """Run the agent for one question and return its final answer."""
    if not question.strip():
        raise ValueError("Please provide a question for the agent.")

    selected_logger = logger if logger is not None else EventLogger()
    run_id = run_id or uuid4()
    start_time = perf_counter()
    _record(
        selected_logger,
        run_id=run_id,
        event_type="run_started",
        agent_name=_AGENT_NAME,
        status="started",
        input={"question": redact_configured_secrets(question)},
    )

    try:
        result = agent.invoke(
            {
                "messages": [
                    SystemMessage(content=_SYSTEM_PROMPT),
                    HumanMessage(content=question),
                ]
            },
            config={
                **({"recursion_limit": 2 * public.budget.limits.iterations,
                    "max_concurrency": 2} if public.budget else {}),
                "configurable": {
                    _RUN_ID_CONFIG_KEY: run_id,
                    _EVENT_LOGGER_CONFIG_KEY: selected_logger,
                    _MODEL_CONFIG_KEY: model,
                },
                "metadata": {_RUN_ID_METADATA_KEY: str(run_id)},
            },
        )
        final_message = result["messages"][-1]
        if isinstance(final_message.content, str):
            answer = final_message.content
        else:
            text_blocks = [
                block["text"]
                for block in final_message.content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            ]
            answer = "\n".join(text_blocks)
        if not answer.strip():
            raise ValueError("The agent returned an empty answer.")
    except Exception as error:
        _record(
            selected_logger,
            run_id=run_id,
            event_type="run_failed",
            agent_name=_AGENT_NAME,
            status="failure",
            duration_ms=(perf_counter() - start_time) * 1000,
            error=_safe_error_description(error, "Agent execution"),
        )
        raise

    elapsed_ms = (perf_counter() - start_time) * 1000
    _record(
        selected_logger,
        run_id=run_id,
        event_type="run_completed",
        agent_name=_AGENT_NAME,
        status="success",
        output=redact_configured_secrets(answer),
        duration_ms=elapsed_ms,
    )
    return answer
