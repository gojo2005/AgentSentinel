"""Select only user input and a successful final answer from a trace."""

from collections.abc import Iterable, Mapping


def usable_text(value: object) -> str | None:
    """A redaction marker by itself carries no evidence."""
    if isinstance(value, str) and value.replace("[REDACTED]", "").strip():
        return value.strip()
    return None


def _text(payload, field: str) -> str | None:
    if isinstance(payload, dict):
        payload = payload.get(field)
    return usable_text(payload)


def recorded_inputs(events: Iterable[Mapping]) -> tuple[str | None, str | None]:
    """Read chronological events. Intermediate model and tool text is never a final answer."""
    question = answer = None
    for event in events:
        if event.get("event_type") == "run_started" and question is None:
            question = _text(event.get("input"), "question")
        if event.get("event_type") == "run_completed" and event.get("status") == "success":
            answer = _text(event.get("output"), "answer")
    return question, answer
