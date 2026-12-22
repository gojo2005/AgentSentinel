"""Per-request visitor identity and single-worker public inference limits."""

import math
import os
import time
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock

COOKIE = "agentsentinel_session"


@dataclass(frozen=True)
class Visitor:
    owner: str
    bucket: str


visitor: ContextVar[Visitor | None] = ContextVar("visitor", default=None)

MESSAGES = {
    "hour": "Your hourly model call limit is reached. Try again later.",
    "day": "The public daily model call limit is reached. Try again after midnight UTC.",
    "provider": "The model provider is rate limiting requests. Please try again later.",
    "timeout": "The model provider timed out. Please try again later.",
    "iterations": "The agent reached its step limit. Try a simpler prompt.",
    "prompt": "The input is too long. Shorten the prompt or evaluation inputs.",
    "session": "Your session expired. Reload the page to start a new session.",
}


class PublicLimit(Exception):
    """Only fixed, safe descriptions may reach the dashboard."""

    def __init__(self, code: str, status: int = 429, retry_after: int | None = None):
        super().__init__(MESSAGES[code])
        self.code = code
        self.status = status
        self.retry_after = retry_after


def _setting(name: str, default: int, maximum: int | None = None) -> int:
    key = f"AGENTSENTINEL_{name}"
    value = int(os.getenv(key, str(default)))
    if value < 1 or (maximum and value > maximum):
        raise ValueError(f"Invalid {key} limit")
    return value


@dataclass(frozen=True)
class Limits:
    hourly: int
    daily: int
    prompt_chars: int
    output_tokens: int
    iterations: int
    timeout: int

    @classmethod
    def from_env(cls):
        return cls(
            _setting("CALLS_PER_HOUR", 10),
            _setting("CALLS_PER_DAY", 100),
            _setting("MAX_PROMPT_CHARS", 2000, 4000),
            _setting("MAX_OUTPUT_TOKENS", 512),
            _setting("MAX_ITERATIONS", 3, 20),
            _setting("TIMEOUT_SECONDS", 20, 120),
        )


class CallBudget:
    """Rolling visitor hour and UTC calendar day. Reserve before sending, even on failure."""

    def __init__(self, limits: Limits):
        self.limits = limits
        self._lock = Lock()
        self._recent = deque()
        self._day = None
        self._count = 0

    def check(self, *, reserve: bool = False, minimum: int = 1):
        current = visitor.get()
        if not current:
            raise PublicLimit("session", 403)
        with self._lock:
            now = time.time()
            day = int(now // 86400)
            if self._day != day:
                self._day, self._count = day, 0
            if self._count + minimum > self.limits.daily:
                raise PublicLimit("day", retry_after=math.ceil((day + 1) * 86400 - now))
            while self._recent and self._recent[0][0] <= now - 3600:
                self._recent.popleft()
            calls = [ts for ts, key in self._recent if key == current.bucket]
            excess = len(calls) + minimum - self.limits.hourly
            if excess > 0:
                retry = math.ceil(calls[excess - 1] + 3600 - now) if excess <= len(calls) else None
                raise PublicLimit("hour", retry_after=retry)
            if reserve:
                self._recent.append((now, current.bucket))
                self._count += 1


# Only the combined entry point enables the public policy. Standalone development
# and offline workflows keep their original model and storage configuration.
budget: CallBudget | None = None


def check_prompt(*inputs: str | None):
    if budget and sum(len(value or "") for value in inputs) > budget.limits.prompt_chars:
        raise PublicLimit("prompt", 413)
