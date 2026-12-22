"""Offline checks for atomic accounting and expiration in the combined service."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from app.core import public


@pytest.fixture
def visitor():
    token = public.visitor.set(public.Visitor("first", "shared"))
    try:
        yield
    finally:
        public.visitor.reset(token)


def test_rolling_hour_survives_utc_midnight(monkeypatch, visitor):
    now = 86400 - 5
    monkeypatch.setattr(public.time, "time", lambda: now)
    budget = public.CallBudget(public.Limits(2, 3, 2000, 512, 3, 20))
    budget.check(reserve=True)
    now += 1
    budget.check(reserve=True)
    now += 5
    public.visitor.set(public.Visitor("another-session", "shared"))
    with pytest.raises(public.PublicLimit) as caught:
        budget.check(reserve=True)
    assert caught.value.code == "hour" and caught.value.retry_after == 3594
    now += 3594
    budget.check(reserve=True)
    public.visitor.set(public.Visitor("third", "different"))
    budget.check(reserve=True)
    budget.check(reserve=True)
    with pytest.raises(public.PublicLimit) as caught:
        budget.check(reserve=True)
    assert caught.value.code == "day" and caught.value.retry_after == 86400 - 3595


def test_concurrent_visitors_cannot_overspend():
    budget = public.CallBudget(public.Limits(10, 15, 2000, 512, 3, 20))

    def reserve(index):
        key = str(index % 2)
        public.visitor.set(public.Visitor(key, key))
        try:
            budget.check(reserve=True)
            return key
        except public.PublicLimit:
            return None

    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(reserve, range(60)))
    assert results.count(None) == 45
    assert all(results.count(key) <= 10 for key in ("0", "1"))


def test_custom_limits_and_missing_identity(monkeypatch):
    monkeypatch.setenv("AGENTSENTINEL_MAX_PROMPT_CHARS", "7")
    monkeypatch.setenv("AGENTSENTINEL_TIMEOUT_SECONDS", "12")
    budget = public.CallBudget(public.Limits.from_env())
    monkeypatch.setattr(public, "budget", budget)
    assert budget.limits.timeout == 12
    public.check_prompt("123", "4567")
    with pytest.raises(public.PublicLimit, match="too long"):
        public.check_prompt("1234", "5678")
    with pytest.raises(public.PublicLimit, match="session"):
        budget.check(reserve=True)
    monkeypatch.setenv("AGENTSENTINEL_MAX_ITERATIONS", "0")
    with pytest.raises(ValueError, match="MAX_ITERATIONS"):
        public.Limits.from_env()
