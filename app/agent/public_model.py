"""Lazy-loaded transport policy shared by the public agent, judge and explanations."""

import litellm
from langchain_litellm import ChatLiteLLM

from app.core import public


class PublicChatModel(ChatLiteLLM):
    def completion_with_retry(self, run_manager=None, **kwargs):
        # One synchronous attempt only. The caller decides whether to try again.
        budget = public.budget
        budget.check(reserve=True)
        kwargs.update(max_tokens=budget.limits.output_tokens, timeout=budget.limits.timeout,
                      max_retries=0, num_retries=0)
        try:
            return self.client.completion(**kwargs)
        except litellm.RateLimitError:
            raise public.PublicLimit("provider") from None
        except (litellm.Timeout, TimeoutError):
            raise public.PublicLimit("timeout", 504) from None
