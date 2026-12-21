"""Keeps live LLM calls inside Groq's free limits. In memory only: counters restart when the app restarts."""
from __future__ import annotations

import threading
import time
import unicodedata
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .llm import LLMClient, LLMError, LLMRateLimitError

MAX_QUESTION_CHARS = 300
QUESTIONS_PER_SESSION = 5
# Measured with the gpt-oss tokenizer on 1,500 random top-3 prompts from this corpus: median 4.1 characters per token,
# 98% above 3.1; longest prompt 4,338 tokens. So 3.1 is conservative and no top-3 prompt exceeds the minute budget.
CHARS_PER_TOKEN = 3.1
TYPICAL_RESERVED_TOKENS = 5300  # typical top-3 prompt estimate + maximum output: what a new call must fit
TYPICAL_USED_TOKENS = 4200      # typical real usage; for the "questions left today" estimate


def estimate_tokens(system: str, user: str, max_output_tokens: int) -> int:
    return int((len(system) + len(user)) / CHARS_PER_TOKEN) + 1 + max_output_tokens


def normalise_question(q: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", q).casefold().split()).rstrip(" ?.!")


def format_wait(seconds: float) -> str:
    s = max(1, int(seconds + 0.999))
    if s < 90:
        return f"{s} seconds"
    if s < 5400:
        return f"{round(s / 60)} minutes"
    return f"{s // 3600} h {s % 3600 // 60} min"


@dataclass
class Limits:
    requests_per_minute: int = 8
    tokens_per_minute: int = 7000
    requests_per_day: int = 90
    tokens_per_day: int = 180_000


class BudgetExceeded(LLMError):
    """A call was not made. `wait_s` = seconds until it is possible (None: this prompt never fits)."""

    def __init__(self, message: str, wait_s: float | None):
        super().__init__(message)
        self.wait_s = wait_s


class Budget:
    """Rolling-minute and UTC-day limits on requests and tokens, shared by all visitors of one app process."""

    def __init__(self, limits: Limits | None = None, clock=time.time):
        self.limits = limits or Limits()
        self.clock = clock
        self._lock = threading.RLock()
        self._window: deque[list] = deque()   # [time, tokens]
        self._day = None
        self._day_requests = self._day_tokens = 0
        self._blocked_until = 0.0

    def _roll(self, now: float) -> None:
        while self._window and self._window[0][0] <= now - 60:
            self._window.popleft()
        day = datetime.fromtimestamp(now, timezone.utc).date()
        if day != self._day:
            self._day, self._day_requests, self._day_tokens = day, 0, 0

    @staticmethod
    def _until_midnight(now: float) -> float:
        d = datetime.fromtimestamp(now, timezone.utc)
        return ((d + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0) - d).total_seconds()

    def wait_seconds(self, tokens: int = TYPICAL_RESERVED_TOKENS) -> float | None:
        """0 = a call of this size is allowed now; otherwise the wait; None = it can never fit in one minute."""
        with self._lock:
            now, lim = self.clock(), self.limits
            self._roll(now)
            if tokens > lim.tokens_per_minute:
                return None
            if self._day_requests >= lim.requests_per_day or self._day_tokens + tokens > lim.tokens_per_day:
                return self._until_midnight(now)
            wait = max(0.0, self._blocked_until - now)
            n, used = len(self._window), sum(t for _, t in self._window)
            for t0, tok in self._window:   # oldest first: free up entries until the call fits
                if n < lim.requests_per_minute and used + tokens <= lim.tokens_per_minute:
                    break
                wait = max(wait, t0 + 60 - now)
                n, used = n - 1, used - tok
            return wait

    def reserve(self, tokens: int) -> list:
        with self._lock:
            wait = self.wait_seconds(tokens)
            if wait is None:
                raise BudgetExceeded("The passages for this question are too long for the free per-minute limit.", None)
            if wait > 0:
                raise BudgetExceeded(f"The free live limit is used up for now. Next live question possible in about "
                                     f"{format_wait(wait)}.", wait)
            entry = [self.clock(), tokens]
            self._window.append(entry)
            self._day_requests += 1
            self._day_tokens += tokens
            return entry

    def settle(self, entry: list, actual_tokens: int) -> None:
        """Replace the estimate with the usage the provider reported."""
        with self._lock:
            self._roll(self.clock())
            if datetime.fromtimestamp(entry[0], timezone.utc).date() == self._day:
                self._day_tokens += actual_tokens - entry[1]
            entry[1] = actual_tokens

    def block_for(self, seconds: float) -> None:
        with self._lock:
            self._blocked_until = max(self._blocked_until, self.clock() + seconds)

    def questions_left_today(self) -> int:
        with self._lock:
            self._roll(self.clock())
            return max(0, min(self.limits.requests_per_day - self._day_requests,
                              (self.limits.tokens_per_day - self._day_tokens) // TYPICAL_USED_TOKENS))


class BudgetedLLM:
    """Wraps a client so that every call is checked against the budget first. `called` = a request was sent."""

    def __init__(self, inner: LLMClient, budget: Budget):
        self.inner, self.budget = inner, budget
        self.model = inner.model
        self.last_usage: dict = {}
        self.called = False
        self.denied: BudgetExceeded | None = None

    def generate(self, system: str, user: str) -> str:
        try:
            entry = self.budget.reserve(estimate_tokens(system, user, self.inner.max_output_tokens))
        except BudgetExceeded as e:
            self.denied = e
            raise
        self.called = True
        try:
            text = self.inner.generate(system, user)
        except LLMRateLimitError as e:
            self.budget.settle(entry, 0)
            self.budget.block_for(e.retry_after or 60)
            raise
        finally:
            self.last_usage = dict(self.inner.last_usage)
            if self.last_usage.get("total_tokens"):
                self.budget.settle(entry, self.last_usage["total_tokens"])
        return text


class AnswerCache:
    """Answers to identical (normalised) questions, shared by all visitors."""

    def __init__(self, max_items: int = 500):
        self.max_items = max_items
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, question: str) -> dict | None:
        with self._lock:
            return self._items.get(normalise_question(question))

    def put(self, question: str, result: dict) -> None:
        with self._lock:
            self._items[normalise_question(question)] = result
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
