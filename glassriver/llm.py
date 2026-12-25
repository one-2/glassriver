"""Calls to any OpenAI-compatible chat endpoint (local vLLM now, a cloud API
later). JSON output is constrained by a JSON schema; vLLM enforces it with
guided decoding, and the reply is parsed and checked again here regardless.

Optional endpoint keys (config.yaml). Each one is off unless the endpoint sets it. bench/opt_bench.py
measures each one on a model before an endpoint turns it on.

  prompt_cache: marker   put an Anthropic-style cache_control marker on the fixed system text
  answer_cache: <dir>    store answers and reuse them for identical requests at temperature 0
  think_tokens: <n>      local vLLM thinking model: think for at most n tokens, then answer (client side, two calls when cut)
  thinking_budget: <n>   local vLLM thinking model: send `thinking_token_budget` n (server side, one call). The server needs
                         --reasoning-parser and/or --reasoning-config (docs.vllm.ai/en/latest/features/reasoning_outputs.html,
                         "Thinking Budget Control"). If it answers HTTP 400, the client switches to think_tokens (n when unset).
  strict_json: false     send no response_format (default: the JSON schema is sent)
  extra_body: {...}      merged into each request (reasoning cap, provider pin, chat_template_kwargs)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from importlib import resources
from typing import Any, Awaitable, Callable, Iterable, TypeVar

import httpx

from . import serving
from .ledger import Budget, BudgetExceeded, get_budget, spend  # noqa: F401 - callers import them from here

T = TypeVar("T")
R = TypeVar("R")


def prompt(name: str) -> str:
    """A prompt or rubric file from glassriver/prompts/."""
    return resources.files("glassriver.prompts").joinpath(name).read_text()


def scope_with_interp() -> str:
    """scope.md plus the interpretability block (scope_interp.md). The block applies only to rows with
    `interp` set. The gate keeps scope.md alone, so it admits no more papers."""
    return prompt("scope.md") + "\n" + prompt("scope_interp.md")


def fill(name: str, **values: str) -> str:
    """A prompt with {placeholders} replaced. Not str.format: the prompts
    contain literal braces (LaTeX, JSON examples)."""
    text = prompt(name)
    for k, v in values.items():
        text = text.replace("{" + k + "}", v)
    return text


CONTEXT_MARGIN = 512
CHARS_PER_TOKEN = 2.5
MIN_OUT_TOKENS = 256
PARSE_RETRIES = 1  # An answer that does not parse is asked again at most once: a retry repeats the whole generation.
PARSE_RETRY_TEMPERATURE = 0.6  # Temperature 0 gives the same text again. A retry samples. (Assumed value, not measured.)
CONNECT_RETRIES = 8  # waits of 5, 10, 20, 40, 60, 60, 60, 60 s (about 5 min) while the server restarts


# Failures after the request went out: the provider may still bill it. A connect error or a connect, write or pool timeout is not here.
SENT_FAILURES = (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError)

THINK_END = "</think>"
THINK_TAG = re.compile(r"</?think>")
THINK_CLOSE = "\n\nI have used my thinking budget. I give the JSON object now.\n" + THINK_END + "\n\n"


class NoReply(RuntimeError):
    """The last attempt got no answer (timeout or transport error). The item was not judged."""


class Deferred(Exception):
    """The item was not sent: the run passed its deadline."""


class ServerDown(NoReply):
    """No connection to the server, also after CONNECT_RETRIES. The client sends nothing more."""


class BadAnswer(Exception):
    """The reply text is not the JSON the schema asks for."""


@dataclass
class Answer:
    """One parsed answer and what it took. Token and USD totals cover every HTTP call of the answer, retries included.
    `cached_tokens` is None when the server does not report it. `usd` is the billed cost when the server reports it,
    else tokens times the configured price (a measurement). `booked` is what the ledger and cap count: see spend().
    A read timeout or read error books the worst case of the call, and `estimated` records that part."""

    data: Any = None
    raw: str | None = None  # the text of the last reply, before parsing (set even when parsing fails)
    prompt_tokens: int = 0
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    completion_tokens: int = 0
    reasoning_tokens: int | None = None
    usd: float = 0.0
    booked: float = 0.0
    estimated: float = 0.0  # the part of `booked` that is a guess: a call that timed out may still be billed
    usd_reported: bool = False
    seconds: float = 0.0
    calls: int = 0
    provider: str | None = None
    stored: bool = False  # True when the answer came from the answer cache and no request was sent.
    errors: list = field(default_factory=list)

    def add(self, usage: dict, price: list, worst: float = 0.0) -> float:
        """Add one response's usage. Returns that response's USD. `worst` is booked when the usage is missing."""
        prompt, completion = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        for attr, group, key in (("cached_tokens", "prompt_tokens_details", "cached_tokens"),
                                 ("cache_write_tokens", "prompt_tokens_details", "cache_write_tokens"),
                                 ("reasoning_tokens", "completion_tokens_details", "reasoning_tokens")):
            value = (usage.get(group) or {}).get(key)
            if value is not None:
                setattr(self, attr, (getattr(self, attr) or 0) + value)
        if usage.get("cost") is not None:
            usd, self.usd_reported = float(usage["cost"]), True
        else:
            usd = (prompt * price[0] + completion * price[1]) / 1e6
        self.usd += usd
        self.booked += spend(usage, price, worst)
        return usd


class Client:
    def __init__(self, ep: dict, timeout: float = 300.0):
        self.model = ep["model"]
        self.price = ep.get("usd_per_m", [0, 0])
        self.budget: Budget | None = ep.get("budget")
        self.extra = ep.get("extra_body") or {}
        self.log = ep.get("call_log")  # JSONL path: one line per HTTP call
        self.max_model_len = ep.get("max_model_len")  # server context; caps max_tokens by prompt size
        self.prompt_cache = ep.get("prompt_cache")
        self.answer_cache = ep.get("answer_cache")
        self.think_tokens = ep.get("think_tokens")
        self.thinking_budget = ep.get("thinking_budget")  # server-side cap; None once the server refuses it
        self.answers, self.run_log = 0, None  # one log line per client: see aclose()
        self.stats_file = Path(ep["call_log"]).parent / "serve_stats.jsonl" if ep.get("call_log") else None
        self.strict_json = ep.get("strict_json", True)
        self.base_url = ep["base_url"]
        # base_url may name several servers of one model, separated by "|". Requests go round-robin.
        self.pool = [
            httpx.AsyncClient(base_url=u.strip().rstrip("/"), headers={"Authorization": f"Bearer {ep['api_key']}"}, timeout=timeout)
            for u in ep["base_url"].split("|")
        ]
        self.turn = 0
        self.down = ""  # set when the server stays unreachable: every later call fails at once

    def cap_tokens(self, system: str, user: str, max_tokens: int, keep: int = 0) -> int:
        """max_tokens that fits the context: prompt + max_tokens <= max_model_len - margin.

        The prompt size is estimated at 2.5 characters per token (conservative for tables).
        `keep` tokens stay free on top of the prompt. Without `max_model_len` on the endpoint, max_tokens is unchanged."""
        if not self.max_model_len:
            return max_tokens
        room = self.max_model_len - CONTEXT_MARGIN - keep - int((len(system) + len(user)) / CHARS_PER_TOKEN)
        return min(max_tokens, max(MIN_OUT_TOKENS, room))  # never more than asked

    async def json(
        self, system: str, user: str, schema: dict, name: str, max_tokens: int = 4096
    ) -> Any:
        return (await self.complete(system, user, schema, name, max_tokens)).data

    async def complete(
        self, system: str, user: str, schema: dict, name: str, max_tokens: int = 4096
    ) -> Answer:
        """Like json(), and also returns the token, cost and time figures of the answer.
        Put the fixed text in `system`: servers cache a shared prompt prefix, not a shared suffix."""
        # The cap comes before the body, the cache key and the worst-case cost. With think_tokens, the
        # second call carries the thinking in its prompt, so that room is kept free too.
        if self.down:
            raise ServerDown(self.down)
        if self.run_log is None:
            self.run_log = serving.RunLog(f"llm {self.model}", self.base_url)  # The clock and the cache counters start at the first call.
        answer_max = max_tokens
        # With thinking_budget the one call holds the thinking and the answer, so max_tokens covers both.
        max_tokens = self.cap_tokens(system, user, max_tokens + (self.thinking_budget or 0), self.think_tokens or 0)
        # An empty system text is sent as before. With prompt_cache set it is left out, and then there is no
        # marker: a marker marks the fixed text only, never the per-item user text.
        messages = [{"role": "system", "content": system}] if system or not self.prompt_cache else []
        messages.append({"role": "user", "content": user})
        if self.prompt_cache == "marker" and system:
            fixed = messages[0]
            messages[0] = {**fixed, "content": [{"type": "text", "text": fixed["content"],
                                                 "cache_control": {"type": "ephemeral"}}]}
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            **self.extra,
            **self._body_extra(),
        }
        if self.thinking_budget:
            body["thinking_token_budget"] = self.thinking_budget
        if self.prompt_cache:
            body.setdefault("usage", {"include": True})  # the response then carries cached tokens and the billed cost
        if self.strict_json:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema, "strict": True},
            }
        stored = self._stored_path(body)  # Before the priority: a cached answer does not depend on it.
        body = serving.with_priority(body, self.base_url)  # A caller-set priority stays only on a `priority` server.
        if stored and stored.exists():
            try:
                return Answer(data=json.loads(stored.read_text())["data"], stored=True)
            except (OSError, ValueError, KeyError):
                pass  # A broken entry is asked again and written again.
        # Worst case: ~3 chars per input token (conservative), full max_tokens out. A cache write costs 1.25x.
        write = 1.25 if self.prompt_cache else 1.0
        worst = (
            (len(system) + len(user) + len(json.dumps(schema))) / 3 * self.price[0] * write
            + (max_tokens + (self.think_tokens or 0)) * self.price[1]
        ) / 1e6
        answer = Answer()
        start = time.monotonic()
        last: Exception | None = None
        down = 0  # connect failures: the server is restarting. Wait; this is not a model error.
        attempt = -1
        unparsed = 0  # replies that were not the JSON asked for
        while attempt < 2:
            attempt += 1
            wait = 0
            while self.budget:
                try:
                    self.budget.reserve(worst)
                    break
                except BudgetExceeded:
                    if self.budget.reserved > 0 and self.budget.can_afford_eventually(worst):
                        await asyncio.sleep(0.1)
                        continue
                    raise
            before, guessed = answer.booked, answer.estimated
            try:
                http = self.pool[self.turn % len(self.pool)]
                self.turn += 1
                if self.think_tokens and "thinking_token_budget" not in body:
                    choice = await self._bounded(http, body, name, answer, worst)
                else:
                    choice = await self._post(http, body, name, answer, worst)
                if choice.get("finish_reason") == "length":
                    # Runaway output. A retry would bill the same again.
                    raise RuntimeError(f"{name}: output hit max_tokens={body['max_tokens']}")
                try:
                    text = choice["message"]["content"]
                    answer.raw = text if isinstance(text, str) else None
                    answer.data = json.loads(_strip_fence(text)) if self.strict_json else _find_json(text, schema)
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    raise BadAnswer(f"{type(e).__name__}: {str(e)[:150]}") from None
                answer.seconds = time.monotonic() - start
                self.answers += 1
                if stored:
                    self._store(stored, answer.data)
                return answer
            except BadAnswer as e:
                last = e
                unparsed += 1
                answer.errors.append("BadAnswer")
                self._log(name, None, None, f"BadAnswer: {e}")
                if unparsed > PARSE_RETRIES:
                    break  # Each retry bills the whole generation again.
                body = {**body, "temperature": PARSE_RETRY_TEMPERATURE}  # Temperature 0 repeats the same text.
            except httpx.HTTPStatusError as e:
                last = e
                answer.errors.append(f"HTTP {e.response.status_code}")
                self._log(name, None, None, f"HTTP {e.response.status_code}: {e.response.text[:300]}")
                if "thinking_token_budget" in body and serving.budget_unsupported(e.response.status_code, e.response.text):
                    # The server runs without a reasoning parser. Bound the thinking on the client instead.
                    self.think_tokens = self.think_tokens or self.thinking_budget
                    self.thinking_budget = None
                    body = {k: v for k, v in body.items() if k != "thinking_token_budget"}
                    body["max_tokens"] = max_tokens = self.cap_tokens(system, user, answer_max, self.think_tokens or 0)
                    attempt -= 1  # the refusal does not use one of the 3 model attempts
                    continue
                if e.response.status_code not in (408, 429) and e.response.status_code < 500:
                    break  # 4xx (402 no credit, 400 bad request): retrying cannot help
                await asyncio.sleep(2**attempt)
            except RuntimeError:
                raise
            except httpx.ConnectError as e:
                last = e
                answer.errors.append("ConnectError")
                self._log(name, None, None, f"ConnectError: {str(e)[:200]}")
                if down < CONNECT_RETRIES:
                    down += 1
                    attempt -= 1  # does not use one of the 3 model attempts
                    wait = min(60, 5 * 2 ** (down - 1))  # slept below, with no reservation in the ledger
                else:
                    await asyncio.sleep(2**attempt)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                last = e
                answer.errors.append(type(e).__name__)
                self._log(name, None, None, f"{type(e).__name__}: {str(e)[:200]}")
                await asyncio.sleep(2**attempt)
            finally:
                if self.budget:
                    # The server answered without usage, or the read timed out: _post booked the worst case.
                    # An error status or a failed connection books 0.
                    self.budget.settle(worst, answer.booked - before, answer.estimated - guessed)
            if wait:
                await asyncio.sleep(wait)
        if isinstance(last, httpx.ConnectError):
            self.down = f"model server unreachable at {self.base_url}: {last}"
            raise ServerDown(self.down)
        if isinstance(last, httpx.TransportError):
            raise NoReply(f"{name}: {type(last).__name__}: {last}")
        raise RuntimeError(f"{name}: {last}")

    async def _post(self, http, body: dict, name: str, answer: Answer, worst: float) -> dict:
        """One HTTP call. Adds its usage to `answer` and returns the first choice."""
        try:
            r = await http.post("/chat/completions", json=body)
        except SENT_FAILURES:
            # The request reached the server and no complete answer came back. The provider may still bill it.
            answer.booked += worst
            answer.estimated += worst
            raise
        r.raise_for_status()
        try:
            data = r.json()
        except ValueError:
            answer.booked += worst  # the server answered, so it may have billed
            raise
        usage = data.get("usage") or {}
        answer.calls += 1
        answer.add(usage, self.price, worst)
        answer.provider = data.get("provider") or answer.provider
        choice = data["choices"][0]
        self._log(name, usage, choice.get("finish_reason"), None)
        return choice

    async def _bounded(self, http, body: dict, name: str, answer: Answer, worst: float) -> dict:
        """At most `think_tokens` of thinking, then the answer (local vLLM without a reasoning parser).
        Call 1 has no response_format: guided decoding would forbid the thinking. If call 1 is cut, call 2 closes
        the thinking and continues the same turn. Only text after the last </think> is the answer."""
        free = {k: v for k, v in body.items() if k != "response_format"}
        first = await self._post(http, {**free, "max_tokens": self.think_tokens}, name, answer, worst)
        message = first["message"]
        text = message.get("content") or ""
        if first.get("finish_reason") != "length":
            return {**first, "message": {**message, "content": text.rsplit(THINK_END, 1)[-1]}}
        thinking = message.get("reasoning_content") or message.get("reasoning") or text
        # The chat template cuts the turn at a think tag, and the server then refuses to continue it (HTTP 400).
        turn = {"role": "assistant", "content": THINK_TAG.sub(" ", thinking).rstrip() + THINK_CLOSE}
        return await self._post(http, {**body, "messages": [*body["messages"], turn],
                                       "continue_final_message": True, "add_generation_prompt": False}, name, answer, worst)

    def _body_extra(self) -> dict:
        """Fields added to each request. Empty here. A subclass can add a field that differs for every request."""
        return {}

    def _stored_path(self, body: dict) -> Path | None:
        """The answer cache file of this request, or None when the request is not cached."""
        if not self.answer_cache or body.get("temperature") != 0 or os.environ.get("GLASSRIVER_ANSWER_CACHE") == "0":
            return None
        key = json.dumps([self.base_url, self.think_tokens, body], sort_keys=True)
        return Path(self.answer_cache) / (hashlib.sha256(key.encode()).hexdigest() + ".json")

    def _store(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"model": self.model, "data": data}))
        tmp.replace(path)

    async def chat(self, body: dict, max_tokens_cap: int = 4096) -> dict:
        """One free-form chat completion under the same budget as json().

        `body` is an OpenAI chat request from a tool such as Inspect. The model
        is forced to this client's model, `stream` is off, and max_tokens is
        capped at `max_tokens_cap`. Returns the upstream reply as a dict. A call
        that could pass the cap raises BudgetExceeded and sends nothing. The
        spend is the larger of the token price and the cost the API reports, or
        the worst case when the reply reports neither. A read timeout or a read error books the
        worst case too, as an estimate: the provider may still bill the request."""
        body = dict(body, model=self.model, stream=False, **self.extra)
        body.pop("stream_options", None)
        body["max_tokens"] = min(int(body.get("max_tokens") or max_tokens_cap), max_tokens_cap)
        body.pop("max_completion_tokens", None)
        body = serving.with_priority(body, self.base_url)  # A caller-set priority stays only on a `priority` server.
        body["usage"] = {"include": True}  # OpenRouter then reports the billed cost
        worst = (len(json.dumps(body["messages"])) / 3 * self.price[0] + body["max_tokens"] * self.price[1]) / 1e6
        last: Exception | None = None
        for attempt in range(3):
            while self.budget:
                try:
                    self.budget.reserve(worst)
                    break
                except BudgetExceeded:
                    if self.budget.reserved > 0 and self.budget.can_afford_eventually(worst):
                        await asyncio.sleep(0.1)
                        continue
                    raise
            actual = guessed = 0.0
            try:
                http = self.pool[self.turn % len(self.pool)]
                self.turn += 1
                try:
                    r = await http.post("/chat/completions", json=body)
                except SENT_FAILURES:
                    actual = guessed = worst  # the request reached the server, which may still bill it
                    raise
                r.raise_for_status()
                actual = worst  # the server answered: without usage, book the worst case
                data = r.json()
                u = data.get("usage") or {}
                actual = spend(u, self.price, worst)
                self._log("chat", u, (data.get("choices") or [{}])[0].get("finish_reason"), None)
                return data
            except httpx.HTTPStatusError as e:
                last = e
                self._log("chat", None, None, f"HTTP {e.response.status_code}: {e.response.text[:300]}")
                if e.response.status_code not in (408, 429) and e.response.status_code < 500:
                    break
                await asyncio.sleep(2**attempt)
            except (httpx.HTTPError, ValueError) as e:
                last = e
                self._log("chat", None, None, f"{type(e).__name__}: {str(e)[:200]}")
                await asyncio.sleep(2**attempt)
            finally:
                if self.budget:
                    self.budget.settle(worst, actual, guessed)
        raise RuntimeError(f"chat: {last}")

    def _log(self, name, usage, finish, error) -> None:
        if not self.log:
            return
        Path(self.log).parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a") as f:
            f.write(json.dumps({"model": self.model, "call": name, "usage": usage,
                                "finish": finish, "error": error}) + "\n")

    async def aclose(self) -> None:
        for http in self.pool:
            await http.aclose()
        if self.run_log is not None and self.answers:
            # One line per client (GR 61): answers per hour and the prefix cache hit rate, so a later run shows what a change gained.
            record = self.run_log.finish(self.answers)
            if self.stats_file:
                try:
                    self.stats_file.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.stats_file, "a") as f:
                        f.write(json.dumps({**record, "model": self.model, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
                except OSError:
                    pass
            self.run_log = None
            self.answers = 0


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text


def _find_json(text: str, schema: dict) -> Any:
    """The JSON object in a reply that no response_format constrained: it can follow thinking text or sit in prose."""
    text = _strip_fence(text.rsplit(THINK_END, 1)[-1])
    decoder = json.JSONDecoder()
    for found in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, found.start())
        except ValueError:
            continue
        if isinstance(value, dict) and set(schema.get("required", [])) <= value.keys():
            return value
    raise ValueError("no JSON object with the required keys")


async def gather_bounded(
    items: Iterable[T], fn: Callable[[T], Awaitable[R]], limit: int
) -> list[tuple[T, R | BaseException]]:
    """Run fn over items, at most `limit` at once. Errors are returned, not raised, except ServerDown:
    it is raised after all items end. Work that `fn` saved itself stays saved."""
    sem = asyncio.Semaphore(limit)

    async def one(item: T):
        async with sem:
            try:
                return item, await fn(item)
            except Exception as e:  # noqa: BLE001 - one bad paper must not stop a backfill
                return item, e

    done = await asyncio.gather(*(one(i) for i in items))
    for _, out in done:
        if isinstance(out, ServerDown):
            raise out
    return done
