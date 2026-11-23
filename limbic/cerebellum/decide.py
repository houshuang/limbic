"""`limbic.cerebellum.decide` — closed-set decisions with probabilities.

Decision models answer fixed questions about an input with a probability for
every option instead of generating text: Gemini Decisions (`gemini-decision-1`)
and TypeSafe Jev (`jev-latest`). They bill input tokens only and answer in
about 0.3 s, so a classification over tens of thousands of items costs a few
dollars. They cannot produce free text: topics, reasons and extraction still
need a generative packet.

    from limbic.cerebellum.decide import Question, run_decisions, expected_shares

    qs = [Question("format", "What kind of programme is this?",
                   {"news": "Daily news", "concert": "A recorded concert"})]
    report = run_decisions([("p1", card_text), ...], qs, project="nrk-wrapped",
                           purpose="format", max_calls=5000, execute=False)   # dry run prices it
    report = run_decisions(..., execute=True)
    expected_shares(report["results"].values(), "format")   # {"news": 812.4, "concert": 37.1}

Every reply is validated: each question answered, the choice one of its
options, probabilities over exactly those options. A reply that is off in any
way is a failure, never a guess. Responses go into the same response cache as
`calls.cached_call` (keyed on the exact request bytes) and every billed call
gets a `cost_log` row.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import calls
from .cost_log import cost_log

log = logging.getLogger(__name__)

# USD per input token; output is free on both providers.
PRICES = {
    "gemini-decision-1": 0.10 / 1_000_000,
    "jev-latest": 0.042 / 1_000_000,
    "jev-1.14.0": 0.042 / 1_000_000,
    "jev-1.13.0": 0.042 / 1_000_000,
}
DEFAULT_MODEL = {"gemini": "gemini-decision-1", "typesafe": "jev-latest"}
ENDPOINT = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/decisions",
    "typesafe": "https://api.typesafe.ai/v1/systemone",
}
# A conservative bytes-per-token ratio for pricing a dry run before any call;
# Norwegian and other non-English text tokenises worse than English.
BYTES_PER_TOKEN = 3.0
CACHE_VERSION = "decide-v1"


class DecisionError(RuntimeError):
    """The provider failed, or its reply did not answer every question validly."""


@dataclass(frozen=True)
class Question:
    """One closed-set question. `options` maps each answer key to its description."""

    name: str
    instructions: str
    options: Mapping[str, str]
    type: str = "choice"  # "choice" on both; TypeSafe also has "noul" and "score"

    def wire(self) -> dict:
        return {"type": self.type, "instructions": self.instructions, "criteria": dict(self.options)}


@dataclass
class Answer:
    choice: str
    probabilities: dict[str, float]
    confidence: float | None = None

    @property
    def probability(self) -> float:
        return self.probabilities.get(self.choice, 0.0)


@dataclass
class Decision:
    answers: dict[str, Answer]
    input_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False
    call_id: str | None = None
    raw: dict = field(default_factory=dict)


def request_body(provider: str, model: str, state: Any, questions: Sequence[Question]) -> dict:
    qs = {q.name: q.wire() for q in questions}
    if provider == "gemini":
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        return {"model": model, "input": text, "questions": qs}
    if provider == "typesafe":
        return {"model": model, "state": state, "questions": qs}
    raise ValueError(f"unknown decision provider {provider!r}")


def validate(questions: Sequence[Question], reply: Mapping[str, Any]) -> dict[str, Answer]:
    """The reply as `Answer`s, or `DecisionError` naming the first defect."""
    answers = reply.get("answers")
    if not isinstance(answers, Mapping):
        raise DecisionError("reply has no answers object")
    out = {}
    for q in questions:
        a = answers.get(q.name)
        if not isinstance(a, Mapping):
            raise DecisionError(f"question {q.name!r} not answered")
        choice, probs = a.get("choice"), a.get("probabilities")
        if choice not in q.options:
            raise DecisionError(f"question {q.name!r}: choice {choice!r} is not an option")
        if not isinstance(probs, Mapping) or set(probs) != set(q.options):
            raise DecisionError(f"question {q.name!r}: probabilities do not cover exactly the options")
        try:
            clean = {k: float(v) for k, v in probs.items()}
        except (TypeError, ValueError):
            raise DecisionError(f"question {q.name!r}: non-numeric probability") from None
        if any(not 0.0 <= v <= 1.0 for v in clean.values()):
            raise DecisionError(f"question {q.name!r}: probability outside [0, 1]")
        out[q.name] = Answer(choice=choice, probabilities=clean, confidence=a.get("confidence"))
    return out


def _input_tokens(provider: str, reply: Mapping[str, Any]) -> int | None:
    usage = reply.get("usage") or {}
    for key in ("total_input_tokens", "input_tokens"):
        if isinstance(usage.get(key), int):
            return usage[key]
    return None


def _api_key(provider: str) -> str:
    env = "GEMINI_API_KEY" if provider == "gemini" else "TYPESAFE_API_KEY"
    key = os.environ.get(env) or (os.environ.get("GOOGLE_AI_API_KEY") if provider == "gemini" else None)
    if not key:
        raise DecisionError(f"{env} is not set")
    return key


def _http_post(provider: str, body: bytes, timeout: int) -> dict:
    headers = {"Content-Type": "application/json"}
    if provider == "gemini":
        headers["x-goog-api-key"] = _api_key(provider)
    else:
        headers["Authorization"] = f"Bearer {_api_key(provider)}"
    delay = 2.0
    for attempt in range(5):
        req = urllib.request.Request(ENDPOINT[provider], data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=calls._ssl_context()) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < 4:
                retry = e.headers.get("Retry-After")
                time.sleep(float(retry) if retry and retry.isdigit() else delay)
                delay *= 2
                continue
            detail = e.read()[:300].decode("utf-8", "replace")
            raise DecisionError(f"HTTP {e.code} from {provider}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 4:
                time.sleep(delay)
                delay *= 2
                continue
            raise DecisionError(f"{provider} unreachable: {e}") from None
    raise DecisionError(f"{provider}: retries exhausted")


Transport = Callable[[str, bytes, int], dict]


def decide(
    state: Any, questions: Sequence[Question], *, project: str, purpose: str,
    provider: str = "gemini", model: str | None = None, cache: bool = True,
    cache_db_path: str | None = None, timeout: int = 60, transport: Transport | None = None,
    item_key: str | None = None,
) -> Decision:
    """One decision call: cache, provider, validation, ledger row."""
    model = model or DEFAULT_MODEL[provider]
    body = calls.canonical_bytes(request_body(provider, model, state, questions))
    key = hashlib.sha256(b"|".join([CACHE_VERSION.encode(), provider.encode(), body])).hexdigest()
    conn = calls._open(cache_db_path) if cache else None
    try:
        if conn is not None:
            row = conn.execute("SELECT result_json FROM call_cache WHERE cache_key = ?", (key,)).fetchone()
            if row:
                conn.execute("UPDATE call_cache SET hit_count = hit_count + 1, last_hit_at = ? WHERE cache_key = ?",
                             (time.time(), key))
                conn.commit()
                reply = json.loads(row[0])
                return Decision(answers=validate(questions, reply), input_tokens=_input_tokens(provider, reply) or 0,
                                cache_hit=True, raw=reply)
        reply = (transport or _http_post)(provider, body, timeout)
        tokens = _input_tokens(provider, reply)
        known = tokens is not None
        tokens = tokens if known else int(len(body) / BYTES_PER_TOKEN)
        cost = tokens * PRICES.get(model, PRICES[DEFAULT_MODEL[provider]])
        call_id = None
        try:
            call_id = cost_log.log(project=project, model=model, prompt_tokens=tokens, cost_usd=cost,
                                   script="decide", purpose=purpose,
                                   metadata={"provider": provider, "usage_known": known, "item": item_key}).id
        except Exception as failure:  # a billed reply must not be lost to the ledger
            log.warning("cost ledger write failed after a billed decision (%s): %s", purpose, failure)
        try:
            answers = validate(questions, reply)
        except DecisionError:
            if call_id:
                cost_log.record_outcome(call_id, "rejected", "invalid decision reply")
            raise
        if conn is not None:
            conn.execute(
                "INSERT OR REPLACE INTO call_cache (cache_key, project, purpose, model, transport, version,"
                " result_json, meta_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (key, project, purpose, model, f"decide:{provider}", CACHE_VERSION,
                 json.dumps(reply, ensure_ascii=False), json.dumps({"call_id": call_id}), time.time()))
            conn.commit()
        return Decision(answers=answers, input_tokens=tokens, cost_usd=cost, call_id=call_id, raw=reply)
    finally:
        if conn is not None:
            conn.close()


def is_cached(state: Any, questions: Sequence[Question], *, provider: str = "gemini",
              model: str | None = None, cache_db_path: str | None = None) -> bool:
    model = model or DEFAULT_MODEL[provider]
    body = calls.canonical_bytes(request_body(provider, model, state, questions))
    key = hashlib.sha256(b"|".join([CACHE_VERSION.encode(), provider.encode(), body])).hexdigest()
    conn = calls._open(cache_db_path)
    try:
        return conn.execute("SELECT 1 FROM call_cache WHERE cache_key = ?", (key,)).fetchone() is not None
    finally:
        conn.close()


def run_decisions(
    items: Iterable[tuple[str, Any]], questions: Sequence[Question], *, project: str, purpose: str,
    provider: str = "gemini", model: str | None = None, max_calls: int = 100,
    max_input_tokens: int = 5_000_000, workers: int = 4, execute: bool = False,
    cache_db_path: str | None = None, transport: Transport | None = None,
) -> dict[str, Any]:
    """Decide every item; budgets refuse rather than overrun. `execute=False` prices the batch.

    Returns {"results": {key: Decision}, "failures": {key: error}, "estimated_cost_usd",
    "cached", "calls", "input_tokens", "cost_usd", "stopped", "remaining"}.
    """
    model = model or DEFAULT_MODEL[provider]
    items = list(items)
    if len({k for k, _ in items}) != len(items):
        raise ValueError("item keys must be unique")
    price = PRICES.get(model, PRICES[DEFAULT_MODEL[provider]])
    est = {k: int(len(calls.canonical_bytes(request_body(provider, model, s, questions))) / BYTES_PER_TOKEN)
           for k, s in items}
    cached = {k for k, s in items if is_cached(s, questions, provider=provider, model=model,
                                               cache_db_path=cache_db_path)}
    uncached = [k for k, _ in items if k not in cached]
    report: dict[str, Any] = {
        "items": len(items), "cached": len(cached),
        "estimated_input_tokens": sum(est[k] for k in uncached),
        "estimated_cost_usd": round(sum(est[k] for k in uncached) * price, 4),
        "results": {}, "failures": {}, "calls": 0, "input_tokens": 0, "cost_usd": 0.0,
        "stopped": None, "remaining": 0,
    }
    if not execute:
        report["stopped"] = "dry run"
        report["remaining"] = len(items)
        return report

    admitted, budget_tokens, calls_left = [], 0, max_calls
    for k, s in items:
        if k in cached:
            admitted.append((k, s))
            continue
        if calls_left <= 0:
            report["stopped"] = f"max_calls={max_calls}"
            break
        if budget_tokens + est[k] > max_input_tokens:
            report["stopped"] = f"max_input_tokens={max_input_tokens}"
            break
        budget_tokens += est[k]
        calls_left -= 1
        admitted.append((k, s))
    report["remaining"] = len(items) - len(admitted)

    def one(pair):
        k, s = pair
        try:
            return k, decide(s, questions, project=project, purpose=purpose, provider=provider, model=model,
                             cache_db_path=cache_db_path, transport=transport, item_key=k), None
        except DecisionError as e:
            return k, None, str(e)

    with ThreadPoolExecutor(max(1, workers)) as pool:
        for k, d, err in pool.map(one, admitted):
            if err:
                report["failures"][k] = err
                continue
            report["results"][k] = d
            if not d.cache_hit:
                report["calls"] += 1
                report["input_tokens"] += d.input_tokens
                report["cost_usd"] += d.cost_usd
    report["cost_usd"] = round(report["cost_usd"], 6)
    report["stopped"] = report["stopped"] or "all items sent"
    return report


def expected_shares(decisions: Iterable[Decision], question: str,
                    weights: Mapping[int, float] | None = None) -> dict[str, float]:
    """Sum of probabilities per option across decisions: an expected count, not a vote count.

    `weights` (by position in `decisions`) scales each item, e.g. by airtime hours.
    """
    out: dict[str, float] = {}
    for i, d in enumerate(decisions):
        w = 1.0 if weights is None else weights.get(i, 0.0)
        for opt, p in d.answers[question].probabilities.items():
            out[opt] = out.get(opt, 0.0) + w * p
    return out


def label(answer: Answer, threshold: float, fallback: str | None = None) -> str | None:
    """The chosen option when its probability reaches `threshold`, else `fallback` (a hold)."""
    return answer.choice if answer.probability >= threshold else fallback
