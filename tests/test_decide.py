import json

import pytest

from limbic.cerebellum import decide as dec
from limbic.cerebellum.cost_log import CostLog
from limbic.cerebellum.decide import (Decision, DecisionError, Question, decide, expected_shares, label,
                                      run_decisions, validate)

QS = [Question("format", "What kind of programme?", {"news": "Daily news", "concert": "A concert"})]


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    fresh = CostLog(db_path=tmp_path / "costs.db")
    monkeypatch.setattr(dec, "cost_log", fresh)
    return fresh


@pytest.fixture
def cache_db(tmp_path):
    return str(tmp_path / "cache.db")


def reply(choice="news", probs=None, tokens=100):
    probs = probs or {"news": 0.9, "concert": 0.1}
    return {"answers": {"format": {"type": "choice", "choice": choice, "confidence": probs[choice],
                                   "probabilities": probs}},
            "usage": {"total_input_tokens": tokens}}


def counting(responses):
    sent = []

    def transport(provider, body, timeout):
        sent.append(json.loads(body))
        return responses[min(len(sent) - 1, len(responses) - 1)]
    transport.sent = sent
    return transport


def test_gemini_body_uses_input_and_criteria():
    body = dec.request_body("gemini", "gemini-decision-1", {"title": "Dagsrevyen"}, QS)
    assert body["model"] == "gemini-decision-1"
    assert json.loads(body["input"]) == {"title": "Dagsrevyen"}
    assert body["questions"]["format"] == {"type": "choice", "instructions": "What kind of programme?",
                                           "criteria": {"news": "Daily news", "concert": "A concert"}}


def test_typesafe_body_uses_state():
    body = dec.request_body("typesafe", "jev-latest", "tekst", QS)
    assert body["state"] == "tekst" and "input" not in body


@pytest.mark.parametrize("bad, why", [
    ({"answers": {}}, "not answered"),
    (reply(choice="opera", probs={"news": 0.5, "concert": 0.5, "opera": 0.0}), "not an option"),
    (reply(probs={"news": 1.0, "concert": 0.0}) | {"answers": {"format": {"choice": "news",
                                                                        "probabilities": {"news": 1.0}}}},
     "exactly the options"),
    ({"answers": {"format": {"choice": "news", "probabilities": {"news": 1.5, "concert": 0}}}}, "outside"),
])
def test_invalid_replies_are_refused(bad, why):
    with pytest.raises(DecisionError, match=why):
        validate(QS, bad)


def test_decide_caches_and_logs_once(ledger, cache_db):
    t = counting([reply(tokens=250)])
    a = decide("Dagsrevyen", QS, project="t", purpose="p", cache_db_path=cache_db, transport=t)
    b = decide("Dagsrevyen", QS, project="t", purpose="p", cache_db_path=cache_db, transport=t)
    assert len(t.sent) == 1
    assert a.answers["format"].choice == "news" and not a.cache_hit
    assert b.cache_hit and b.answers["format"].probability == pytest.approx(0.9)
    rows = ledger.query()
    assert len(rows) == 1
    assert rows[0]["prompt_tokens"] == 250
    assert rows[0]["cost_usd"] == pytest.approx(250 * 0.10 / 1_000_000)


def test_invalid_reply_is_ledgered_as_rejected_and_not_cached(ledger, cache_db):
    t = counting([{"answers": {}}, reply()])
    with pytest.raises(DecisionError):
        decide("x", QS, project="t", purpose="p", cache_db_path=cache_db, transport=t)
    assert ledger.query()[0]["outcome"] == "rejected"
    d = decide("x", QS, project="t", purpose="p", cache_db_path=cache_db, transport=t)
    assert not d.cache_hit and len(t.sent) == 2


def test_dry_run_prices_without_calling(ledger, cache_db):
    t = counting([reply()])
    r = run_decisions([("a", "x" * 300), ("b", "y" * 300)], QS, project="t", purpose="p",
                      cache_db_path=cache_db, transport=t)
    assert r["stopped"] == "dry run" and not t.sent
    assert r["estimated_cost_usd"] >= 0 and r["estimated_input_tokens"] > 200


def test_budget_refuses_rather_than_overruns(ledger, cache_db):
    t = counting([reply()])
    items = [(f"k{i}", f"text {i}") for i in range(5)]
    r = run_decisions(items, QS, project="t", purpose="p", cache_db_path=cache_db, transport=t,
                      max_calls=3, execute=True, workers=2)
    assert r["calls"] == 3 and r["remaining"] == 2 and r["stopped"] == "max_calls=3"
    # A rerun answers the first three from cache and spends only on the rest.
    r2 = run_decisions(items, QS, project="t", purpose="p", cache_db_path=cache_db, transport=t,
                       max_calls=10, execute=True)
    assert r2["cached"] == 3 and r2["calls"] == 2 and len(r2["results"]) == 5


def test_failures_are_reported_per_item(ledger, cache_db):
    t = counting([{"answers": {}}])
    r = run_decisions([("a", "x")], QS, project="t", purpose="p", cache_db_path=cache_db, transport=t,
                      execute=True)
    assert "a" in r["failures"] and not r["results"]


def test_expected_shares_and_label():
    ds = [Decision(answers=validate(QS, reply(probs={"news": 0.75, "concert": 0.25}))),
          Decision(answers=validate(QS, reply(choice="concert", probs={"news": 0.4, "concert": 0.6})))]
    assert expected_shares(ds, "format") == pytest.approx({"news": 1.15, "concert": 0.85})
    assert expected_shares(ds, "format", weights={0: 2.0, 1: 0.0}) == pytest.approx({"news": 1.5,
                                                                                     "concert": 0.5})
    assert label(ds[0].answers["format"], 0.7) == "news"
    assert label(ds[1].answers["format"], 0.7, fallback="hold") == "hold"
