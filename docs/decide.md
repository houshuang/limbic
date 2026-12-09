# `limbic.cerebellum.decide` — closed-set decisions with probabilities

Decision models answer fixed questions about an input with a probability for every option, instead of
generating text. Two providers share one request shape:

| Provider | Endpoint | Key | Model | Price |
|---|---|---|---|---|
| Gemini Decisions | `generativelanguage.googleapis.com/v1beta/decisions` | `GEMINI_API_KEY` (`x-goog-api-key`) | `gemini-decision-1` | ~$0.10/M input, output free |
| TypeSafe Jev | `api.typesafe.ai/v1/systemone` | `TYPESAFE_API_KEY` (Bearer) | `jev-latest` | $0.042/M input, output free |

Use one when the answer is a choice from a known set (format, genre, yes/no, a 0–3 score) over many items.
A call takes ~0.3 s and a few hundred tokens, so 80,000 items cost about $10. It cannot write: topics,
reasons and extraction still need a generative packet (`cerebellum.packet`).

```python
from limbic.cerebellum.decide import Question, run_decisions, expected_shares, label

qs = [Question("format", "What kind of programme is this?",
               {"news": "Daily news", "debate": "Panel debate", "concert": "A recorded concert"})]
dry = run_decisions(items, qs, project="nrk-wrapped", purpose="format")          # prices, no calls
rep = run_decisions(items, qs, project="nrk-wrapped", purpose="format",
                    max_calls=90_000, max_input_tokens=150_000_000, workers=8, execute=True)
expected_shares(rep["results"].values(), "format")   # expected counts from probabilities
label(rep["results"]["p1"].answers["format"], threshold=0.8, fallback="hold")
```

- **Validation is strict.** Every question answered, the choice one of its options, probabilities over
  exactly those options and within [0, 1]. Anything else is a `DecisionError` (ledgered as `rejected`,
  not cached), never a guess.
- **Cache and ledger** are the ones `calls.cached_call` uses: the response cache is keyed on the exact
  request bytes (so a rerun after a crash spends only on what is missing), and each billed call writes a
  `cost_log` row with `script="decide"`.
- **Budgets refuse.** `run_decisions` stops at `max_calls` or the next call that would cross
  `max_input_tokens`, and reports `remaining`. `execute=False` (the default) prices the batch.
- **Use the probabilities.** `expected_shares` sums them, which estimates "what share is X" better than
  counting hard labels, and `label(..., threshold)` turns low-confidence answers into holds.
- **The option list is the codebook.** The model can only choose what you offer: a debate programme
  classified with no debate option comes back as news. Include an `other` option and read its share.
- **Language.** Gemini Decisions handled Norwegian programme descriptions well (23 Nov 2026). Jev was
  fast but wrong on Norwegian commands in Polaris tests (12 Nov 2026); probe it before trusting it there.

## Raw API (when not going through `run_decisions`)

- **Gemini Decisions:** `POST https://generativelanguage.googleapis.com/v1beta/decisions`, header
  `x-goog-api-key: $GEMINI_API_KEY`, model `gemini-decision-1`. Body
  `{model, input, questions: {name: {type: "choice", instructions, criteria: {option: description}}}}`;
  reply `answers.<name>.{choice, confidence, probabilities}`. Reference client:
  Polaris `packages/server-ai/src/contextualShortcutDecision.ts` (PR 12888).
- **TypeSafe Jev** (jevai.net, docs.typesafe.ai): `POST https://api.typesafe.ai/v1/systemone`, Bearer key,
  models `jev-1.14.0`/`jev-latest`, question types choice/noul/score/box.
