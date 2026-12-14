---
name: session-handoff
description: Hand a rich interactive session over to a fresh session without losing what the user said, what was decided and why, what was rejected, and what was still uncertain. Writes a layered handoff (short front page, the user's words verbatim from the transcript, decisions, hypotheses, open threads, links back into the transcript) and tells the successor how to check its understanding. Use when the user asks for a handoff, when an interactive session nears its context limit, or when switching a long conversation to a new session or folder. Not for lane workers reporting back (thin-worker-brief) or keeper coordinators (campaign-orchestration). Triggers on "write a handoff", "hand over", "handoff so I can start", "we're running out of context", "continue in a new session", "fresh session", "resume from the handoff".
---

# Session handoff

A lane report or keeper handover passes on *state*: what runs, who owns it, what it waits on. An
interactive session holds more than state, and that is what gets lost: the user's exact
instructions and corrections, decisions and their reasons, options tried and rejected, and what
the session suspected but had not confirmed. The 400-word cap for worker reports does not apply
here. Length is not the risk; paraphrase and omission are. In a blind test on two real sessions
(6 Nov 2026), successors answered 29 and 26 of 30 continuation questions from this format, against
14 and 12 from a 400-word handoff, which left about half of them "unknown".

## Handoff or compact?

- **Same work, same folder, nothing changing:** `/compact` with a focus line ("keep every user
  instruction verbatim, the open decisions and the lane list") is usually enough. The transcript
  stays the same session, so nothing is lost for good.
- **Hand off** when the work moves to another folder or topic, the user wants a fresh session, or
  repeated compactions have blurred the early decisions.

## Writing the handoff

1. **Move lasting facts to their homes first.** Project rulings, people and outreach, feedback
   items, memory-worthy facts and design decisions belong in the project's own documents (ledger,
   OWNER-RULINGS, FB tracker, memory, docs). The handoff points to them; it does not become a
   second copy that drifts.
2. **Pull the record.** Run
   `python3 ~/src/limbic/skills/session-handoff/scripts/handoff_extract.py > <handoff-name>.record.md`
   in the session's folder (it finds the current session; pass a session id otherwise). It lists
   every user message verbatim with its local time (including messages typed while the assistant was
   working), files edited, commits and agents. Save it next
   to the handoff. Do not edit it. When the user pasted files (Codex keeps only a path under
   `~/.codex/attachments`), add `--pasted <folder next to the handoff>` so their content survives.
   An orchestrating thread's subagents are listed by task family; give their state in "Open threads".
3. **Write the handoff** as `SESSION-HANDOFF-<YYYYMMDD-HHMM>-<topic>.md` in the project's state or
   docs folder. Never put `HANDOVER` in the name: lane-keeper treats `*HANDOVER*.md` as its own
   coordinator chain. Sections, in this order:
   - **Front page** (at most 600 words): the goal in the user's terms, where things stand,
     the next concrete step, and what the user is waiting for.
   - **The user's instructions and preferences.** Quote, do not paraphrase, each one still in
     force, with its timestamp. Include corrections ("not X, Y") and anything said with emphasis
     or frustration. Mark what was later superseded.
   - **Decisions and reasons,** including what was tried and rejected and why. A successor that
     does not know an option was rejected will propose it again.
   - **Working understanding.** What the session believed but had not verified, and open
     questions it meant to ask. Label these as unconfirmed. Include searches that found nothing
     ("searched his notes for X: no hits"): the record shows only what the user said, so without
     this line a successor reads the question as answered.
   - **Open threads,** each with its owner (lane, agent, the user) or the file it waits on.
   - **Where things are:** paths, branches, running processes, documents that hold the rest.
   - **Links into the transcript:** for each decision or instruction that matters, the timestamp
     to look it up with `handoff_extract.py <session> --at <timestamp>`.
   Leave out hashes, receipts and test logs unless the next step needs them; that bloat is what
   the 400-word rule was written against.
4. **Give the user the start line** for the new session, for example:
   `Read <path>/SESSION-HANDOFF-….md and its .record.md, then tell me in five lines what you understand before doing anything.`

## Starting from a handoff

1. Read the front page, then the record of the user's messages in full. It is verbatim and
   outranks the handoff's summary where they differ.
2. When something a decision rests on is unclear, look it up with `--at "<local time>"` rather than
   guessing or asking the user to repeat it. The lookup is a backstop; the handoff and record
   should already answer routine questions.
3. Before acting, reply with five lines: the goal, the next step, the instructions you will
   follow, what you understand to be undecided, and anything in the handoff that seemed
   inconsistent. The user corrects a wrong reading in one message instead of after an hour of work.

## Privacy

In `~/src/priv` and `~/src/heam` the handoff and record stay in that folder. Do not copy them
elsewhere or pass them to any index.
