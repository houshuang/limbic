---
name: scholarly-commentary
description: Build or audit passage-led scholarly readers, compare textual editions, trace competing interpretations and historical evidence to primary and secondary sources, or plan comprehensive commentary research. Searching archives and record series: archival-research.
---

# Scholarly commentary

Start with the existing reader, source register and open assignments. Preserve the reader's language, stable passage IDs, access restrictions and original files. Use the Limbic environment and its docs/scholarly-evidence.md for the data contract. Keep private scans, extracts and generated readers outside version control.

Use [scripts/evidence-python](scripts/evidence-python) as the Python interpreter when the skill comes from a separate Limbic worktree. It selects the matching evidence package without changing the global environment.

## Use what exists before writing a builder

The Wergeland reader (Dec 2026) rewrote five of these because it did not look; four have since moved
into Limbic from Aurispa's Peer Gynt code. Read the named file before writing the same thing. Paths are under `~/src`.

| Need | Where it already exists |
|---|---|
| NB item to per-edition inventory, ALTO lines, page images | national-library skill, `scripts/nb_inventory.py` |
| Page text from scans | smart-ocr skill (`smart_ocr.py`, then `export_pages.py`) |
| Anchors, claims, relations, change report, source dispositions | `limbic.evidence` (this skill) |
| Curated records as sharded JSONL with declared kinds and references; SQLite as a throwaway view | `limbic.evidence.store` (reads Aurispa's `schema.json` as it is) |
| Frozen witnesses with hashes and a `check` command | `limbic.evidence.freeze`, `python -m limbic.evidence freeze write\|check` (from Aurispa's `source_freeze.py`) |
| Image checks that go stale when text or image changes; reversible corrections bound to a source hash | `limbic.evidence.transcription` (`attest`, `status`, `apply_overlay`); protocol in `aurispa/peer-gynt/work/TRANSCRIPTION-PROTOCOL.md` |
| Two versions aligned unit by unit, with speakers; scene beats from boundary phrases; audits for order, shared members, length ratio and speaker mapping | `limbic.evidence.editions` (`segment`, `audit`, `length_outliers`, `speaker_prompts`) |
| Approval rules, views and an HTML browser over such a store | `aurispa/peer-gynt/src/annotation_research_store.py` (title-specific; copy the idea) |
| Annotated reading edition as EPUB, notes grounded in public-domain scholarship | `bookifier/.claude/skills/annotated-reading-edition.md` (worked example `king-john-annotated/`) |
| Print PDF with page footnotes | `bookifier/tools/weasy_footnotes.py` (WeasyPrint drops footnote bodies silently without it) |
| Every cue of a performance text is a verbatim run of the source | `alignment/peer_gynt/verify.py` |
| Books already made, in any repo | `~/src/BOOKS.md` |

Aurispa titles are self-contained by rule: copy the idea or the function into the project or into
Limbic, never import from a title folder. When a second project needs one of these, move it into
`limbic.evidence` with tests and point this table there.

## Establish the corpus

Distinguish work, revision, printed edition, digital copy and scan. Search citations in both directions, bibliographies, critical editions, dissertations, articles and substantial chapters. Record queries, date, scope and reasons for exclusions. Keep denied, missing and unexamined items visible. Use the national-library skill for NB metadata and smart-ocr for page recovery. Bind text to images and save changes separately. Validate the inventory with `python -m limbic.evidence inventory.json`.

## Map passages

Start with a known interpretive dispute and one control. Give each passage, term, scene, motif and whole-work question an ID independent of pagination. Keep speakers and exact text per witness. Use `parallels` and `find_segments` for candidates. Inspect context for repeated choruses, moved speeches, renamings, insertions, omissions, splits and merges. Record reviewed links separately. An unmatched passage stays unresolved until checked. Evaluate recall on a hand-selected set and sample unmatched pages.

## Read and challenge

Anchor the critic's words separately from the text being interpreted. State whose reading it is, who reports it, which edition it concerns, and what could disconfirm it. Mark paraphrase and quotation distinctly. Follow citations back to originals and group dependent witnesses. Preserve earlier assessments when a new source changes the reading. Compare proposition, scope, date and edition before alleging contradiction. Keep agreement, qualification, different emphases and unresolved tensions visible. Verify decisive wording against the image. For historical claims, keep the event's time apart from the dates of the document, the testimony and the publication. Before writing a report, sample cited claims against the deciding words on the source. When a correction lands, change every file that repeats the claim, or keep claims in the evidence graph so that `changes` reopens them. For large jobs use campaign-orchestration to reserve distinct source or passage spans and reuse the cached extracts.

## Deliver and maintain

Generate a navigable introduction and annotations from structured records. Link both ways between the poem, competing readings, critic pages and facsimiles. Show mediation, uncertainty, coverage by stage and remaining tasks. Keep claims, relations, scene reviews and dispositions as JSONL records, not as calls in the build script. Declare the project's own record kinds and their references in a schema so a change reopens what depends on it. Save `store.state(book, schema)` after each build (about a fifth of the graph's size) instead of copying the whole graph. Validate the graph, reopen changed dependencies with `python -m limbic.evidence old-state.json new.json`, then test both directions of representative citations. Never infer completeness from page or candidate counts.

When revising OCR, use `limbic.evidence.checks.relocate` for changed anchors. Recheck repeated phrases in context. Run `number_disputes` across paired readings before relying on dates, page references or quantities. Use `matching_context` for triage and inspect decisive differences in both facsimiles. Another printing may preserve a genuine variant even when nearly every surrounding word agrees.
