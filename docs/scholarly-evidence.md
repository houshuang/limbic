# Scholarly evidence

Use `python -m limbic.evidence book.json` for an inventory or graph and
`python -m limbic.evidence old.json new.json` for affected IDs. The command
is local and never fetches a URL. Keep editions immutable and private by default.
A reproducible working example is in tests/test_evidence.py.

The format is UTF-8 JSON, format 1. IDs are unique within each array.

* sources carry id, work, edition, family, access, uri and optional expected count.
  Use an item URN or stable item URI. Record the edition actually read. A critic
  quoted in another work uses the latter as source and names the intermediary.
* pages come from Smart OCR export_pages.py or page_record(source, scan, text=...).
  Use one-based scan order even for missing scans. Preserve printed, canvas, viewer,
  image_sha256, crop, confidence, route, corrections and failure when available.
  A null digest records absent text. Count captured, transcribed, proofread,
  analysed, cited and blank independently. Absence of a flag means no attestation.
* passages have stable IDs independent of editions. Include scope and speaker.
  alignments reference passage, left and right lists of page, anchor or unit IDs, kind
  (parallel, split, merged, added, removed, rewritten, moved, unknown) and status
  (candidate, reviewed, unresolved). Attach finer spans as anchors. Optional units hold
  line-level witnesses: id, witness, seq, division, kind (speaker, line, stage...), speaker, text, page.
* anchors contain id and the result of anchor(page_id, text, start, end, **location).
  Use Unicode offsets with end excluded and the SHA-256 of the exact UTF-8 text.
  Preserve the extraction recipe and original artifact hash. Call verify(span,text)
  on the actual text before delivery. Schema validation alone cannot verify quotations.
* claims include id, text, passages, anchors and basis (direct, mediated with via,
  editorial). Set reported_source to a known original source ID on mediated readings to group them with the original while retaining the consulted page. Add speaker, version, scope and verdict as needed. relations carry
  from, to, kind and reason. Allowed kinds are supports, contests, qualifies,
  complements, reports, unresolved and contradicts. validate returns the source
  families behind each claim. Distinct families alone cannot prove independence.
* Use parallels(left_pages, right_pages) with ID-to-text dictionaries to find
  unique shared word sequences. Supply explicit spelling variants when appropriate.
  find_segments returns the first ordered normalized match by page, including
  quotes with omissions. Repetition, OCR and rewriting require inspection.
  Neither matcher verifies a quotation or establishes that an absent hit is an omission.

Retain original witnesses and store corrections separately. fingerprint hashes a
canonical record. changes compares complete graphs and flags downstream dependencies.
Regenerate derived views on any graph hash change, including custom fields.

Every source must be cited by a claim (an anchor on its pages, or `reported_source`), targeted by an
open `tasks` row (`target` = source ID, `state` not done, closed or complete) or explained: a
`disposition` sentence on the source, or a `dispositions` record `{id, target, reason, decided_by,
decided_on}` with a non-empty reason ("same text as the 1845 edition"). `source_status(book)` gives
"cited", "queued", "explained" or None per source. A finished task with no citation needs a
disposition. The inventory command lists the rest under `unaccounted` and exits 1.

## Records, state and changes

`limbic.evidence.store` declares record kinds. A schema names each kind's key (a field, or a list
of fields for id-less rows such as relations) and the fields that refer to other kinds:

```json
{"format": 1, "kinds": {
  "scene_traversals": {"key": "id", "refs": {"passage": "passages"}},
  "tasks": {"key": "id", "refs": {"target": ["sources", "pages", "passages", "anchors"]}},
  "reader_references": {"key": ["section", "url", "label"]},
  "all_candidates": {"key": ["left", "right"]},
  "dispositions": {"key": "id", "refs": {"target": "sources"}}}}
```

A list of kinds is polymorphic: the ID resolves to the first kind that holds it. A referrer is dirty
when its target changes; `{"kind": "passages", "invalidates": true}` reverses that, so a changed
alignment dirties its passage. Kinds the schema leaves out use `store.BUILTIN` (sources, pages,
anchors, passages, claims, relations keyed by from|to|kind, alignments). A composite key joins
its values with `|`, so editing a key field reports one removed and one added ID. Rows of a
declared kind that lack the key get an ID from their content (`#` plus a hash prefix). An
undeclared list whose rows all have unique `id` values reports changed IDs; anything else
reports `rebuild`. A repeated declared key with different content is refused.

`store.state(book, schema)` returns `{kind: {id: [fingerprint, references]}}`. Save it instead of
a full snapshot: `store.changes(old_state, new_book, schema)` accepts books or state files on either
side and finds the dependents of removed records from the old references.
`python -m limbic.evidence STATE.json BOOK.json` does the same with the built-in kinds.
`store.check_refs(book, schema)` lists references that resolve to nothing.

Curated records (claims and relations written as code, excerpts, pins, reviews) belong in sharded
JSONL: `data/<kind>/<shard>.jsonl`, sorted by key within each shard. `store.load(data_dir, schema)`
returns `(records, errors)` for unreadable lines and unsorted keys; `store.validate(records, schema,
rules=[...])` adds required fields, types (text, integer, real, boolean, json_array, json_object),
`nullable`, `enum`, `allow_empty`, unknown fields in `"closed": true` kinds, duplicate keys and
dangling references. Errors carry `kind/shard.jsonl:line`. A rule is a callable(records) returning
messages, for project policy such as approval. `store.write(data_dir, kind, rows, schema, shard)`
writes one sorted shard atomically. `load_schema` reads Aurispa's `schema.json` as it is
(`primary_key` as key, `foreign_key` as a reference, closed kinds).
`store.build_sqlite(records, schema, path, views_sql)` builds a disposable read model: JSON for
lists, foreign keys for single-kind references, refused on any violation, replaced atomically.

## Editions

`locate(text, phrase)` returns the offsets of the one occurrence of a phrase, any whitespace
matching any other; none or several raise. In `limbic.evidence.editions`,
`segment(texts, order, starts, end)` turns ordered boundary phrases into per-segment anchors that
run across pages; `end` is `(page, phrase)` or `(page, None)` for the end of the page.
`cardinality(link)` derives "1:1", "1:n", "n:0" and so on; never store it.
`audit(links, left_order, right_order, units)` returns findings with a code and severity.
Errors: `duplicate_member`, `unaligned_member`, `cardinality_mismatch` (added with left members,
split without several right members). Review: `out_of_order` (outside the longest run in order on
both witnesses, unless the kind is `moved`), `kind_mismatch` (equal counts pairing different unit
kinds) and `coarse`. `length_outliers(links, text_of)` flags 1:1 links whose length ratio falls
outside the median ratio divided and multiplied by `spread`; pass `low` and `high` for a fixed band.
`speaker_prompts(links, floor=3)` returns the speaker_left to speaker_right table and prompts for
singletons beside a dominant mapping. These are review prompts, never verdicts.

## Transcriptions and corrections

`transcription.attest(target, text, level="human"|"model", by=..., at=..., image_sha256=...)` binds
a review to the exact text and image hashes. `status(target, text, attestations, image_sha256)`
gives "human", "model", "stale" or None. Publishable or scan-verified means a valid human
attestation; derive it, never store it as a flag. Attest transcriptions, not raw OCR.
`apply_overlay(records, corrections)` applies corrections (an anchor on a record ID plus
`replacement`, `reason`, `evidence`) and returns the corrected copies and a ledger with output
offsets. It refuses stale, overlapping or unknown-record corrections and any result that
`revert_overlay(output, ledger)` cannot turn back into the input. Rebind anchors on corrected
records with `checks.relocate`.

## Source freeze

`python -m limbic.evidence freeze write MANIFEST --root DIR [--include GLOB] [--exclude GLOB]`
records size and SHA-256 per file (and symlink targets); `freeze check MANIFEST --root DIR` lists
added, removed, changed and retargeted files and exits 1. In Python, `freeze.freeze`, `freeze.check`
and `freeze.check_sources(book, manifest)`, which refuses a source whose `path` is not frozen or
whose `parent_hash` differs. A changed scan text is then re-frozen deliberately, and the change
report dirties that source and its pages. Rights, licences and expected page counts stay in the
project.
No rights are granted by the software. Honor the most restrictive contributing source.

common_span(left_id, left, right_id, right) returns exact offsets for the longest shared word run, preserving each edition’s punctuation. Review these candidates individually. Correspondence of a sample says nothing about the rest of a scene.

## Campaign checks

Import from `limbic.evidence.checks`. Use `reconcile(expected, returned, decisions)` with job ID sequences and (ID, disposition) pairs. Include distinct IDs for independent reads. Missing, duplicate and unexpected IDs are reported even when totals agree. "Resolved" means exactly one disposition, including holds. Only the disposition breakdown shows what passed. Pass `(ID, reader)` pairs and `need=2` when a job requires two independent readers: a repeat by one reader is reported as `same_reader` and the job stays `short`. Pass `assignments={packet: [IDs]}` to get `double_assigned`, `stray`, `unassigned`, `waiting` and `partial`. `problems` names each kind; `issues` keeps the per-ID counts. `python -m limbic.evidence.checks` runs the same check over TSV, JSON or JSONL key files. `coverage(pages, stages=..., group=...)` counts a campaign's own stages; `missing(pages, stage)` lists what lacks one.

`number_disputes(left, right, left_printed=..., right_printed=...)` returns ordered digit differences and original offsets. Omit a printed label if uncertain. A supplied folio is ignored only when alone at a boundary. `matching_context(left, right, change)` prioritizes substitutions sharing adjacent words. These are review aids. Never infer which witness is right from the score or silently merge numbers across editions.

`relocate(span, before, after)` replays the original hash and quote. If the page changed, a unique occurrence in both texts gets a fresh candidate without the old image review. Missing and repeated quotes need inspection. Keep the old span and separately record the new decision.
