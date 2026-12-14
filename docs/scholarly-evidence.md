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
  alignments reference passage, left and right lists of page IDs, kind
  (parallel, split, merged, added, removed, rewritten, unknown) and status
  (candidate, reviewed, unresolved). Attach finer spans as anchors.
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
Keys a project adds are compared too: a list of records with unique IDs reports the changed IDs,
anything else reports `rebuild`. Downstream invalidation covers only the built-in keys.

Every source must be cited by a claim, targeted by a `tasks` row (`target` = source ID) or carry a
`disposition` sentence saying why it is not read ("same text as the 1845 edition"). The inventory
command lists the rest under `unaccounted` and exits 1.
No rights are granted by the software. Honor the most restrictive contributing source.

common_span(left_id, left, right_id, right) returns exact offsets for the longest shared word run, preserving each edition’s punctuation. Review these candidates individually. Correspondence of a sample says nothing about the rest of a scene.

## Campaign checks

Import from `limbic.evidence.checks`. Use `reconcile(expected, returned, decisions)` with job ID sequences and (ID, disposition) pairs. Include distinct IDs for independent reads. Missing, duplicate and unexpected IDs are reported even when totals agree. "Resolved" means exactly one disposition, including holds. Only the disposition breakdown shows what passed. Pass `(ID, reader)` pairs and `need=2` when a job requires two independent readers: a repeat by one reader is reported as `same_reader` and the job stays `short`. Pass `assignments={packet: [IDs]}` to get `double_assigned`, `stray`, `unassigned`, `waiting` and `partial`. `problems` names each kind; `issues` keeps the per-ID counts. `python -m limbic.evidence.checks` runs the same check over TSV, JSON or JSONL key files. `coverage(pages, stages=..., group=...)` counts a campaign's own stages; `missing(pages, stage)` lists what lacks one.

`number_disputes(left, right, left_printed=..., right_printed=...)` returns ordered digit differences and original offsets. Omit a printed label if uncertain. A supplied folio is ignored only when alone at a boundary. `matching_context(left, right, change)` prioritizes substitutions sharing adjacent words. These are review aids. Never infer which witness is right from the score or silently merge numbers across editions.

`relocate(span, before, after)` replays the original hash and quote. If the page changed, a unique occurrence in both texts gets a fresh candidate without the old image review. Missing and repeated quotes need inspection. Keep the old span and separately record the new decision.
