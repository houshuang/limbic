---
name: archival-research
description: Search archives, catalogues and scanned record series exhaustively for people, units, places or events, and decide who is who across records. Use for historical sweeps (occupation, local or institutional history, personnel, provenance), "find everything in the archives about X", "exhaust this series", or searching an OCR'd collection for names and places. Weighing interpretations: scholarly-commentary. Running many workers: campaign-orchestration.
---

# Archival research

## Before the first search
- Write SOURCES.md: one row per source class, marked searched, not searched or not accessible. Classes: occupier and occupied administrations, courts and police journals, church and civil registers, paternity and marriage files, money (requisitions, compensation, payments), directories (telephone, post, field post), press on both sides, ego-documents (diaries, letters, forums, collectors, dealers), neutral and foreign observers, postwar trials, theses and local yearbooks. In the Hamar occupation study (Dec 2026) two outside reviews after three rounds found about 100 untouched classes; in the Wergeland study the owner had to ask about theses.
- Do not search only for the place name. A catalogue finds a place only where someone indexed it. Once an identifier is proved (unit, field-post number, file or journal number, ship, transport number, birth date), search outward with it: unit histories, forums, death registers, other archives.
- Follow provenance backwards. Look for the recipient's stamped copy, enclosures, copies filed under another city, and the physical volume's endpapers and loose sheets.

## Searching an OCR'd series
- Assume both engines miss the deciding word: Hamar→Hauar, Løten→Iöten, 710→7lo, Elverum→Eiverum, cancelled and upside-down headings. Also search by co-occurring anchors (unit, depot, street, institution), and keep one variants file with a rule version on every hit.
- When a rule changes, rerun it over all cached text, including earlier samples. Leave first-pass labels unchanged as the record of what was missed.
- Measure recall with blind controls drawn independently of the flags, at intervals across volumes. A pilot measures only its own batch.
- Bind each statement to its field. A heading, a service line, an arrival date and a pencil routing note are different claims. A crop proves only what is in the crop.
- Viewer image ≠ printed page ≠ person. Verify offsets at photographed anchors. Never extrapolate an offset to another run.

## Identity
- Same person only on two or more independent matching fields (birth date with rank and surname; a roster with a separate order). A surname, a unit number, a phrase or an image suffix makes a candidate.
- A different forename or birth date means two people, unless a document links them. Keep the literal and the normalized name.
- Keep one register row per piece of evidence, not per person. Merge only with a note that cites both images.
- A unit posting, uniform, burial, regional command or later mention does not prove presence in the town. Write down the relationship.

## Dates and witnesses
- Record event time, document date, testimony date and publication or broadcast date separately. Audio offsets are not clock times.
- A news report is the reporter's voice. Syndicated copies are one source. A planning reference, an operational report and a later recollection each need their own citation.

## Negatives, access and requests
- Log every search: site, exact query, slice or date range, hit count, date. A negative without its slice is not a finding.
- When a later source answers an earlier "not found", record the change and leave the earlier entry in place.
- When a viewer, approval check or form refuses access, record the item and pages as a request and move on. Never retry by another route.
- Keep one request register with stable IDs. Look up existing IDs before adding. Nothing is sent without the owner.

## Before reporting
- Sample at least 50 claims against the deciding words on the source. In Hamar about 7% of checked claims were overstated or not on the cited page.
- Carry every correction into all files that repeat the claim, or keep claims in `limbic.evidence` so the change report reopens their dependants.

Fetching and inventories: national-library (`scripts/nb_inventory.py`). Reading pages: smart-ocr. Accounting for every scan and packet: `python -m limbic.evidence.checks` (campaign-orchestration, "Historical and commentary campaigns").
