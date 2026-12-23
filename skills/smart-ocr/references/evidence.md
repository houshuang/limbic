# Bounded case evidence

These lessons come from historical Nordic print, modern multicolumn pages and damaged handwriting experiments. They explain failure modes; they do not establish universal model rankings. No private scans, full transcripts or account information are bundled. The method is usable without the original project.

## Route benchmark, December 2026

The route in `scripts/smart_ocr.py` was chosen on 229 scored pages: 151 for development, 78 held out for testing. They were Norwegian and Danish print 1739–2011 (Fraktur, antiqua, curricula, curriculum tables), one Italian book and one Arabic book. References were built from three strong readers (Gemini 3.1 Pro, GPT-6.1, Claude Opus), aligned word by word; cheaper readers settled their disagreements blind, from line crops. On 23 calibration pages (11,016 words checked against proofread text) the reference had about one error per 500 words. The 425 reference spans that stayed unsure were left out of every score.

A page **passes** at no more than 0.5% word error (about two words on a full page), with no dropped or invented line, no modernised spelling and no reading-order failure. Word error (WER) counts substitutions, deletions and insertions against reference words, after folding typographic variants only (long s, ligatures, quote glyphs, dot leaders, line-end hyphenation); spelling, case and punctuation count.

| Route (development / test pages) | Pass | WER | $ per page |
|---|---|---|---|
| Claude Opus on every page (API price) | 58 / 66% | 2.7 / 1.5% | 0.032 |
| Gemini 3.1 Pro on every page | 56 / 62% | 5.8 / 7.1% | 0.010 |
| Cheap vote alone (Flash-Lite, Flash, Luna; 1200 px, column instruction) | 49 / 58% | 4.8 / 4.0% | 0.0043 |
| **Cheap vote, then Pro on any page with an unsure word** | **60 / 68%** | **4.3 / 4.0%** | **0.0092** |
| Cheap vote, then Opus on any page with an unsure word | 56 / 68% | 2.8 / 1.4% | 0.019 |

About 46% of pages (47% development, 45% test) had an unsure word and went to Pro. The shipped script was checked against the lab on the same cached reads: it sent 99% of pages the same way and scored 60 / 68% pass, 4.4 / 4.1% WER.

What the numbers rest on:

- **Columns.** On two-column contents pages Pro writes the columns side by side (WER 62% on that set); one sentence telling it to finish each column first brings that to 1%. The same sentence breaks tables apart: Pro's pass rate on tables fell from 57% to 37%. Pro's column failures repeated in all three repeat reads, so retrying does not help. A cheap layout question and an order-comparison test both failed to tell the two kinds of page apart, which is why the agent sets `--columns`. With the switch set perfectly, the route's WER would be 2.5 / 2.0%.
- **Pro against Opus.** Most of the WER gap is column order on about five pages. With word order ignored, Pro and Opus are level on escalated pages (about 2.0% against 1.9%). On several pages where the column instruction appears to hurt, Opus makes the same order errors, so the reference's order there is arguable.
- **Image size.** Scaling to 1200 px on the long side helped Flash-Lite (WER 8.8% → 6.0%) and did not hurt the others. Grayscale, contrast enhancement and column crops gave no stable gain. Kraken on Fraktur had 64% WER.
- **Referee for single spans.** Sending each disputed span to a fourth reader was not worth its price against sending the whole page to Pro.
- **Limits.** Every reader ran once at temperature 1.0, so differences of two or three pages within a group are noise. Tables are the worst group for every route (Pro 3.3%, Opus 3.4% WER with order ignored); row structure was not scored. Arabic is eight pages from one book and Italian one book: no claims for either. Handwriting, phone photos and modern multi-column books were not in the set. Mistral OCR was not tested. Model names and prices are those of December 2026.

## Local checks of finished text, December 2026

`scripts/local_checks.py` was developed on 28 school plans in Norwegian and Danish print (about 690 pages, mostly read by Claude Opus) and then run on output of `smart_ocr.py`.

Planted errors caught, with no outside word list:

| Planted | 27 plans | 206 benchmark pages, shipped route |
|---|---|---|
| Missing line | 526 of 578 | 120 of 130 |
| Repeated line | 541 of 578 | 117 of 130 |
| Two missing words | 465 of 576 | 86 of 128 |
| One missing word | 413 of 577 | 87 of 130 |
| One wrong letter (prototype of the same rule, 23 plans) | 1,029 of 1,295 | not run |

- **Text check on the plans:** 83 reports. One real fault, a page cut off after two lines (about 28 lines lost), gave five of them; a sample of the rest was checked and was false. An earlier version took its known words only from the document itself and missed that page in a four-page document, so a word both Tesseract models read on the page now counts as known.
- **Text check on the shipped route:** three of the 206 pages had a dropped line by the benchmark's scoring. One was reported and two were listed as not comparable. Of 14 pages with an added line, four were reported and five not comparable. There were 45 reports, over half on table pages and nearly all false. Forty-three pages, mostly tables, could not be compared.
- **Letter check on the plans (prototype):** 68 reports on 23 plans: 16 reading errors, 11 misprints or damaged letters that the transcription had put right, 41 false.
- **Letter check on the shipped route:** four books, 137 pages, 30 letter reports, all looked up on the scans: 15 reading errors, 5 misprints or damaged letters put right, 1 undecided, 9 false. Fourteen of the errors were in one Fraktur book of 47 pages, among them *spirende* for *kimende* and *Realisme* for *Realismus*. The script had marked only 2 of the 15 as unsure; thirteen were on pages Gemini Pro had reread. One of the four books gave no report.
- **Tuned on the same pages:** the rule that ignores *ø* read as *o* was added after those four books and removed 10 false reports, so the share of true reports there is flattering. The Fraktur I/J rule was likewise added after the plans.
- **Both models must read the print.** On a 14-page Fraktur plan where the Danish model agreed with only 56% of the words, 5 of 13 missing lines were caught; the letter check, which leans on the better model, still caught 30 of 35.
- **Limits:** planted errors are single changes in long lines. Faint print lowered the catch rate for letters to 62% on one plan. No language but Norwegian and Danish, no handwriting and no modern multi-column book was tested.

## Nine-page print pilot, 1 October 2026

The pilot used four tuning pages and five untouched pages across seven book witnesses. Two historical holdouts came from the same books as tuning pages; several other images were cached crops or reduced-resolution captures. These limits prevent a general claim about historical OCR accuracy.

Existing extraction, local OCR, two vision routes and engine-anonymous model audits were compared. On diagnostic reviewer labels, one vision route was usable on eight of nine pages and the other on one of nine. The references contained scope errors and disputed glyphs, so no certified CER/WER was reported. The routing lesson is to test on matched sources; the counts are not a lasting recommendation for a named model.

Observed failures and source-bound remedies:

- A multicolumn page retained nearly its full word count while losing a list association. Three disjoint column crops with single-block local OCR recovered a detached number and dash markers. Crop boundaries remained page-specific.
- Isolated class ordinals such as `3die` and `1ste`, raised footnote markers and library stamps needed separate checks even when body prose was good.
- A fluent output substituted words in modern prose. Fluency did not establish fidelity.
- A stronger full-page reading still omitted a superscript and altered historical spelling; an unexpected Cyrillic lookalike appeared inside Latin text. Checked spans and literal Unicode therefore remained important.
- An automated reviewer confidently suggested changing a correct printed word. Source adjudication rejected the suggestion rather than accepting review output as gold.
- An apparent second edition resolved to the same digitized witness. It could not count as an independent test book.

## Phone-photographed modern book, 18 October 2026

About 570 handheld photographs of a recent two-column Norwegian book, with endnotes and bibliography, were re-read after a page-level local OCR draft proved unusable on many pages (column cuts, facing-page bleed, mangled superscripts). Tight text-block crops from a platform engine's line geometry, read by a vision model under the literal contract, gave clean reflowed text with raised note markers placed correctly; every printed folio read matched the earlier page locators, and every body note marker matched a parsed endnote. These are consistency checks, not measured accuracy.

- The platform engine lacked the language, so its diacritics were unusable, but its layout made the crops and an agreement screen possible.
- Agreement with that engine flagged roughly a quarter of pages; inspection showed most flags came from blur defeating the second engine, not from transcript errors.
- Roughly 5–8% of photos were blurred or cut off. Workers reading them sometimes inferred words from context; those pages were labelled separately and a short retake list replaced re-reading attempts.
- A share of delegated workers declined whole-page transcription of the copyrighted text, and one run was stopped by an output filter. The uncovered pages kept their earlier layer and label.
- Endnote parsing resolved most citations, including Op.cit./Ibid. chains; residual mismatches were frequently misprints in the book itself (a year differing in one digit), kept as labelled fuzzy matches rather than silently corrected.

## Open-weight parsing model against a cloud vision model, 26 November 2026

LlamaIndex's OCRia-1 (4B, Qwen3.5-based, English-tuned, run locally through llama.cpp with its own fixed prompt) was compared with Gemini 3 Flash under the literal contract. The comparison covered eleven pages: three Norwegian/Danish pages with manually verified gold, two 1939 table pages with accepted references, and six Arabic pages. The Arabic pages were three book scans, two textbook pages and one simulated phone photo. All scoring used whitespace- and hyphenation-normalised CER/WER on small samples.

- 1939 antiqua: both models had 1.0% WER, equal to the best earlier engines.
- Fraktur, 1805 and 1739: the cloud model had 0.9% and 3.0% WER, the local model 6.8% and 10.4%. The local model was still the best local engine tested so far. Its errors were long s read as f, and silent modernisation (*seenere* → *senere*, *kiende* → *kende*, *Boygder* → *bygder*).
- Arabic: the local model produced plausible wrong words on clean scans, at roughly 7–10% WER against under 2% for the cloud model. On a low-resolution page it dropped a line and invented phrases. On a scribbled page it read the scribble as a "NOT THE FINAL VERSION" watermark. It kept Egyptian ى spelling, which the cloud model sometimes normalised to ي.
- Occlusion: under a scribble, the cloud model filled a hidden verb with a word copied from the next line and gave no sign of doubt.
- Tables: the local model returned clean HTML tables with ditto marks kept. Both models misread several tiny printed fractions, so stacked fractions need a pixel check whatever the engine.
- Runaway output: the cloud model transcribed one Fraktur page correctly, then emitted whitespace to its 65k-token maximum. That took 200 s and cost about thirty normal pages.

## Earlier damaged-handwriting and literary cases

A finite deterministic enhancement experiment helped reveal faint archival text, while another comparison located an omitted phrase. This supports selective examination of difficult residue, not routine filter/model permutations or generative restoration.

Comparing literary text with geometry exposed a false indent caused by a dropped dash. A cleaner transcription and ALTO can each contribute evidence, but exact-edition identity and original pixels control the final reading.

These observations motivate the checks in this skill. They are diagnostic case evidence, not independently certified ground truth or a benchmark that covers every language, hand or environment.
