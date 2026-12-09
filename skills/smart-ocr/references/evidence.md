# Bounded case evidence

These lessons come from historical Nordic print, modern multicolumn pages and damaged handwriting experiments. They explain failure modes; they do not establish universal model rankings. No private scans, full transcripts or account information are bundled. The method is usable without the original project.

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
