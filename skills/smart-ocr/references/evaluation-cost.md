# Evaluation and cost

## Match the comparison to the task

Define the required fidelity and requested source scope before judging a route. Keeping the full source does not oblige full-source OCR: an overview may need only contents and index pages. A searchable draft, exact quotation and diplomatic edition have different tolerances. Choose representative pages for tuning, then leave other pages untouched for evaluation. Include layout, script, image quality and specialist glyphs; book/hand-separated holdouts are stronger evidence of transfer than adjacent pages alone.

Compare routes on the same original pixels, transcription instructions and requested regions. Retain a no-edit baseline. Record differences in resolution, crops, preprocessing and access; do not attribute those advantages to the model. Test current available capabilities rather than selecting by model name, publication year or an old ranking. A local segmentation change may fix a layout error more cheaply than replacing recognition.

## Establish what the reference actually proves

Before calculating character or word error rates, inspect the reference's edition, page, coverage and transcription conventions. A partial paragraph cannot score a full page. A normalized reference cannot certify literal spelling. Missing superscripts and uncertain reference readings must be adjudicated or excluded explicitly. Do not manufacture a gold transcript by choosing whichever model sounds best, or from a reviewer's confirm clicks on a displayed transcript.

Engine confidence and word counts prioritise inspection but cannot be the only route to review. In one case a square bullet became `m` at confidence 85 with no low-confidence flag, and near-equal word counts concealed a three-column reading-order failure.

For a reliable aligned reference, report literal CER/WER with the denominator and normalization disclosed. Report order, omissions, extra regions, headings, list associations and glyph errors separately: a low character score can conceal a displaced paragraph or missing page. Choose script-appropriate segmentation; whitespace WER does not transfer directly to unsegmented languages.

Without reliable gold, use located, image-adjudicated findings and disclose the checked scope. Labels such as usable / needs repair / unusable are reviewer judgments, not measured accuracy. Automated source reviewers are fallible; inspect both proposed errors and apparent passes. Preserve rejected corrections so later passes do not reintroduce them. For many repetitive error candidates, apply a deterministic patch pattern with exact before-and-context matching, verify it against the source, and keep exceptions as unresolved. Prompted agreement and fluency are insufficient evidence.

## Independent-engine agreement as a batch screen

Without gold text, a second engine's reading of the same pixels can screen a batch for omissions and inventions. Compare word multisets after folding what the second engine cannot read reliably (case, diacritics, or vowels entirely when its language support is wrong); recall flags dropped lines, precision flags added text. Exclude the second engine's facing-page and header text before scoring. Low agreement means "inspect", not "wrong": on blurred photos the second engine is usually the one failing. For ranking pages that need a better image, the transcriber's own located doubts and count of uncertainty marks proved more specific than agreement scores or a global sharpness measure.

## Delegated batches of copyrighted text

Whole-page transcription of an in-copyright book can be declined by some delegated workers or stopped by a provider's output filter, even for a private, user-owned copy. State the true context in the brief (ownership, private local use, what already exists) once. Do not reword the brief to argue a worker out of its judgment, reroll declined workers until one agrees, or retry a filtered output: plan for partial coverage, keep the earlier layer for uncovered pages with an honest quality label, and report the gap. Extraction of metadata, summaries and index terms from text is a separate, less contested step.

Workers asked to read blurred pages may "reconstruct from context". Require them to mark such spans and to say so in their doubts, and label those pages separately rather than as ordinary transcriptions.

## Specialised parsing models

Document-parsing models are often trained with one fixed prompt and output format; another prompt degrades them, so the literal transcription contract cannot be imposed and must be checked afterwards instead. Their published benchmarks usually cover English or modern business documents. Strength on tables, charts and layout does not transfer to other scripts, historical spelling or photographs. A model tuned on modern text can silently modernise historical spelling or substitute similar-looking real words, which spell-checking cannot catch. Test it on matched pages before routing anything to it, and read its license: "open weights" can carry revenue thresholds or competing-service restrictions.

## Pilot, cache and scale

Start with a bounded end-to-end pilot, including delivery and verification. Measure verified usable units, wall time, actual billed or recorded usage, setup and human review effort. Subscription inclusion does not imply zero runtime cost, and token counts from different providers are not equivalent pricing. Distinguish sequential timings from concurrent batch wall time.

Cache successful exact inputs and configuration. Include source/crop hashes, transforms, prompt, schema, model identifier/settings, adapter and output format for model runs; engine/version, language-data identity and segmentation for local OCR. Cache recognition separately from parser/scorer versions so improved evaluation does not rerun recognition. Keep raw responses, errors and usage separately from derived text.

Set an explicit output-token cap near the page's plausible length (a dense page rarely needs more than a few thousand tokens) and treat a response that reaches the cap as failed, not as a long transcription. A vision model can transcribe a page correctly and then loop on whitespace or repeated text until the provider maximum, costing many times a normal page and minutes of wall time. Dense contents pages with dot leaders trigger the same loop: fix the representation or split the rows, rather than retrying unchanged input at a higher limit. A requested limit may not be enforced by the provider, so record actual output length.

Record attempt outcomes; a timeout does not prove generation never happened. Use authorized retries with bounded backoff and investigate duplicate side effects where relevant. Respect current provider and billing constraints. If these materially block a requested batch, report the specific constraint after finishing useful independent work.

Increase concurrency only when measured throughput improves and error accounting stays reliable. For large collections, use a bounded runner if available, rather than one accumulating conversational context. Reassess on script/layout transitions. Stop escalation when the next plausible experiment is unlikely to settle the remaining ambiguity; a better source image or expert reading may be more useful.

## Cheaper routes measured in December 2026

OCR Lab (`ocr-lab/reports/` on branch `sh/pdf-books`) tested ways to send fewer pages through the
full route. All scores use the lab's page test: at most 0.5% word error and no dropped or invented
line, modernisation or reading-order error. Read the limits before reusing a number.

| Route tried | Result | Decision |
|---|---|---|
| Text layer first on born-digital PDFs | 138 of 145 pages in five publications finished with no model call, and all 138 passed; cost $0.40 → $0.009 | Adopted: it is step 1 of the route. Check a font map's letter case and inserted spaces on two pages |
| Local OCR first on scanned books not seen before | 0 text pages of 170 leaves finished locally; 6.8% slower and 4.8% dearer than the shipped route | Not adopted |
| Local OCR first on four complete scans, with the library's own OCR as second witness | 6 of 203 leaves (3.0%) finished locally | Not adopted; worth it only where a clean library witness exists |
| Corrections learned from three sample pages per book | passing local drafts 49 → 51 of 214; one real regression | Not adopted |
| Cheap model proofreads the local draft | Flash-Lite: 60 of 124 scored drafts passed; Luna: 20 of 42 | Not adopted. Two-reader checks of the edits cost more than the shipped route |
| Flash-Lite first, accepted when whole-page Tesseract agrees within 0.5% | 45 of 288 leaves could stop after one read; fees −8.0%, estimated time −13.2% with separate queues | Experimental. Not the default until tested on books the lab has not seen |

Limits that apply to every row but the first: the books had been studied in earlier trials; the
reference is a vote in which the tested cheap models took part, so their scores are flattered and
shared errors are invisible; 53 of 288 leaves had no usable reference. In the Flash-Lite replay both
readers kept a printed «skoleår» that the shipped vote had changed to «skuleår»: agreement between
two readers found a fault in the reference. Exact agreement after whitespace folding (22 leaves) is
the safer acceptance rule for literal transcription.

What these runs do not cover: handwriting, typewritten records, archive cards and mixed archival
documents. Keep results apart by material when you measure them; a route that wins on printed books
says nothing about cards. Whatever the route, check numbers, names, negations and possible omissions
on a passage that will be quoted, against the image.

## Completion evidence

A useful handoff includes source/page coverage, delivered layers, meaningful unresolved locations, checks performed and reproducible configuration where applicable. For a small chat transcription, keep this concise. For a batch, include attempt/usage records and missing-page dispositions. Tool tests establish implementation behavior; they do not certify recognition quality.
