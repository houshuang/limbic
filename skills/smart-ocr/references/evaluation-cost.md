# Evaluation and cost

## Match the comparison to the task

Define the required fidelity and requested source scope before judging a route. A searchable draft, exact quotation and diplomatic edition have different tolerances. Choose representative pages for tuning, then leave other pages untouched for evaluation. Include layout, script, image quality and specialist glyphs; book/hand-separated holdouts are stronger evidence of transfer than adjacent pages alone.

Compare routes on the same original pixels, transcription instructions and requested regions. Retain a no-edit baseline. Record differences in resolution, crops, preprocessing and access; do not attribute those advantages to the model. Test current available capabilities rather than selecting by model name, publication year or an old ranking. A local segmentation change may fix a layout error more cheaply than replacing recognition.

## Establish what the reference actually proves

Before calculating character or word error rates, inspect the reference's edition, page, coverage and transcription conventions. A partial paragraph cannot score a full page. A normalized reference cannot certify literal spelling. Missing superscripts and uncertain reference readings must be adjudicated or excluded explicitly. Do not manufacture a gold transcript by choosing whichever model sounds best.

For a reliable aligned reference, report literal CER/WER with the denominator and normalization disclosed. Report order, omissions, extra regions, headings, list associations and glyph errors separately: a low character score can conceal a displaced paragraph or missing page. Choose script-appropriate segmentation; whitespace WER does not transfer directly to unsegmented languages.

Without reliable gold, use located, image-adjudicated findings and disclose the checked scope. Labels such as usable / needs repair / unusable are reviewer judgments, not measured accuracy. Automated source reviewers are fallible; inspect both proposed errors and apparent passes. Preserve rejected corrections so later passes do not reintroduce them. Prompted agreement and fluency are insufficient evidence.

## Pilot, cache and scale

Start with a bounded end-to-end pilot, including delivery and verification. Measure verified usable units, wall time, actual billed or recorded usage, setup and human review effort. Subscription inclusion does not imply zero runtime cost, and token counts from different providers are not equivalent pricing. Distinguish sequential timings from concurrent batch wall time.

Cache successful exact inputs and configuration. Include source/crop hashes, transforms, prompt, schema, model identifier/settings, adapter and output format for model runs; engine/version, language-data identity and segmentation for local OCR. Cache recognition separately from parser/scorer versions so improved evaluation does not rerun recognition. Keep raw responses, errors and usage separately from derived text.

Record attempt outcomes; a timeout does not prove generation never happened. Use authorized retries with bounded backoff and investigate duplicate side effects where relevant. Respect current provider and billing constraints. If these materially block a requested batch, report the specific constraint after finishing useful independent work.

Increase concurrency only when measured throughput improves and error accounting stays reliable. For large collections, use a bounded runner if available, rather than one accumulating conversational context. Reassess on script/layout transitions. Stop escalation when the next plausible experiment is unlikely to settle the remaining ambiguity; a better source image or expert reading may be more useful.

## Completion evidence

A useful handoff includes source/page coverage, delivered layers, meaningful unresolved locations, checks performed and reproducible configuration where applicable. For a small chat transcription, keep this concise. For a batch, include attempt/usage records and missing-page dispositions. Tool tests establish implementation behavior; they do not certify recognition quality.
