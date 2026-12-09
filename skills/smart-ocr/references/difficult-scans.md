# Escalation for faint or damaged documents

Use this only when original pixels and ordinary extraction/OCR leave important text unresolved. Enhancement is a bounded experiment, not the default for clean print and not a source of new evidence.

## Preserve and diagnose first

Keep the original file and checksum. Identify the concrete obstacle: low contrast, color/background separation, skew, curved lines, verso bleed-through, tiny glyphs, compression, clipping or handwriting. If a higher-resolution authorized source exists, prefer it over inventing detail through filters. Retain enough uncropped context for reading order, marginalia and line continuation.

Inspect the original and one or two targeted variants first. Useful candidates are grayscale/channel selection, modest contrast/gamma adjustment, local contrast such as CLAHE for uneven lighting, deskew and conservative sharpening. Thresholding/morphology, aggressive denoising, inversion and dewarping are conditional experiments; each can erase dots/diacritics, merge strokes or mistake bleed-through for text. Choose parameters for this image; don't copy historic constants as a recipe guaranteed to improve OCR.

Create variants with deterministic image-processing tools, preserving parameters, input/output hashes and coordinate transforms. Do not use generative image restoration as evidentiary letter recovery: plausible invented strokes cannot establish what the document contains. A sharpening or upscale does not recover missing optical resolution.

## A finite comparison

1. Choose a consequential region and preserve a full-page locator/context view.
2. Compare the original with one variant addressing the diagnosed defect; add a second only if it reveals something useful.
3. Use the least expensive adequate route on those views. If a capable vision/HTR model is needed, record its exact configuration and pass the original as an available source of comparison.
4. For genuinely disputed names, dates, amounts or formulas, get an initially unprimed reading where feasible. Then verify alternatives against original strokes and relevant nearby instances in the same hand/typeface.
5. Stop when the finite experiment fails to resolve the region. Return alternatives/uncertainty with their exact locations. A paleographer or better capture may be the next useful input; repeated model votes aren't progress.

The original remains controlling. Variant-only readings are proposals until support survives comparison to it. Mark original-image illegibility honestly even when a variant suggests a likely interpretation. Do not treat a filter/model consensus as a restored archival fact.

## When the user can take new photographs

A new capture beats any enhancement. Keep the retake list short: include a page only when its running text is compromised (motion blur, out of focus, text cut off at the photo edge), not when only small print inside a reproduced facsimile is unclear. Give printed page, old image identifier and the defect, and say what a good capture shows (whole page, both margins, folio and running header). Rank candidates by the transcriber's located doubts and uncertainty marks, then confirm the top ones visually; a cut-off edge can look sharp to a blur metric.

## Tool availability and image size

If deterministic processing tools are unavailable, inspect the original contextual crop with native vision and state remaining uncertainty. Do not make installation a prerequisite for a bounded reading. Never downscale a dense page solely by file-size cutoff without checking critical glyphs; crop/tile with enough context and overlap when necessary. Reconcile overlapping text so tiling neither duplicates nor drops lines.
