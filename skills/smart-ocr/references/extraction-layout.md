# Existing text, local OCR and reading order

## Check extraction, not merely file type

For a PDF, when those tools are available, start with `pdfinfo`, `pdffonts` and a bounded `pdftotext` extraction. Otherwise use the environment's PDF reader and inspect the requested rendered pages. Inspect rendered pages alongside extracted text. Embedded fonts can be an invisible OCR overlay; ToUnicode can be defective; some pages may be image-only. Assess per-page content/order where the document mixes types. Don't re-OCR good digital text because the PDF looks like a printed book.

For EPUB/HTML, use document order and semantic markup. For a digital PDF needing structure, retain glyph/span positions and font information. Profile actual distributions of font sizes, indents, vertical gaps and page margins before defining thresholds. Mirrored margins vary by parity; scans also vary by crop. A global x coordinate is rarely a reliable indent.

Totals alone miss corruption. Compare ordered extracted words and structural boundaries with a different extractor and source pixels when relevant. A word multiset can reveal dropped words, but cannot establish correct order. A hyphen or ligature split across markup can preserve character counts while changing searchable words. Verify the final searchable layer as well as appearance.

## ALTO and national-library material

Preserve the original ALTO XML, source/page identifiers and geometry. XML block order, ReadingOrder where present and source layout must be assessed together. Naively sorting all lines by y then x can interleave columns. Nonempty ALTO may omit most of a dense page; names and special glyphs can be confidently wrong. The source image settles consequential readings.

Reconcile document extents and witnesses. Count physical pages, source bindings, aliases, cached files and OCR invocations separately. A scan can be partial despite plausible catalogue metadata. Check beginnings, endings and section transitions; an unavailable page remains unavailable. Text access and public-image/full-text rights are distinct.

Prefer an authorized original page-image/IIIF route over viewer screenshots when available. Screenshot margins may contain viewer controls or adjacent-page slivers; crop geometry must be verified rather than generalized to all scans. Retain the full source and map crop rectangles to it. Inspect first/last crops and layout transitions. Don't delete short lines simply because they look noisy: they may be titles, folios, notes or poetry.

Bind an ALTO review image through its exact witness and canvas identity, retaining the manifest and image hashes. Matching page identities do not by themselves establish coordinate alignment: ALTO may use physical units such as `mm10` while the scan uses pixels. Show the exact page even while overlays remain unavailable; do not draw unverified rectangles. For a targeted crop, keep complete glyphs, neighboring lines and the full-page pixel rectangle. A narrow crop that clips a final letter is an evidence defect to fix before another reading.

Scan index is not printed folio. Record both, including Roman numerals, absent/duplicated numbering and plates. A contents locator can belong to the following row or other column. Subtracting successive starts gives an estimate only after ordering and shared starts are understood; it is not a verified chapter extent.

## Deterministic first pass

Inspect installed tools/data rather than assume language codes exist:

```sh
tesseract --version
tesseract --list-langs
tesseract page.png draft -l nor --psm 3 txt tsv
```

Use a new output basename in the task's owned output directory. `nor` is an example, not a universal Scandinavian setting. Test actual language/script combinations on representative text. PSM 3 performs automatic layout; PSM 6 assumes a uniform block; PSM 7 assumes a single line; sparse-text modes do not establish reading order. Engine language-data availability and supported modes should be checked locally.

Check a platform OCR engine's supported languages before relying on it, e.g. by asking the framework for its recognition languages. An engine without the source language can still return confident text with diacritics folded or substituted (for instance å/æ/ø read as à/a/o). Its line geometry and reading order may nevertheless be excellent: use it for layout, crop boxes and an independent completeness check rather than as the text.

An empty OCR result with a zero exit status can be an input failure rather than a blank image: a sandbox may deny the engine read access to a system temporary directory, and only stderr says so. Write intermediates inside the task's own output directory and treat empty output on a nonblank page as an error. Line crops also need white margins and enough pixel height; tightly cropped or heavily downscaled strips can yield nothing.

For phone photographs of a bound book, crop the fully visible page's text block from line geometry before any image reading: exclude lines touching the photo edge (facing-page slivers), keep a small margin, and split dense pages (notes, bibliography, small print) into overlapping halves so a reader that downsizes images keeps legible glyphs. Rotated photos change which axis to split.

PSM 6 on a three-column page can produce nearly the same word count as PSM 3 while joining unrelated sentences. Prefer explicit column/region segmentation when needed. Geometry belongs to the exact processed image: map resize/crop/deskew transforms before overlaying boxes on the original; non-linear dewarp requires its own mapping.

Test segmentation before replacing mostly good recognition. For a multicolumn page, compare explicit disjoint column crops with a full-page result. Preserve complete source regions, crop rectangles and transformed genuine boxes; never reuse a book-specific boundary without inspecting the new page. Heading classification is separate from word recognition. Use typography, spacing and source context rather than merely a short line or capitalization; a repaired heading does not verify every word.

Retain headings, captions, footnotes, marginal prompts, exercise labels, verse lines and tables as typed blocks with relationships. For prose, a reading copy may merge line wraps; retain the diplomatic/raw layer. Don't automatically strip line-final hyphens: historical/modern compounds and discretionary breaks require different treatment. Page breaks aren't stanza or paragraph breaks.

Inspect isolated class/list headings and raised footnote markers separately: spaced ordinal letters and long s can produce errors such as `3die` → `gbie` or `1ste` → `1fte` even when nearby prose is good. A superscript misread as punctuation still needs its pixels and position. Keep later library stamps separate from printed body, and distinguish a printing signature from a catchword. Preserve these readings rather than silently deleting them. When a fresh image reading repairs text but has no genuine coordinates, keep it as a separate transcript-only derivative with exact source/output hashes and a disclosed checked scope.

OCRmyPDF is useful for an authorized searchable PDF derivative, not a fidelity validator. Choose skip/redo/force behavior per page; force-OCR may rasterize valuable content. Its sidecar contains OCR-produced text and may omit existing text on skipped pages; it is not automatically a whole-document transcript. Inspect the actual installed version/help and final text extraction.

Official references: [Tesseract quality and segmentation](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html), [supported language/script data](https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html), [OCRmyPDF cookbook](https://ocrmypdf.readthedocs.io/en/latest/cookbook.html). Accessed 1 October 2026; installation/version remains task-specific.
