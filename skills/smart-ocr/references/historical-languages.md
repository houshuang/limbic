# Historical scripts, spelling and multilingual fidelity

Route by what is visible: typeface, hand, language, orthography, size, damage and layout. An Old Norse passage can be clean Roman type with difficult glyphs; a nineteenth-century book may be Antiqua; Fraktur print is different from Gothic cursive handwriting. Language identification and script identification are separate decisions.

## Scandinavian and German historical print

Preserve Danish/Dano-Norwegian spelling and historical Bokmål/Riksmål/Nynorsk. Keep `aa`, `æ`, `ø`, source capitalization, obsolete endings and unfamiliar words unless the requested derivative explicitly modernizes them. Swedish `ö` and Norwegian `ø` in a name are not interchangeable OCR repairs. Exact printed names are evidence; canonical-person linking is a later task.

Fraktur/blackletter can confuse long s with f, and similarly shaped letters or ligatures with ordinary Latin forms. Use these as inspection hypotheses, never blanket replacements: changing every f into s would corrupt real f. Inspect ambiguous names and numbers against the source. Specify whether the output is diplomatic glyph transcription or faithful text with stated typographic normalization; preserving historical spelling does not by itself resolve whether to encode `ſ` or `s`.

Check installed traineddata. Modern `dan`/`nor`/`deu` are not guaranteed to read historical print faithfully. Older documentation names such as `dan_frak`, `deu_frak`, `frk`, `deu_latf` and script models are version/repository dependent; don't assume one is installed or suited to this witness. Test a relevant engine/data combination or specialized recognizer on a bounded sample before adding a new dependency or downloading weights.

Manuscript hands require their own route. Letter forms, abbreviation marks, currency, contractions and multiple hands matter. A grammatically plausible legal formula may not be written. Context proposes alternatives; strokes constrain admission. Distinguish deletions, superscript insertions, marginal notes, signatures and later annotations, preserving their locations and uncertainty.

## Old Norse, Icelandic and scholarly Greek/Latin

Check `þ`, `ð`, accented vowels, hooked/modified vowels, macrons, superscripts and phonetic notation explicitly. Modern Icelandic or Norwegian language data is a candidate, not validation of Old Norse. A plausible modern replacement may erase the source's distinctions.

For polytonic Greek/Latin apparatus, preserve breathings, accents, subscripts, abbreviations and column-to-reference associations. Decide how to encode printer ligatures or scholarly symbols; record an unresolved glyph rather than invent a modern character. Language-model completion from a familiar classical passage is particularly tempting and must remain separate from transcription.

Inspect suspicious Unicode code points. Cyrillic lookalikes can appear in otherwise Latin text; visually identical strings may fail searches or quotations. Flag mixed scripts, but don't automatically replace a legitimately mixed-language passage. Retain raw Unicode and define any NFC/search normalization as a named derivative, never silently use compatibility normalization to erase distinctions.

## Arabic, Hebrew and CJK

For Arabic/Hebrew, distinguish logical character order from display order, joining forms, bidirectional punctuation, vocalization and base letters. Don't add absent vowels/diacritics under the label OCR correction. Diacritization, translation and search folding are separate tasks. Tatweel/kashida can mark stretched headings; stripping it before boundary detection may lose a useful layout cue.

For Chinese/Japanese/Korean, assess horizontal versus vertical order, annotation/ruby, mixed Latin/numerals and source character forms. Preserve Traditional/Simplified distinctions. Whitespace word error rate is not a meaningful universal measure for unsegmented scripts. Define tokenization explicitly or use source-bound character/grapheme evaluation with disclosed normalization.

## Edition and literary structure

A clean scholarly HTML transcription can supply words while ALTO supplies candidate indentation, but first establish the exact edition/witness relationship. Collation against another printing cannot silently correct the requested one. A dropped dash can create a false indent in OCR geometry. Verify indentation against the facsimile and keep each source contribution and its evidence explicit.

Poetry needs stanza, indent, speaker and line order fidelity. Typography can carry meaning. Modernization/translation may need separate rhyme/metre checks; their success does not retroactively validate an OCR reading.
