# Distribution validation — 1 October 2026

Implementation candidate: `92ca3b317f762433d81a0b3ef5fc912b689832a2`. Any following validation-record commit leaves the skill contents unchanged.

- OpenAI system skill-creator validator: passed.
- Claude skill-creator validator and packager: passed.
- Six focused tests: passed, including literal Unicode differences, bounded excerpts, refusal to overwrite inputs/prior reports, input limits, relative-link closure and complete archive contents.
- ZIP CRC and byte-for-byte source comparison: passed; 9 files beneath `smart-ocr/`.
- Extracted archive helper executed independently of the source checkout: passed.
- User/global installation links resolved to the canonical source and matched `SKILL.md` bytes for Codex and Claude Code.
- Staged whitespace check: passed.

ZIP and `.skill` contain identical bytes. Archive SHA-256: `5f87bad0fb9245140325d8b16706299c90d6ac16ee30cdc5316ffe7c95763b6b`. Size: 18457 bytes.

Distribution: `dist/smart-ocr.zip` for chat import; `dist/smart-ocr.skill` for clients accepting that extension. Both are private local build artifacts, outside the committed skill folder. No private scans, full OCR transcripts, provider credentials or project-specific paths are included.

Local installation: `~/.agents/skills/smart-ocr` and `~/.claude/skills/smart-ocr`, linked to this repository's `skills/smart-ocr/`. The canonical source must remain available; do not clean it up as a temporary worktree.

## Limits

These checks validate packaging and helper behavior, not OCR accuracy. The previous nine-page experiment remains bounded diagnostic evidence; it has no certified CER/WER. No recognition or provider calls were made during this portability work.

Cloud ChatGPT/Claude account upload, scanning, activation and end-to-end invocation have not been performed. Filesystem installation does not imply cloud synchronization. Product availability is subject to account/workspace settings. Native vision and tool-backed paths are explicitly supported by the instructions, but were not newly benchmarked across each product runtime.

## Update — 18 October 2026

Added bounded lessons from a phone-photographed book (platform-engine language coverage, silent empty Tesseract output, geometry crops, independent-engine agreement screen, delegated copyrighted batches, minimal retake lists) to `SKILL.md` and four references. Six focused tests: passed against a rebuilt archive (9 files; SHA-256 `cfa737dd26d8af3a9efc863a5f77a229e0745f0bbbeaa7a028814b7e0d8a024d`, 20823 bytes; `.skill` identical). Portability grep found no project paths or model names. Skill-creator validators and cloud upload were not rerun.

## Update — 9 December 2026

Added `scripts/smart_ocr.py`, the benchmarked route (three cheap readers vote at 1200 px; any unsure word sends the page to Gemini 3.1 Pro), and rewrote `SKILL.md` around it. The benchmark numbers and limits are in `references/evidence.md`. 18 tests passed against a rebuilt archive (10 files; SHA-256 `07e87dbeb4077e75f72856ca8e74313dc8cb2abe0abd569c4bacef54d9dfd3f2`, 38003 bytes; `.skill` identical). Recognition was checked outside this repository: the script's vote matched the lab's escalation decision on 99% of 229 pages, and an A/B on 20 held-out pages scored 88 word errors with the skill against 154 without, with 13 pages passing in both. The skill now names models and needs Gemini and OpenAI API keys for the script route; the image-reading route still needs neither. Skill-creator validators and cloud upload were not rerun.
