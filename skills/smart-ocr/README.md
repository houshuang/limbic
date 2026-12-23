# Smart OCR

One self-contained Agent Skills package for faithful transcription of scans, PDFs and difficult scripts. It adapts to native image reading, existing text/ALTO, available local OCR or an authorized service. The default result is usable text with located uncertainties, rather than an obligatory review interface.

The canonical skill is `skills/smart-ocr/`. It has no dependency on this repository or on Skard. `scripts/smart_ocr.py` runs the benchmarked route (three cheap readers vote, unsure pages go to Gemini 3.1 Pro) with the standard library and Gemini and OpenAI API keys; without code execution or keys, the instructions fall back to reading images directly. The benchmark that chose the route lives in the separate `ocr-lab` repository and is summarised in `references/evidence.md`. `scripts/local_checks.py` compares a finished text with the scans using Tesseract and, optionally, overlay-proof; it makes no model calls. The line-diff helper is optional. Private scans and transcripts are excluded.

## Use across products

- **Codex:** install the `smart-ocr` folder in `~/.agents/skills/`, or link that location to the canonical folder. Start a new session if discovery has not refreshed.
- **Claude Code:** install or link the same folder at `~/.claude/skills/smart-ocr`. Local installation applies across projects; it does not upload the skill to the Claude chat account.
- **ChatGPT:** where Skills are available and enabled, use Plugins → Skills and the computer-upload option. The distribution ZIP contains the enclosing `smart-ocr/` folder with `SKILL.md`, references and optional script. Workspace eligibility, scanning and activation are managed by ChatGPT.
- **Claude chat:** upload that ZIP through Customize → Skills → Create skill → Upload a skill, then enable it. Availability depends on account/organization settings and code execution.

Local filesystem installation and cloud account import are separate. No automatic synchronization is assumed. Existing project-specific copies may take precedence or appear alongside a personal skill; this repository does not remove those copies.

Official discovery/import documentation: [Codex](https://learn.chatgpt.com/docs/build-skills), [ChatGPT](https://help.openai.com/en/articles/20001066-skills-in-chatgpt), [Claude Code](https://code.claude.com/docs/en/skills), [Claude chat](https://support.claude.com/en/articles/12512198-how-to-create-custom-skills). Checked 1 October 2026.

## Validation and packaging

Run `python3 -B -m unittest discover -s tests -v`. These checks establish portability, archive completeness, literal-diff behavior and the route script's tokens, vote, routing and cache with stubbed providers; they do not measure OCR accuracy or prove successful activation in a cloud account.

From this repository, create the enclosing-folder ZIP with:

```sh
mkdir -p dist
python3 -B -c "
import zipfile, pathlib
root = pathlib.Path('skills')
with zipfile.ZipFile('dist/smart-ocr.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted((root / 'smart-ocr').rglob('*')):
        if p.is_file(): z.write(p, p.relative_to(root).as_posix())
"
```

Files only: `python3 -m zipfile -c` adds directory entries on Python 3.14, which the archive test rejects.

Keep bytecode, private inputs and generated reports out of the skill folder. A `.skill` distribution is the same ZIP format with a different extension. Validate frontmatter with the relevant skill-creator validator before distribution, then rerun checks with the archive present. `VALIDATION.md` records the shipped candidate and its limits.

## Provenance

The starting method was imported from the separately released Skard OCR experiment at commit `4a0ff9877d0c611696aecdbefe895608cdf60ee5`. This standalone package removes its project policies, private paths, account assumptions and required runners. Skard is an optional case study; it is not the installation target or a runtime dependency. Original project artifacts are unchanged.
