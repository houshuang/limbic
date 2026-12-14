# External approaches for historical collections

Use this reference when choosing engines or planning adaptation for a recurring collection. Ordinary extraction does not need a catalogue survey. Findings were researched on 1 October 2026; verify exact releases before adoption.

## Select a short, matched comparison

Start with existing text/ALTO and a pinned local baseline. For historical print, compare [Kraken](https://github.com/mittagessen/kraken) with [CATMuS Print](https://zenodo.org/records/10592716) and [Calamari historical models](https://github.com/Calamari-OCR/calamari_models). A compact vision challenger such as [LightOnOCR-2](https://huggingface.co/lightonai/LightOnOCR-2-1B) needs its own historical fidelity test.

Route by the witness's script, typeface, hand, layout and transcription policy, not just language or composition date. For Nordic material inspect [NB resources](https://www.nb.no/dh-lab/handskrifter/); for medieval datasets inspect [HTR-United](https://github.com/HTR-United/htr-united). A catalogue license does not license its linked images/models. Keep engine, weights, data, codec and preprocessing identities together.

## Improve only the measured residue

Aligned alternative OCR can repair characteristic glyph errors: the [MeMo study](https://ceur-ws.org/Vol-3232/paper14.pdf) is particularly relevant to Danish/Norwegian Fraktur. [Nautilus](https://github.com/natliblux/nautilusocr) illustrates predicting which existing blocks warrant reprocessing. Learn those methods before adopting their older runtimes. Image-free spelling repair remains a derived editorial layer.

Custom training should start from a matched model and corrected informative lines, with book/hand-separated held-out evaluation. Check transcription conventions before pooling ground truth. Test a small recognizer or byte-level correction model before undertaking foundation-model training. Count annotation, maintenance, inference and human review at the same quality target.

Retain a no-edit baseline: [post-correction research](https://arxiv.org/html/2502.01205v1) shows gains can depend on historical-letter normalization. Report literal and normalized scores separately, along with omissions, order, regressions and unresolved units. Line recognition scores do not establish complete page coverage. Forced alignment places supplied text; it does not verify it.

Use PAGE/ALTO geometry and an audited bounded runner. Code, weights and data have separate licenses; historical benchmarks and modern multilingual claims do not establish current collection accuracy.
