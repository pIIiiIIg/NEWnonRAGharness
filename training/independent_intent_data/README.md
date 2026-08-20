# Independent Qwen3-Omni intent data

Status: **postponed**. The text generator, teacher adapter and future-optional
audio manifest are retained for provenance, but the demo does not run teacher
generation, feature extraction, Head training, LoRA, mass TTS, or 6478
evaluation. Audio-direct Head training is not a startup requirement.

This directory owns the evaluation-blind generator. Its only vehicle-domain
inputs are `data/tool_taxonomy.json` and `data/schemas/*.json`, which are
derived from the canonical 546-row catalog. There is no evaluator import,
corpus reader, audio reader, feature reader, or keyword fallback classifier.

Generate the complete text pilot outside Git:

```powershell
python -m training.independent_intent_data.generator `
  --output C:\intent-data\independent-intent-v0.1-pilot
```

The default pilot creates 40 semantic parents per tool, 3,000 L0 rows, about
4,000 multi-intent rows, a balanced 3-per-tool planned-audio manifest, taxonomy
draft/review files, hashes, samples, and an audit report. Split assignment is a
stable hash of semantic parent and tool before any paraphrase or TTS child is
created.

Before training, call `validate_training_input()` from `provenance_gate.py`.
It fails closed on missing or changed manifests, noncanonical catalog
provenance, denied paths, and optional evaluation hash denylist matches.

Teacher diversification is intentionally a separate structured adapter. The
Qwen3-Omni runtime receives only one schema plus one seed and must return
unchanged arguments. Record the runtime model version along with prompt hash
and seed. Do not treat teacher self-assessment as a quality gate.

Future-optional audio data is separate and offline. `tts_shards.py` accepts an external local
TTS command over stdin, writes resumable shards, validates WAV containers, and
hashes materialized files. It does not bind a port or call the formal 8007
service. WAV files remain outside Git.

Known taxonomy limitation: the released taxonomy represents all 546 tools and
96 nonempty Toolsets. The canonical source count is 97 because one Toolset is
empty; its name was not preserved in the released artifact. The draft marks
this as a human-review item rather than inventing a label.
