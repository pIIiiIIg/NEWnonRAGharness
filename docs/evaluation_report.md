# Evaluation report

## Current status

- Implementation: complete for the static taxonomy, constrained prompt
  classifier, Intent Head sidecar, serial Agenda, lazy schema loading,
  validated execution receipts, Qwen response streaming, and TTS streaming.
- Offline/mock tests: record exact commands and results here after release
  verification.
- Real prompt-classifier CMTF accuracy: not measured in this repository.
- Real Intent Head CMTF accuracy: not measured; requires a trained artifact.
- Browser/H20 end-to-end latency: not measured.

The private CMTF rows and original audio are intentionally excluded. The
reported metrics JSON produced by `eval/evaluate.py` may be retained as a
release artifact only if it contains aggregate values and no utterance text.

## Required release evidence

Run both classifier modes on all eligible CMTF text rows and report:

- L0, superclass, toolset, and tool correct/total/accuracy;
- parameter semantic accuracy;
- multi-intent completeness and order accuracy;
- dangerous false-call rate;
- EOS→superclass, EOS→tool, EOS→first-token, and EOS→first-audio mean/p50/p95.

Historical results such as 91%, 97.34%, 97.57%, or 85.96% belong to other
stacks/runs. They are regression references only and must not be presented as
this implementation's measured result.
