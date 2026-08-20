# Provenance

Checked on 2026-08-19. Source repositories were cloned into separate,
read-only inspection directories; the existing `fullduplexharness` worktree
was not modified.

## StreamingModelHarness

Canonical baseline used for this bootstrap:

- repository: `git@github.com:ISS-2030Lab/StreamingModelHarness.git`
- branch/commit: `main` at
  `0a1d84e0409c93831d7ea016e880faf4487f9b8a`
- relevant history:
  - `205aecd8508c5af4a347d080962d167fba3303ae` introduced the
    Qwen3-Omni model-side streaming pipeline;
  - `a42d3e8e5a808923e756cbc27117fdbe66ae4df1` wired the SoulX
    semantic turn-end sidecar;
  - `24f56663148d0487801e93e55e56a8fa3ea1bcd1` added incremental
    ChatTTS chunks.
- evidence-bearing source files:
  - `stream_engine.py` (git blob
    `1aa2fbc99330e2df982b51ab4a42acd73389f0e5`);
  - `omni_local_backend.py` (git blob
    `7857e5dc22a8093ffc1b74e1e957f199f48e40bd`);
  - `tts_service.py` (git blob
    `c9f3073fc953b943d7723b24afc5d290039f8f3c`);
  - `scripts/soulx/soulx_setup.sh` (git blob
    `a15a3b43a6c2ca868b53dcd3dcc62c31593fe21b`).

Cross-check:

- repository: `git@github.com:pIIiiIIg/StreamingModelHarness.git`
- default branch/commit: `automation/agent-h20-loop` at
  `d4ba5fe750a625b0d1a49dce834d5ba13e1a0022`
- all four relevant blobs listed above are byte-identical to the organization
  repository. The personal repository adds later experiment automation but
  does not change the streaming foundation, so it was not used as a different
  implementation source.

The migrated modules are reduced, package-shaped adaptations:

- `src/nonrag_streaming/qwen_engine.py` retains incremental one-second AuT
  encoding, persistent KV feeding, greedy token deltas, and cancellation;
- `src/nonrag_streaming/soulx.py` retains the 160 ms float32 WebSocket protocol
  and `idle/nonidle/speak/blank` state handling;
- `src/nonrag_streaming/tts_service.py` retains ChatTTS incremental inference
  and connection-delimited PCM streaming;
- `src/nonrag_streaming/clients.py` exposes those transports without carrying
  the source repository's RAG, car-control, benchmark, UI, or private-data
  layers.

### License status

Neither inspected StreamingModelHarness revision contains `LICENSE`, `COPYING`,
or equivalent licensing terms. This document preserves authorship and exact
revisions but does not invent a license grant. Confirm repository-owner
authorization before distributing these adaptations outside the intended
project.

## SoulX-Duplug upstream

The two StreamingModelHarness repositories contain the SoulX client wiring and
setup script, but **not** the SoulX inference server itself. The actual server
source is:

- repository: `https://github.com/Soul-AILab/SoulX-Duplug.git`
- branch/commit observed: `main` at
  `a0b9063843df69619b087b95b74597b2176910b8`
- license: Apache License 2.0
- model artifacts: `Soul-AILab/SoulX-Duplug-0.6B` (not copied here)

This repository only implements the documented client wire protocol. It does
not vendor the SoulX server, model weights, tokenizer, or ASR assets.

Contract rechecked against `README.md`, `example_client.py`, and `server.py` at
the pinned revision on 2026-08-20: WebSocket path `/turn`; JSON text requests
with `type=audio`, stable `session_id`, and base64 little-endian float32 audio;
16 kHz input with 2560-sample (160 ms) chunks; `turn_state` responses containing
`idle`, `nonidle`, `speak`, or `blank` plus optional `text`, `asr_segment`, and
`asr_buffer`. Demo deployment keeps the checkout in an isolated workspace and
the Hugging Face snapshot under `/mnt/data/models`; neither is vendored here.

## Excluded material

No model weights, speaker embeddings, credentials, logs, benchmark audio,
evaluation datasets, generated reports, or tool catalogs were migrated.
