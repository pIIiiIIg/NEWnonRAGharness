# Demo acceptance — 2026-08-20

Training and the 6478 evaluation were not started.

## Real SoulX

- Source: `Soul-AILab/SoulX-Duplug` at
  `a0b9063843df69619b087b95b74597b2176910b8`.
- Model: `Soul-AILab/SoulX-Duplug-0.6B`, stored outside Git at
  `/mnt/data/models/SoulX-Duplug-0.6B`.
- Runtime: Python 3.10 venv under
  `/mnt/workspace/w30083650/soulx-demo-20260820`, GPU 2, WebSocket
  `ws://127.0.0.1:18850/turn`.
- Three existing WAV probes produced `idle → nonidle → speak`, populated
  `asr_buffer`, and final transcripts: “打开显示设置。” (12 events, final-chunk
  response 126.1 ms), “打开自动驻车。” (11 events, 120.4 ms), and
  “座椅头枕高度调到最大。” (16 events, 128.3 ms).
- Raw report: `/mnt/workspace/w30083650/soulx-demo-20260820/probe.json`.

## Real end-to-end evidence

Ports: SoulX 18850, Qwen engine 8853, ChatTTS 8852, realtime WebSocket
8860. Port 8007 was checked before and after and remained untouched.

- Binary browser-protocol audio:
  `idle×2 → nonidle×9 → speak`, six transcript partials, one final
  (“打开显示设置。”), one receipt, six Qwen deltas, and 18 ChatTTS audio
  deltas; total 8248.2 ms. Artifact: `.demo-run/audio-e2e.json`.
- Serial dependency run: two batches (`t1`, then dependent `t2`), two
  successful `demo_carsim` receipts, 14 Qwen deltas, 35 ChatTTS deltas, and
  receipts before response. Artifact: `.demo-run/serial-e2e.json`.
- Forced acceptance probe (`INTENT_MIN_CONFIDENCE=0.99`): two
  `agenda.confirmation_required` events expose class path, schema, arguments,
  confidence, threshold, and risk; approval produced two CarSim receipts.
  Rejection produced `cancelled=true`, `error=user_rejected`, and no dependent
  execution. Artifacts: `.demo-run/serial-confirm-e2e.json` and
  `.demo-run/serial-reject-e2e.json`.
- Parallel independent run: AC and reading-light tasks shared one batch and
  produced two successful CarSim receipts, eight Qwen deltas, and 23 ChatTTS
  deltas. Artifact: `.demo-run/parallel-e2e.json`.
- Parallel same-resource run: two HVAC tasks were separated into two batches.
  Both were safely rejected by schema validation for invalid/unknown
  parameters, demonstrating that resource locking does not bypass typed
  validation. Artifact: `.demo-run/parallel-lock-e2e.json`.

## Verification

On H20: compileall passed, 62 unit tests passed (one skipped), and Ruff passed.
`democtl.sh preflight` verified the real SoulX source/model/path/listener plus
Qwen and ChatTTS runtime dependencies.
