# Qwen3-Omni shared-backbone Intent Head

> **Data-governance correction (2026-08-20):** the 6478 CMTF corpus is
> evaluation-only. Every 8B/Omni head, K choice, fitted policy, threshold and
> metric below that used it or its derivatives is an
> `INVALID_FOR_TRAINING` pipeline experiment. It is not a production result.
> Training is paused until the independent source is confirmed. See
> `DATA_BOUNDARY.md`.

## Production boundary

The default production path is:

`SoulX ASR/EOS → Qwen3-Omni audio tower + Thinker → shared hierarchical heads
→ static authorization/CMTF/router/typed parameters → same Omni response
generation → independent streaming TTS`.

`QwenStreamSession._feed(..., capture_intent=True)` installs a temporary
forward-pre-hook on `Qwen3OmniMoeThinkerForConditionalGeneration.lm_head`.
Its input is the final Thinker hidden state from the same audio streaming
forward that updates the session KV cache. The hook retains only a
session-local float32 sum and token count. At SoulX commit,
`QwenStreamSession.classify_intent` mean-pools that accumulator and runs the
four lightweight matmuls. It does not call an OpenAI/vLLM endpoint and does not
run a second LLM forward.

The engine protocol has `intent.partial` and `intent.commit`. Request IDs,
per-connection sessions, accumulator generations, cancellation resets, and the
existing turn/TTL/text-similarity fence prevent stale partial reuse. The final
response still uses the existing KV cache. Streaming TTS remains a separate
service and is unchanged.

The minimal upstream-sensitive patch is the temporary `lm_head`
forward-pre-hook in `src/nonrag_streaming/qwen_engine.py`; no Transformers or
vLLM fork is required. If a future upstream model bypasses `lm_head`, startup
smoke must fail with “LM-head boundary was not observed” rather than falling
back to a sidecar.

## Training and split contract

Only a user-confirmed independent corpus may be split into train/cal/dev. The
6478 CMTF corpus must never be split, featurized or calibrated for training.
The trainers and feature extractors require a hash-locked source approval and
an eval denylist, and currently fail closed.

`training/intent_head/extract_omni_features.py` uses the same Omni audio tower
and Thinker boundary. A manifest row must point to the real or already-generated
audio corresponding to the labelled query. SoulX text is provenance/auxiliary
input only; it never selects a text backbone in production. Missing-audio rows
may be admitted only to the training split with `modality=text`, and the
exported metadata records their exact ratio. Calibration and strict holdout
must be audio; `train_cached_features.py` rejects non-audio holdout and any
sample-ID overlap.

The cached-feature trainer freezes Omni, applies hierarchical masked
cross-entropy, inverse-frequency class balancing, complete sibling sets as
same-family hard negatives, and an optional contrastive term. Top-layer Omni
LoRA is not authorized until this frozen-head baseline is measured and shown
insufficient.

For 16 H20s, discover host allocation first and launch one read-only shard per
GPU using `RANK`, `WORLD_SIZE`, and explicit `CUDA_VISIBLE_DEVICES`. Each rank
writes `features-rank-R-of-W.jsonl`; it opens no port and must not touch 8007.
Across two hosts, assign globally unique ranks 0–15 and a shared/readable
manifest. Stop only recorded launcher/worker PIDs, never `pkill -f`.

## Calibration and reporting status

The checked-in `math-cmtf-20260819` results came from Qwen3-8B text features.
Its K=35, temperatures, alpha/beta/gamma, margins, gates, 21/49–56 ms latency
figures, and accuracy are mechanism prototypes only. Production loading rejects
that calibration provenance.

The invalid H20 pipeline experiment is recorded in
`eval/results/omni-shared-20260819/REPORT.md`. It extracted 1566 generated-audio
features and 6478 Omni Thinker text auxiliaries, with strict audio-only
calibration/holdout and no group leakage inside that invalid split. Omni
calibration selected K=10 and new temperatures/policy values, but those values
are invalid because the entire source was evaluation-only.

The measured head-only result is not release quality: strict audio holdout is
100.00% L0, 83.13% superclass, 66.88% Toolset, and 4.38% tool. The safe gate
therefore selects 100% fast-Omni prompt fallback and zero accepted head calls.
Raw-prediction audit reproduces 4.38% before CMTF calibration. Artifact label
order and executor/internal/taxonomy mappings are consistent, masked and global
Toolset accuracy are both 66.88%, and every hierarchical prediction keeps its
tool inside its selected Toolset. However, the gold-Toolset tool oracle is only
11.25% and the correctly-predicted-Toolset conditional tool accuracy is 6.54%.
The cause is sparse class coverage plus text-to-audio shift, not a 546-way
masking or ID-order bug. The audio-only mean-linear baseline is 0% tool; mixed
mean-linear is 4.38%. Of 546 taxonomy tools, 249 have no audio training example
and at least 161 have no available example in either modality.

This is not evidence to lower safety gates or restore the 8B sidecar. A small
top-Thinker LoRA remains conditional on frozen-head failure and genuinely idle
H20 capacity. At audit time every reachable H20 retained a long-running
64–71 GiB service, so neither LoRA nor hidden-state re-extraction was launched.

The same-forward hook itself passed a real internal-engine probe. Across 32
paired runs its overhead was below measurement noise, while post-EOS pooling
and head compute measured 2.82/2.90/2.96 ms p50/p90/p95. Independent streaming
TTS and port 8007 were untouched.
