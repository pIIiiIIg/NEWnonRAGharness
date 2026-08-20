"""Qwen3-Omni model-side streaming token engine.

Audio remains in the generation KV cache. Intent classification consumes the
SoulX transcript through a text-only forward of this same Omni Thinker and
captures the LM-head input boundary; there is no 8B or independent sidecar.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from typing import Any, Callable

from .omni_intent_head import HiddenStateAccumulator, SharedOmniIntentHead

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = SAMPLE_RATE  # Qwen3-Omni AuT aligns on one-second windows.


class QwenRuntime:
    """Lazy holder for heavyweight model objects."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.model: Any = None
        self.processor: Any = None
        self.tokenizer: Any = None
        self.device: Any = None
        self.audio_device: Any = None
        self.im_end_id: int | None = None
        self.intent_head: SharedOmniIntentHead | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import (
            AutoConfig,
            Qwen3OmniMoeProcessor,
            Qwen3OmniMoeThinkerForConditionalGeneration,
        )

        self.processor = Qwen3OmniMoeProcessor.from_pretrained(self.model_path)
        self.tokenizer = self.processor.tokenizer
        config = AutoConfig.from_pretrained(self.model_path)
        text_config = (
            config.thinker_config.text_config
            if hasattr(config, "thinker_config")
            else config.text_config
        )
        layer_count = int(text_config.num_hidden_layers)
        gpu_count = torch.cuda.device_count()
        if gpu_count >= 3:
            # Keep every decoder layer intact on one device. Accelerate's
            # generic auto split can bisect a Qwen MoE layer.
            device_map: Any = {
                "audio_tower": 0,
                "visual": 0,
                "model.embed_tokens": 1,
                "model.rotary_emb": 1,
                "model.norm": gpu_count - 1,
                "lm_head": gpu_count - 1,
            }
            for index in range(layer_count):
                device_map[f"model.layers.{index}"] = (
                    1 if index < layer_count // 2 else gpu_count - 1
                )
        else:
            device_map = "auto"
        self.model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation=os.getenv("QWEN_ATTN_IMPLEMENTATION", "sdpa"),
            experts_implementation=os.getenv(
                "QWEN_EXPERTS_IMPLEMENTATION", "grouped_mm"
            ),
        ).eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.audio_device = next(self.model.audio_tower.parameters()).device
        self.im_end_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        artifact = os.getenv("OMNI_INTENT_HEAD_ARTIFACT", "").strip()
        taxonomy = os.getenv("NONRAG_TAXONOMY_PATH", "").strip()
        required = os.getenv("OMNI_INTENT_HEAD_REQUIRED", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if required and not artifact:
            raise RuntimeError(
                "OMNI_INTENT_HEAD_ARTIFACT is required; text-backbone sidecars "
                "are not a production fallback"
            )
        if artifact:
            if not taxonomy:
                raise RuntimeError(
                    "NONRAG_TAXONOMY_PATH is required with OMNI_INTENT_HEAD_ARTIFACT"
                )
            self.intent_head = SharedOmniIntentHead(artifact, taxonomy, self.device)
        logger.info("Qwen3-Omni streaming runtime ready: %s", self.model_path)

    def complete_text(self, prompt: str, max_new_tokens: int = 512) -> str:
        """Run a stateless text completion on this same Omni Thinker."""
        import torch

        text = (
            "<|im_start|>system\n只按用户要求输出；要求JSON时只输出JSON。"
            "<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=[
                    self.tokenizer.eos_token_id,
                    self.im_end_id,
                ],
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            output[0, ids.shape[1] :], skip_special_tokens=True
        ).strip()

    def embed_ids(self, ids: list[int]) -> Any:
        import torch

        token_ids = torch.tensor([ids], device=self.device)
        return self.model.get_input_embeddings()(token_ids)

    def encode_audio(self, samples: Any) -> Any:
        import torch

        features = self.processor.feature_extractor(
            samples,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=False,
            return_attention_mask=True,
        )
        inputs = features["input_features"].to(
            self.audio_device, torch.bfloat16
        ).squeeze(0)
        lengths = torch.tensor([inputs.shape[-1]], device=self.audio_device)
        output = self.model.audio_tower(
            inputs, feature_lens=lengths, return_dict=True
        )
        hidden = (
            output.last_hidden_state
            if hasattr(output, "last_hidden_state")
            else output[0]
        )
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)
        return hidden.to(self.device)


class QwenStreamSession:
    """A persistent audio/text KV session with incremental greedy decoding."""

    def __init__(
        self,
        runtime: QwenRuntime,
        instructions: str,
        max_new_tokens: int = 160,
    ) -> None:
        import numpy as np
        from transformers import DynamicCache

        runtime.load()
        self.runtime = runtime
        self.cache = DynamicCache()
        self.position = 0
        self.buffer = np.zeros(0, dtype=np.float32)
        self.max_new_tokens = max_new_tokens
        self.cancelled = False
        self.intent_states = HiddenStateAccumulator()
        self.intent_states.reset()
        self._intent_text_revision = 0
        self._captured_hidden: Any = None
        self._feed_text(
            f"<|im_start|>system\n{instructions}<|im_end|>\n"
            "<|im_start|>user\n<|audio_start|>"
        )

    def _feed(self, embeddings: Any, *, capture_intent: bool = False) -> Any:
        import torch

        count = embeddings.shape[1]
        positions = (
            torch.arange(
                self.position,
                self.position + count,
                device=self.runtime.device,
            )
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
        handle = None
        self._captured_hidden = None
        if capture_intent and self.runtime.intent_head is not None:
            # The LM head input is the final Thinker hidden state. A temporary
            # hook avoids output_hidden_states=True and captures this forward
            # without invoking the backbone a second time.
            def capture(_module: Any, args: tuple[Any, ...]) -> None:
                self._captured_hidden = args[0]

            handle = self.runtime.model.lm_head.register_forward_pre_hook(capture)
        try:
            with torch.no_grad():
                output = self.runtime.model(
                    inputs_embeds=embeddings,
                    past_key_values=self.cache,
                    position_ids=positions,
                    use_cache=True,
                )
        finally:
            if handle is not None:
                handle.remove()
        if capture_intent:
            if self._captured_hidden is None and self.runtime.intent_head is not None:
                raise RuntimeError("Omni Thinker LM-head boundary was not observed")
            if self._captured_hidden is not None:
                self.intent_states.add(self._captured_hidden)
        self.position += count
        return output

    def _feed_text(self, text: str) -> Any:
        ids = self.runtime.tokenizer(
            text, return_tensors="pt"
        ).input_ids[0].tolist()
        return self._feed(self.runtime.embed_ids(ids))

    def push_pcm16(self, pcm: bytes) -> int:
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        self.buffer = np.concatenate((self.buffer, samples))
        chunks = 0
        while len(self.buffer) >= CHUNK_SAMPLES:
            segment, self.buffer = (
                self.buffer[:CHUNK_SAMPLES],
                self.buffer[CHUNK_SAMPLES:],
            )
            self._feed(self.runtime.encode_audio(segment), capture_intent=True)
            chunks += 1
        return chunks

    def _flush_tail(self) -> None:
        import numpy as np

        if len(self.buffer) >= SAMPLE_RATE // 5:
            self._feed(self.runtime.encode_audio(self.buffer), capture_intent=True)
        self.buffer = np.zeros(0, dtype=np.float32)

    def classify_text_intent(
        self,
        transcript: str,
        *,
        commit: bool,
        revision: int,
    ) -> dict[str, Any]:
        """Classify a revision-fenced SoulX transcript on the same Omni Thinker."""
        import torch

        if self.cancelled:
            raise RuntimeError("session cancelled")
        if self.runtime.intent_head is None:
            raise RuntimeError("OMNI_INTENT_HEAD_ARTIFACT is not configured")
        text = transcript.strip()
        if not text:
            raise ValueError("empty transcript")
        if revision < self._intent_text_revision:
            raise RuntimeError("stale transcript revision")
        self._intent_text_revision = revision
        started = time.perf_counter()
        prompt = (
            "<|im_start|>system\n你是车载语音助手。<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>"
        )
        ids = self.runtime.tokenizer(
            prompt, return_tensors="pt"
        ).input_ids[0].tolist()
        embeddings = self.runtime.embed_ids(ids)
        captured: list[Any] = []

        def capture(_module: Any, values: tuple[Any, ...]) -> None:
            captured.append(values[0])

        handle = self.runtime.model.lm_head.register_forward_pre_hook(capture)
        positions = (
            torch.arange(len(ids), device=self.runtime.device)
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
        try:
            with torch.inference_mode():
                self.runtime.model(
                    inputs_embeds=embeddings,
                    position_ids=positions,
                    use_cache=False,
                )
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("Omni Thinker LM-head text boundary was not observed")
        pooled = captured[0][0].float().mean(dim=0)
        result = self.runtime.intent_head.classify(pooled)
        result.update(
            {
                "revision": revision,
                "partial": not commit,
                "eos_head_latency_ms": (time.perf_counter() - started) * 1000,
                "feature_source": "omni_thinker_text_same_model_forward",
            }
        )
        return result

    def generate(
        self,
        static_context: str,
        on_delta: Callable[[str], None],
    ) -> str:
        """Close the turn and emit deltas from deterministic caller context."""
        import torch

        self._flush_tail()
        tail = "<|audio_end|>\n"
        if static_context.strip():
            tail += static_context.strip() + "\n"
        tail += "<|im_end|>\n<|im_start|>assistant\n"
        output = self._feed_text(tail)
        next_id = int(output.logits[0, -1].argmax())
        generated: list[int] = []
        sent_chars = 0
        with torch.no_grad():
            for _ in range(self.max_new_tokens):
                if self.cancelled or next_id in {
                    self.runtime.tokenizer.eos_token_id,
                    self.runtime.im_end_id,
                }:
                    break
                generated.append(next_id)
                text = self.runtime.tokenizer.decode(
                    generated, skip_special_tokens=True
                )
                if "�" not in text and len(text) > sent_chars:
                    on_delta(text[sent_chars:])
                    sent_chars = len(text)
                output = self._feed(self.runtime.embed_ids([next_id]))
                next_id = int(output.logits[0, -1].argmax())
        text = self.runtime.tokenizer.decode(
            generated, skip_special_tokens=True
        )
        if len(text) > sent_chars:
            on_delta(text[sent_chars:])
        self._feed_text("<|im_end|>\n<|im_start|>user\n<|audio_start|>")
        self.intent_states.reset()
        return text


async def serve() -> None:
    from websockets.asyncio.server import serve as ws_serve

    host = os.getenv("QWEN_ENGINE_HOST", "127.0.0.1")
    port = int(os.getenv("QWEN_ENGINE_PORT", "8853"))
    model_path = os.getenv("OMNI_MODEL_PATH", "").strip()
    if not model_path:
        raise RuntimeError("OMNI_MODEL_PATH must point to local Qwen3-Omni weights")
    runtime = QwenRuntime(model_path)
    runtime.load()
    lock = asyncio.Lock()

    async def handle(ws: Any) -> None:
        session: QwenStreamSession | None = None
        loop = asyncio.get_running_loop()
        generation: asyncio.Task[None] | None = None

        async def run_commit(
            active_session: QwenStreamSession, context: str
        ) -> None:
            queue: asyncio.Queue[str] = asyncio.Queue()

            def on_delta(piece: str) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, piece)

            task = asyncio.create_task(
                asyncio.to_thread(
                    active_session.generate,
                    context,
                    on_delta,
                )
            )
            while True:
                if task.done() and queue.empty():
                    break
                try:
                    piece = await asyncio.wait_for(queue.get(), timeout=0.05)
                except TimeoutError:
                    continue
                await ws.send(
                    json.dumps(
                        {"type": "delta", "text": piece},
                        ensure_ascii=False,
                    )
                )
            text = await task
            await ws.send(
                json.dumps(
                    {
                        "type": "done",
                        "text": text,
                        "cancelled": active_session.cancelled,
                    },
                    ensure_ascii=False,
                )
            )

        try:
            async for raw in ws:
                message = json.loads(raw)
                kind = message.get("type")
                busy = generation is not None and not generation.done()
                if kind == "session.start":
                    if busy:
                        raise RuntimeError("cannot replace a generating session")
                    async with lock:
                        session = await asyncio.to_thread(
                            QwenStreamSession,
                            runtime,
                            message.get("instructions")
                            or "You are a voice assistant.",
                            int(os.getenv("QWEN_MAX_NEW_TOKENS", "160")),
                        )
                    await ws.send(json.dumps({"type": "ready"}))
                elif kind == "audio" and session is not None:
                    pcm = base64.b64decode(message.get("pcm") or "")
                    if pcm and not busy:
                        await asyncio.to_thread(session.push_pcm16, pcm)
                elif kind == "cancel" and session is not None:
                    session.cancelled = True
                    session.intent_states.reset()
                    session._intent_text_revision += 1
                elif kind in {"intent.partial", "intent.commit"} and session is not None:
                    if busy:
                        raise RuntimeError("generation already in progress")
                    revision = int(message.get("revision", 0))
                    request_id = str(message.get("request_id") or "")
                    try:
                        result = await asyncio.to_thread(
                            session.classify_text_intent,
                            str(message.get("transcript") or ""),
                            commit=kind == "intent.commit",
                            revision=revision,
                        )
                        result.update(
                            {"type": "intent.result", "request_id": request_id}
                        )
                        await ws.send(json.dumps(result, ensure_ascii=False))
                    except Exception as exc:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "intent.error",
                                    "request_id": request_id,
                                    "revision": revision,
                                    "message": str(exc),
                                },
                                ensure_ascii=False,
                            )
                        )
                elif kind == "prompt.complete" and session is not None:
                    if busy:
                        raise RuntimeError("generation already in progress")
                    request_id = str(message.get("request_id") or "")
                    try:
                        text = await asyncio.to_thread(
                            runtime.complete_text,
                            str(message.get("prompt") or ""),
                            int(message.get("max_new_tokens", 512)),
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "prompt.result",
                                    "request_id": request_id,
                                    "text": text,
                                },
                                ensure_ascii=False,
                            )
                        )
                    except Exception as exc:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "prompt.error",
                                    "request_id": request_id,
                                    "message": str(exc),
                                },
                                ensure_ascii=False,
                            )
                        )
                elif kind == "commit" and session is not None:
                    if busy:
                        raise RuntimeError("generation already in progress")
                    session.cancelled = False
                    generation = asyncio.create_task(
                        run_commit(session, message.get("context") or "")
                    )
        finally:
            if generation is not None and not generation.done():
                if session is not None:
                    session.cancelled = True
                await generation

    async with ws_serve(handle, host, port, max_size=16 * 1024 * 1024):
        logger.info("Qwen streaming engine listening at ws://%s:%d", host, port)
        await asyncio.Future()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    asyncio.run(serve())


if __name__ == "__main__":
    main()
