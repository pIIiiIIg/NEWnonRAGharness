"""Small ChatTTS HTTP service with true incremental PCM streaming.

Adapted from StreamingModelHarness ``tts_service.py``. Models and the generated
speaker embedding remain local and are excluded from version control.
"""

from __future__ import annotations

import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)


class ChatTTSRuntime:
    def __init__(self) -> None:
        self.chat: Any = None
        self.params: Any = None
        self.lock = threading.Lock()

    def load(self) -> None:
        if self.chat is not None:
            return
        import ChatTTS

        chat = ChatTTS.Chat()
        local_path = os.getenv("CHATTTS_PATH", "").strip()
        if local_path:
            loaded = chat.load(
                compile=False, source="custom", custom_path=local_path
            )
        else:
            loaded = chat.load(compile=False, source="huggingface")
        if not loaded:
            raise RuntimeError("ChatTTS model failed to load")

        speaker_file = Path(
            os.getenv("TTS_SPEAKER_FILE", "spk_emb.txt")
        ).resolve()
        if speaker_file.exists():
            speaker = speaker_file.read_text(encoding="utf-8").strip()
        else:
            speaker = chat.sample_random_speaker()
            speaker_file.write_text(speaker, encoding="utf-8")
        self.params = ChatTTS.Chat.InferCodeParams(
            spk_emb=speaker,
            temperature=0.1,
            top_P=0.7,
            top_K=20,
            show_tqdm=False,
            stream_batch=int(os.getenv("TTS_STREAM_BATCH", "12")),
            pass_first_n_batches=0,
        )
        self.chat = chat

    @staticmethod
    def _pcm16(audio: Any) -> bytes:
        import numpy as np

        if audio.ndim > 1:
            audio = audio[0]
        return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()

    def synthesize_stream(self, text: str) -> Iterator[bytes]:
        self.load()
        with self.lock:
            for wavs in self.chat.infer(
                [text],
                params_infer_code=self.params,
                skip_refine_text=True,
                stream=True,
            ):
                audio = wavs[0]
                if audio is not None and audio.size:
                    yield self._pcm16(audio)


def make_handler(runtime: ChatTTSRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_GET(self) -> None:
            request = urlparse(self.path)
            if request.path != "/tts_stream":
                self.send_error(404)
                return
            text = parse_qs(request.query).get("text", [""])[0].strip()
            if not text:
                self.send_error(400, "text is required")
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/L16;rate=24000")
            self.end_headers()
            try:
                for chunk in runtime.synthesize_stream(text):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                logger.exception("ChatTTS synthesis failed")

        def log_message(self, *_: object) -> None:
            return

    return Handler


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    host = os.getenv("TTS_HOST", "127.0.0.1")
    port = int(os.getenv("TTS_PORT", "8852"))
    runtime = ChatTTSRuntime()
    runtime.load()
    logger.info("ChatTTS streaming service listening at http://%s:%d", host, port)
    ThreadingHTTPServer((host, port), make_handler(runtime)).serve_forever()


if __name__ == "__main__":
    main()
