import asyncio
import json
import base64
import os
import sys
import time
import logging
import re
from typing import Dict, Optional
from contextlib import asynccontextmanager
from pathlib import Path

# Load .env from server directory before anything else
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

import numpy as np
import torch
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline as hf_pipeline,
)
from groq import Groq

TTS_PROVIDER = os.getenv("TTS_PROVIDER", "kokoro")  # "kokoro" or "polly"

if TTS_PROVIDER == "kokoro":
    from kokoro import KPipeline

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = (
    "You are TalkMate, a friendly and helpful AI assistant. "
    "Keep your responses concise and conversational — ideally 2–3 sentences. "
    "Do not use markdown, bullet points, or special formatting. "
    "Speak naturally as if in a real conversation."
)


# ---------------------------------------------------------------------------
# Whisper STT
# ---------------------------------------------------------------------------


class WhisperProcessor:
    _instance: Optional["WhisperProcessor"] = None

    @classmethod
    def get_instance(cls) -> "WhisperProcessor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        # Prefer MPS on Apple Silicon, fall back to CPU
        if torch.backends.mps.is_available():
            self.device = "mps"
            self.torch_dtype = torch.float32  # MPS doesn't support float16 for Whisper
        elif torch.cuda.is_available():
            self.device = "cuda:0"
            self.torch_dtype = torch.float16
        else:
            self.device = "cpu"
            self.torch_dtype = torch.float32

        logger.info(f"Whisper device: {self.device}")

        model_id = "openai/whisper-tiny"
        logger.info(f"Loading {model_id}...")

        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        self.model.to(self.device)

        self.processor = AutoProcessor.from_pretrained(model_id)

        self.pipe = hf_pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=self.torch_dtype,
            device=self.device,
            chunk_length_s=30,
            return_timestamps=False,
        )

        logger.info("Whisper ready")

    async def transcribe(self, audio_bytes: bytes) -> Optional[str]:
        try:
            # Raw PCM int16 at 16 kHz from the VAD
            audio_array = (
                np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            )

            result = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self.pipe(audio_array)
            )

            text = result["text"].strip()
            logger.info(f"Transcription: '{text}'")

            if not text or len(text) < 3:
                return None

            noise = {"thank you", "thanks for watching", "you", ".", ""}
            if text.lower().strip() in noise:
                return None

            return text
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return None


# ---------------------------------------------------------------------------
# Groq LLM
# ---------------------------------------------------------------------------


class GroqProcessor:
    _instance: Optional["GroqProcessor"] = None

    @classmethod
    def get_instance(cls) -> "GroqProcessor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY)
        self.history = []
        self.max_history = 6  # keep last 3 exchanges
        logger.info(f"Groq LLM ready (model: {GROQ_MODEL})")

    async def generate(self, user_text: str) -> str:
        self.history.append({"role": "user", "content": user_text})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]

        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history

        try:
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=messages,
                    max_tokens=256,
                    temperature=0.7,
                ),
            )
            assistant_text = response.choices[0].message.content.strip()
            self.history.append({"role": "assistant", "content": assistant_text})
            logger.info(f"LLM response: '{assistant_text[:80]}...'")
            return assistant_text
        except Exception as e:
            logger.error(f"Groq error: {e}")
            return "Sorry, I had trouble generating a response."


# ---------------------------------------------------------------------------
# Kokoro TTS with word timings
# ---------------------------------------------------------------------------


class KokoroProcessor:
    _instance: Optional["KokoroProcessor"] = None

    @classmethod
    def get_instance(cls) -> "KokoroProcessor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        logger.info("Loading Kokoro TTS pipeline...")
        self.pipeline = KPipeline(lang_code="a")  # 'a' = American English
        self.voice = "af_sarah"
        logger.info("Kokoro TTS ready")

    def _synthesize_sync(self, text: str, split_pattern=None):
        """Run Kokoro pipeline synchronously and collect all segments."""
        audio_segments = []
        word_timings = []
        time_offset = 0.0

        generator = self.pipeline(
            text, voice=self.voice, speed=1, split_pattern=split_pattern
        )

        for result in generator:
            audio = result.audio.cpu().numpy()
            tokens = result.tokens

            for token in tokens:
                if token.start_ts is not None and token.end_ts is not None:
                    word_timings.append(
                        {
                            "word": token.text,
                            "start_time": (token.start_ts + time_offset) * 1000,
                            "end_time": (token.end_ts + time_offset) * 1000,
                        }
                    )

            audio_segments.append(audio)

            if len(audio) > 0:
                time_offset += len(audio) / 24000.0

        if audio_segments:
            return np.concatenate(audio_segments), word_timings
        return None, []

    async def synthesize(self, text: str, split_long: bool = False):
        split_pattern = r"[.!?。！？]+" if split_long and len(text) >= 100 else None
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: self._synthesize_sync(text, split_pattern)
        )


# ---------------------------------------------------------------------------
# AWS Polly TTS (fast cloud TTS for EC2 deployment)
# ---------------------------------------------------------------------------


class PollyProcessor:
    _instance: Optional["PollyProcessor"] = None
    SAMPLE_RATE = 16000

    @classmethod
    def get_instance(cls) -> "PollyProcessor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        import boto3

        self.client = boto3.client(
            "polly",
            region_name=os.getenv("AWS_REGION", "ap-southeast-1"),
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        )
        self.voice_id = os.getenv("POLLY_VOICE", "Joanna")
        self.engine = "neural"
        logger.info(f"AWS Polly ready (voice: {self.voice_id})")

    def _call_polly(self, text: str):
        # Parallel: audio + speech marks
        audio_resp = self.client.synthesize_speech(
            Text=text,
            OutputFormat="pcm",
            VoiceId=self.voice_id,
            Engine=self.engine,
            SampleRate=str(self.SAMPLE_RATE),
        )
        audio_bytes = audio_resp["AudioStream"].read()
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )

        marks_resp = self.client.synthesize_speech(
            Text=text,
            OutputFormat="json",
            SpeechMarkTypes=["word"],
            VoiceId=self.voice_id,
            Engine=self.engine,
        )
        marks_lines = (
            marks_resp["AudioStream"].read().decode("utf-8").strip().split("\n")
        )

        word_timings = []
        parsed = [json.loads(l) for l in marks_lines if l]
        for i, mark in enumerate(parsed):
            if mark.get("type") != "word":
                continue
            start_ms = mark["time"]
            end_ms = parsed[i + 1]["time"] if i + 1 < len(parsed) else start_ms + 300
            word_timings.append(
                {
                    "word": mark["value"],
                    "start_time": float(start_ms),
                    "end_time": float(end_ms),
                }
            )

        return audio_np, word_timings

    async def synthesize(self, text: str, split_long: bool = False):
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: self._call_polly(text)
        )

    @property
    def sample_rate(self):
        return self.SAMPLE_RATE


# ---------------------------------------------------------------------------
# Connection manager
# ---------------------------------------------------------------------------


class ConnectionManager:
    def __init__(self):
        self.active: Dict[str, WebSocket] = {}
        self.tasks: Dict[str, Optional[asyncio.Task]] = {}

    async def connect(self, ws: WebSocket, client_id: str):
        await ws.accept()
        self.active[client_id] = ws
        self.tasks[client_id] = None
        logger.info(f"Client {client_id} connected")

    def disconnect(self, client_id: str):
        self.active.pop(client_id, None)
        self.tasks.pop(client_id, None)
        logger.info(f"Client {client_id} disconnected")

    async def cancel_task(self, client_id: str):
        task = self.tasks.get(client_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self.tasks[client_id] = None

    def set_task(self, client_id: str, task: asyncio.Task):
        self.tasks[client_id] = task


manager = ConnectionManager()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


def get_tts():
    if TTS_PROVIDER == "polly":
        return PollyProcessor.get_instance()
    return KokoroProcessor.get_instance()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Initialising models (TTS: {TTS_PROVIDER})...")
    WhisperProcessor.get_instance()
    GroqProcessor.get_instance()
    get_tts()
    logger.info("All models ready")
    yield
    logger.info("Shutting down")


app = FastAPI(title="TalkMateAI macOS Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": time.time()}


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(websocket, client_id)

    whisper = WhisperProcessor.get_instance()
    groq = GroqProcessor.get_instance()
    tts = get_tts()

    try:
        await websocket.send_text(
            json.dumps({"status": "connected", "client_id": client_id})
        )

        # Keepalive task
        async def keepalive():
            while True:
                try:
                    await websocket.send_text(
                        json.dumps({"type": "ping", "timestamp": time.time()})
                    )
                    await asyncio.sleep(10)
                except Exception:
                    break

        keepalive_task = asyncio.create_task(keepalive())

        async def process_audio(audio_bytes: bytes):
            try:
                # Signal interrupt so frontend stops current speech
                await websocket.send_text(json.dumps({"interrupt": True}))

                # STT
                text = await whisper.transcribe(audio_bytes)
                if not text:
                    logger.info("No speech detected, skipping")
                    return

                # LLM
                reply = await groq.generate(text)
                if not reply:
                    return

                # TTS — split long replies into chunks for lower latency
                sentences = re.split(r"(?<=[.!?])\s+", reply)
                chunks = []
                current = ""
                for s in sentences:
                    if len(current) + len(s) > 120:
                        if current:
                            chunks.append(current.strip())
                        current = s
                    else:
                        current = (current + " " + s).strip()
                if current:
                    chunks.append(current.strip())

                sr = getattr(tts, "sample_rate", 24000)
                method = "polly" if TTS_PROVIDER == "polly" else "native_kokoro_timing"

                for chunk in chunks:
                    audio_np, word_timings = await tts.synthesize(chunk)
                    if audio_np is None or len(audio_np) == 0:
                        continue

                    audio_bytes_out = (audio_np * 32767).astype(np.int16).tobytes()
                    b64 = base64.b64encode(audio_bytes_out).decode("utf-8")

                    msg = {
                        "audio": b64,
                        "word_timings": word_timings,
                        "sample_rate": sr,
                        "method": method,
                    }
                    await websocket.send_text(json.dumps(msg))
                    logger.info(
                        f"Sent chunk: {len(audio_np)} samples, {len(word_timings)} timings"
                    )

                await websocket.send_text(json.dumps({"audio_complete": True}))

            except asyncio.CancelledError:
                logger.info("Processing cancelled")
                raise
            except Exception as e:
                logger.error(f"Processing error: {e}", exc_info=True)
                await websocket.send_text(json.dumps({"error": str(e)}))

        while True:
            data = await websocket.receive_text()

            try:
                msg = json.loads(data)
            except Exception:
                continue

            if "audio_segment" in msg:
                # Cancel any in-progress task
                await manager.cancel_task(client_id)

                audio_bytes = base64.b64decode(msg["audio_segment"])
                task = asyncio.create_task(process_audio(audio_bytes))
                manager.set_task(client_id, task)

            # image key accepted but ignored (no vision model on macOS build)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}")
    finally:
        keepalive_task.cancel()
        await manager.cancel_task(client_id)
        manager.disconnect(client_id)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
