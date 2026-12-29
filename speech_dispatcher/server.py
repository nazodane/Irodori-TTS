#!/usr/bin/env python3
"""Persistent Unix-socket synthesis daemon for Speech Dispatcher.

Keeps Irodori-TTS loaded in memory across ``spd-say`` invocations and Speech Dispatcher
idle timeouts (``Timeout 5`` by default).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import queue
import secrets
import select
import signal
import socket
import socketserver
import stat
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python3 speech_dispatcher/server.py` from any cwd.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speech_dispatcher.config import (  # noqa: E402
    ServerConfig,
    VoiceProfile,
    apply_text_prefix,
    default_config_path,
    default_precision_for_device,
    default_socket_path,
    rate_to_duration_scale,
    volume_to_gain,
)
from speech_dispatcher.long_text import (  # noqa: E402
    PARAGRAPH_PAUSE_SECONDS,
    SENTENCE_PAUSE_SECONDS,
    TextChunk,
    iter_sentence_to_fit,
    segment_text,
    split_text_for_synthesis,
)

MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB safety cap per JSON command line.
CLIENT_IO_TIMEOUT = 30.0
STREAM_PREFETCH_CHUNKS = 2
STREAM_QUEUE_POLL_SECONDS = 0.05
STREAM_WORKER_JOIN_SECONDS = 0.5


def _configure_cuda_allocator() -> None:
    """Prevent fragmentation across the variable shapes of long-text chunks.

    PyTorch reads this setting when CUDA is initialized, so it must be set before torch
    is first imported. A user-supplied value is left untouched.
    """
    if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


_configure_cuda_allocator()


def _release_cuda_cache(runtime: Any) -> None:
    """Return unused CUDA allocator blocks to the driver after a synthesis step.

    The daemon is long-lived and synthesizes chunks of different lengths back to back.
    Without this, cached blocks that cannot satisfy the next chunk's shape stay reserved
    while new allocations fail. Live weights and CUDA graph state are unaffected.
    """
    if not any(
        getattr(getattr(runtime, attribute, None), "type", None) == "cuda"
        for attribute in ("model_device", "codec_device")
    ):
        return
    import torch

    torch.cuda.empty_cache()


@dataclass(frozen=True)
class PcmChunk:
    """One streamed piece of PCM16LE audio, including any silence before it."""

    pcm: bytes
    sample_rate: int
    channels: int
    paragraph: int
    duration: float
    pause_seconds: float


def encode_pcm16_raw_bytes(audio_tensor: Any, gain: float = 1.0) -> tuple[bytes, int]:
    """Encode a (channels, samples) float tensor as interleaved PCM16LE and return channels."""
    import torch

    audio = audio_tensor.detach().to(device="cpu", dtype=torch.float32)
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    elif audio.ndim != 2:
        raise ValueError(f"Expected mono/stereo audio, got shape {tuple(audio.shape)}")
    if gain != 1.0:
        audio = audio * float(gain)
    pcm = (audio.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
    channels = int(pcm.shape[0])
    # Interleave channels if stereo/multi-channel.
    raw = pcm.transpose(0, 1).contiguous().numpy().tobytes()
    return raw, channels


def _silence_pcm16_bytes(sample_rate: int, channels: int, seconds: float) -> bytes:
    """Return a block of PCM16LE silence with the same frame count as the WAV join path."""
    frames = int(round(float(seconds) * int(sample_rate)))
    if frames <= 0:
        return b""
    return b"\x00\x00" * (frames * int(channels))


def encode_pcm16_wav_bytes(audio_tensor: Any, sample_rate: int, gain: float = 1.0) -> bytes:
    """Encode a (channels, samples) float tensor into PCM_16 WAV bytes in memory."""
    raw, channels = encode_pcm16_raw_bytes(audio_tensor, gain=gain)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(raw)
    return buf.getvalue()


def _join_audio_chunks(audios: list[Any], paragraph_indices: list[int], sample_rate: int) -> Any:
    """Concatenate chunk audio, inserting the specified silence at sentence breaks."""
    import torch

    if not audios:
        return torch.zeros((1, 0), dtype=torch.float32)
    if len(audios) != len(paragraph_indices):
        raise ValueError("Audio chunks and paragraph indices must have the same length.")

    prepared = []
    for audio in audios:
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        elif audio.ndim != 2:
            raise ValueError(f"Expected mono/stereo chunk audio, got shape {tuple(audio.shape)}")
        prepared.append(audio)

    channels = int(prepared[0].shape[0])
    dtype = prepared[0].dtype
    device = prepared[0].device
    parts = []
    for index, (audio, paragraph) in enumerate(zip(prepared, paragraph_indices, strict=True)):
        if int(audio.shape[0]) != channels:
            raise ValueError("All audio chunks must have the same channel count.")
        if index:
            gap = (
                PARAGRAPH_PAUSE_SECONDS
                if paragraph != paragraph_indices[index - 1]
                else SENTENCE_PAUSE_SECONDS
            )
            gap_samples = int(round(gap * sample_rate))
            if gap_samples > 0:
                parts.append(torch.zeros((channels, gap_samples), dtype=dtype, device=device))
        parts.append(audio)
    return torch.cat(parts, dim=-1)


def _client_disconnected(sock: socket.socket) -> bool:
    """Return True if the peer closed the connection while waiting for synthesis."""
    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        data = sock.recv(1, socket.MSG_PEEK)
        return data == b""
    except OSError:
        return True


def _send_json_line(conn: socket.socket, payload: dict[str, Any]) -> None:
    line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    conn.sendall(line)


def _read_json_line(conn: socket.socket) -> dict[str, Any]:
    buf = bytearray()
    while True:
        chunk = conn.recv(4096)
        if not chunk:
            break
        nl = chunk.find(b"\n")
        if nl != -1:
            if len(buf) + nl > MAX_REQUEST_BYTES:
                raise ValueError(f"Request line exceeded {MAX_REQUEST_BYTES} bytes.")
            buf.extend(chunk[:nl])
            break
        buf.extend(chunk)
        if len(buf) > MAX_REQUEST_BYTES:
            raise ValueError(f"Request line exceeded {MAX_REQUEST_BYTES} bytes.")
    if not buf:
        raise ValueError("Empty request.")
    try:
        obj = json.loads(buf.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid request JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Request JSON must be an object.")
    return obj


def _request_float(req: dict[str, Any], key: str, default: float) -> float:
    value = req.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{key}' must be a number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"'{key}' must be finite.")
    return result


def validate_runtime_files(config: ServerConfig) -> None:
    """Fail before loading the model if configured checkpoint or reference WAVs are missing."""
    if config.checkpoint is not None:
        ckpt_file = Path(config.checkpoint).expanduser().resolve()
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")
    for name, profile in config.voices.items():
        if profile.ref_wav is None:
            continue
        ref_path = Path(profile.ref_wav).expanduser()
        if not ref_path.is_file():
            raise FileNotFoundError(f"Reference WAV for voice {name!r} not found: {ref_path}")


def _prepare_socket_path(sock_path: Path) -> None:
    """Create the socket parent and remove a stale socket without deleting real files."""
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if not sock_path.exists() and not sock_path.is_symlink():
        return
    if not stat.S_ISSOCK(sock_path.lstat().st_mode):
        raise RuntimeError(f"Socket path exists and is not a Unix socket: {sock_path}")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(1.0)
        probe.connect(str(sock_path))
    except (ConnectionRefusedError, FileNotFoundError):
        sock_path.unlink()
        return
    except OSError as exc:
        raise RuntimeError(f"Cannot probe existing socket {sock_path}: {exc}") from exc
    finally:
        probe.close()
    raise RuntimeError(f"A server is already listening on {sock_path}")


class SynthesisEngine:
    """Wrapper around InferenceRuntime with Speech Dispatcher voice/parameter handling."""

    def __init__(self, config: ServerConfig) -> None:
        from irodori_tts.inference_runtime import (
            InferenceRuntime,
            RuntimeKey,
            default_runtime_device,
            download_hf_checkpoint,
        )

        self.config = config
        self._lock = threading.Lock()

        validate_runtime_files(config)
        if config.checkpoint is not None:
            ckpt_path = str(Path(config.checkpoint).expanduser().resolve())
        else:
            assert config.hf_checkpoint is not None
            print(f"[irodori-spd] Resolving checkpoint: {config.hf_checkpoint}", flush=True)
            ckpt_path = str(download_hf_checkpoint(config.hf_checkpoint))

        model_device = config.model_device or default_runtime_device()
        codec_device = config.codec_device or model_device
        default_precision = default_precision_for_device(model_device)
        model_precision = config.model_precision or default_precision
        codec_precision = config.codec_precision or default_precision
        self.model_device = model_device
        self.codec_device = codec_device
        self.model_precision = model_precision
        self.codec_precision = codec_precision

        key = RuntimeKey(
            checkpoint=ckpt_path,
            model_device=model_device,
            codec_repo=config.codec_repo,
            model_precision=model_precision,
            codec_device=codec_device,
            codec_precision=codec_precision,
            low_vram=config.low_vram,
            pin_memory=config.pin_memory,
        )
        print(
            f"[irodori-spd] Loading model on {model_device} ({model_precision}), "
            f"codec on {codec_device} ({codec_precision}), low_vram={config.low_vram}",
            flush=True,
        )
        t0 = time.monotonic()
        self.runtime = InferenceRuntime.from_key(key)
        elapsed = time.monotonic() - t0
        print(f"[irodori-spd] Model loaded in {elapsed:.2f}s", flush=True)

        self.sample_rate = int(self.runtime.codec.sample_rate)

        if config.warmup and config.warmup_text:
            print("[irodori-spd] Running warmup synthesis...", flush=True)
            t1 = time.monotonic()
            warmup_voice, _profile = config.resolve_voice(None)
            self.synthesize(text=config.warmup_text, voice=warmup_voice, rate=0.0, volume=100.0)
            print(f"[irodori-spd] Warmup finished in {time.monotonic() - t1:.2f}s", flush=True)

    def describe(self) -> dict[str, Any]:
        """Return runtime and voice configuration for diagnostics clients."""
        cfg = self.config
        return {
            "checkpoint": cfg.checkpoint or cfg.hf_checkpoint,
            "model_device": self.model_device,
            "model_precision": self.model_precision,
            "codec_device": self.codec_device,
            "codec_precision": self.codec_precision,
            "low_vram": cfg.low_vram,
            "pin_memory": cfg.pin_memory,
            "sample_rate": self.sample_rate,
            "t_schedule_mode": cfg.t_schedule_mode,
            "num_steps": cfg.num_steps,
            "cfg_guidance_mode": cfg.cfg_guidance_mode,
            "cfg_scale_text": cfg.cfg_scale_text,
            "cfg_scale_speaker": cfg.cfg_scale_speaker,
            "cfg_scale_voice": cfg.cfg_scale_voice,
            "cfg_scale_style": cfg.cfg_scale_style,
            "rf_cuda_graph": cfg.rf_cuda_graph,
            "mf_cuda_graph": cfg.mf_cuda_graph,
            "trim_tail": cfg.trim_tail,
            "voices": {
                name: {
                    "ref_wav": profile.ref_wav,
                    "voice_caption": profile.voice_caption,
                    "style_caption": profile.style_caption,
                    "text_prefix": profile.text_prefix,
                    "text_suffix": profile.text_suffix,
                    "duration_scale": profile.duration_scale,
                    "seed": profile.seed,
                }
                for name, profile in cfg.voices.items()
            },
        }

    def _sampling_request(
        self,
        *,
        text: str,
        profile: VoiceProfile,
        duration_scale: float,
        seed: int,
    ) -> Any:
        from irodori_tts.inference_runtime import SamplingRequest

        return SamplingRequest(
            text=text,
            voice_caption=profile.voice_caption,
            style_caption=profile.style_caption,
            ref_wav=profile.ref_wav,
            duration_scale=duration_scale,
            seed=seed,
            num_steps=self.config.num_steps,
            t_schedule_mode=self.config.t_schedule_mode,
            cfg_guidance_mode=self.config.cfg_guidance_mode,
            cfg_scale_text=self.config.cfg_scale_text,
            cfg_scale_speaker=self.config.cfg_scale_speaker,
            cfg_scale_voice=self.config.cfg_scale_voice,
            cfg_scale_style=self.config.cfg_scale_style,
            rf_cuda_graph=self.config.rf_cuda_graph,
            mf_cuda_graph=self.config.mf_cuda_graph,
            trim_tail=self.config.trim_tail,
            split_long_text=False,
        )

    def _count_text_tokens(self, text: str) -> int:
        from irodori_tts.text_normalization import normalize_text

        normalized = normalize_text(text, preserve_tags=True).strip()
        if not normalized:
            return 0
        return int(self.runtime.tokenizer.encode(normalized).numel())

    def _max_clip_seconds(self) -> float:
        codec = self.runtime.codec
        hop_length = int(codec.decode_hop_length)
        sample_rate = int(codec.decode_sample_rate)
        if hop_length <= 0 or sample_rate <= 0:
            raise ValueError("Codec frame geometry must be positive.")
        return float(self.runtime.defaults.max_clip_frames) * hop_length / float(sample_rate)

    def _prepared_text_exceeds_limit(
        self,
        prepared_text: str,
        *,
        profile: VoiceProfile,
        duration_scale: float,
        seed: int,
    ) -> bool:
        if self._count_text_tokens(prepared_text) > int(self.runtime.defaults.max_text_len):
            return True
        req = self._sampling_request(
            text=prepared_text,
            profile=profile,
            duration_scale=duration_scale,
            seed=seed,
        )
        try:
            predicted_seconds = float(self.runtime.predict_seconds(req))
        finally:
            _release_cuda_cache(self.runtime)
        tolerance = 1.0 / float(self.runtime.codec.decode_sample_rate)
        return predicted_seconds >= self._max_clip_seconds() - tolerance

    def _is_registered_voice(self, voice: str | None) -> bool:
        if voice is None:
            return False
        name = voice.strip()
        if not name or name.lower() == "none":
            return False
        return name in self.config.voices

    def synthesize(
        self,
        *,
        text: str,
        voice: str | None = None,
        rate: float = 0.0,
        volume: float = 100.0,
        pitch: float = 0.0,  # Accepted for protocol compatibility; unused by Irodori-TTS.
        language: str | None = None,
        conn: socket.socket | None = None,
    ) -> tuple[bytes, int, float]:
        del pitch, language
        voice_name, profile = self.config.resolve_voice(voice)
        if not apply_text_prefix(text, profile.text_prefix, profile.text_suffix):
            return b"", self.sample_rate, 0.0
        gain = volume_to_gain(volume)
        if gain <= 0.0:
            return b"", self.sample_rate, 0.0

        duration_scale = rate_to_duration_scale(rate, base_scale=profile.duration_scale)
        effective_seed = profile.seed if profile.seed is not None else secrets.randbits(63)
        limit_cache: dict[str, bool] = {}

        def too_long(raw_text: str) -> bool:
            prepared = apply_text_prefix(raw_text, profile.text_prefix, profile.text_suffix)
            if not prepared:
                return False
            cached = limit_cache.get(prepared)
            if cached is not None:
                return cached
            exceeds = self._prepared_text_exceeds_limit(
                prepared,
                profile=profile,
                duration_scale=duration_scale,
                seed=effective_seed,
            )
            limit_cache[prepared] = exceeds
            return exceeds

        with self._lock:
            if conn is not None and _client_disconnected(conn):
                print("[irodori-spd] Skipping cancelled request", flush=True)
                return b"", self.sample_rate, 0.0
            chunks = split_text_for_synthesis(text, too_long=too_long)
            if not chunks:
                return b"", self.sample_rate, 0.0
            if len(chunks) > 1 and not self._is_registered_voice(voice):
                raise ValueError(
                    "invalid_argument: splitting text requires a registered voice profile; "
                    f"got voice={voice!r}."
                )

            audios: list[Any] = []
            paragraph_indices: list[int] = []
            result_sample_rate: int | None = None
            synth_ms = 0.0
            for chunk_index, chunk in enumerate(chunks):
                if chunk_index and conn is not None and _client_disconnected(conn):
                    print("[irodori-spd] Skipping cancelled request", flush=True)
                    return b"", self.sample_rate, 0.0
                prepared = apply_text_prefix(chunk.text, profile.text_prefix, profile.text_suffix)
                if not prepared:
                    continue
                req = self._sampling_request(
                    text=prepared,
                    profile=profile,
                    duration_scale=duration_scale,
                    seed=effective_seed,
                )
                t0 = time.monotonic()
                try:
                    result = self.runtime.synthesize(req)
                finally:
                    synth_ms += (time.monotonic() - t0) * 1000.0
                    _release_cuda_cache(self.runtime)
                chunk_sample_rate = int(result.sample_rate)
                if result_sample_rate is None:
                    result_sample_rate = chunk_sample_rate
                elif chunk_sample_rate != result_sample_rate:
                    raise ValueError("Synthesized chunks returned different sample rates.")
                audio = result.audio
                if audio.ndim == 1:
                    audio = audio.unsqueeze(0)
                audios.append(audio)
                paragraph_indices.append(chunk.paragraph)

            if not audios or result_sample_rate is None:
                return b"", self.sample_rate, 0.0
            combined_audio = _join_audio_chunks(audios, paragraph_indices, result_sample_rate)
            duration_s = float(combined_audio.shape[-1]) / float(result_sample_rate)
            wav_bytes = encode_pcm16_wav_bytes(combined_audio, result_sample_rate, gain=gain)

        if len(chunks) > 1:
            print(
                f"[irodori-spd] split text into {len(chunks)} chunks "
                f"(sentence={SENTENCE_PAUSE_SECONDS:g}s, "
                f"paragraph={PARAGRAPH_PAUSE_SECONDS:g}s pauses)",
                flush=True,
            )
        print(
            f"[irodori-spd] voice={voice_name} chars={len(text)} chunks={len(audios)} "
            f"rate={rate:.0f} scale={duration_scale:.2f} vol={volume:.0f} "
            f"audio={duration_s:.2f}s synth={synth_ms:.0f}ms",
            flush=True,
        )
        return wav_bytes, result_sample_rate, duration_s

    def iter_pcm_chunks(
        self,
        *,
        text: str,
        voice: str | None = None,
        rate: float = 0.0,
        volume: float = 100.0,
        pitch: float = 0.0,  # Accepted for protocol compatibility; unused by Irodori-TTS.
        language: str | None = None,
        conn: socket.socket | None = None,
    ):
        """Yield each synthesized chunk as PCM16LE so callers can play it immediately.

        Planning is lazy for registered voices: a sentence's length prediction happens only
        when it is reached, so playback starts after the first sentence instead of waiting
        for every sentence's duration estimate. The leading pause before a chunk is included
        in its ``pcm`` bytes. Encoding uses the same gain and pause rounding as
        :meth:`synthesize`, so concatenated streamed PCM matches the non-streamed WAV body.
        """
        del pitch, language
        voice_name, profile = self.config.resolve_voice(voice)
        if not apply_text_prefix(text, profile.text_prefix, profile.text_suffix):
            return
        gain = volume_to_gain(volume)
        if gain <= 0.0:
            return

        duration_scale = rate_to_duration_scale(rate, base_scale=profile.duration_scale)
        effective_seed = profile.seed if profile.seed is not None else secrets.randbits(63)
        limit_cache: dict[str, bool] = {}

        def too_long(raw_text: str) -> bool:
            prepared = apply_text_prefix(raw_text, profile.text_prefix, profile.text_suffix)
            if not prepared:
                return False
            cached = limit_cache.get(prepared)
            if cached is not None:
                return cached
            exceeds = self._prepared_text_exceeds_limit(
                prepared,
                profile=profile,
                duration_scale=duration_scale,
                seed=effective_seed,
            )
            limit_cache[prepared] = exceeds
            return exceeds

        def lazy_chunks():
            for segment in segment_text(text):
                for part in iter_sentence_to_fit(segment.text, too_long=too_long):
                    yield TextChunk(text=part, paragraph=segment.paragraph)

        emitted = 0
        result_sample_rate: int | None = None
        channels: int | None = None
        total_frames = 0
        synth_ms = 0.0
        previous_paragraph: int | None = None

        with self._lock:
            if not self._is_registered_voice(voice):
                planned = split_text_for_synthesis(text, too_long=too_long)
                if len(planned) > 1:
                    raise ValueError(
                        "invalid_argument: splitting text requires a registered voice profile; "
                        f"got voice={voice!r}."
                    )
                chunks = planned
            else:
                chunks = lazy_chunks()

            if conn is not None and _client_disconnected(conn):
                print("[irodori-spd] Skipping cancelled request", flush=True)
                return

            for chunk in chunks:
                if emitted and conn is not None and _client_disconnected(conn):
                    print("[irodori-spd] Skipping cancelled request", flush=True)
                    return
                prepared = apply_text_prefix(chunk.text, profile.text_prefix, profile.text_suffix)
                if not prepared:
                    continue
                req = self._sampling_request(
                    text=prepared,
                    profile=profile,
                    duration_scale=duration_scale,
                    seed=effective_seed,
                )
                t0 = time.monotonic()
                try:
                    result = self.runtime.synthesize(req)
                finally:
                    synth_ms += (time.monotonic() - t0) * 1000.0
                    _release_cuda_cache(self.runtime)
                chunk_sample_rate = int(result.sample_rate)
                if result_sample_rate is None:
                    result_sample_rate = chunk_sample_rate
                elif chunk_sample_rate != result_sample_rate:
                    raise ValueError("Synthesized chunks returned different sample rates.")
                raw, chunk_channels = encode_pcm16_raw_bytes(result.audio, gain=gain)
                if channels is None:
                    channels = chunk_channels
                elif chunk_channels != channels:
                    raise ValueError("Synthesized chunks returned different channel counts.")

                pause_seconds = 0.0
                pause_pcm = b""
                if emitted:
                    assert previous_paragraph is not None
                    pause_seconds = (
                        PARAGRAPH_PAUSE_SECONDS
                        if chunk.paragraph != previous_paragraph
                        else SENTENCE_PAUSE_SECONDS
                    )
                    pause_pcm = _silence_pcm16_bytes(
                        chunk_sample_rate, chunk_channels, pause_seconds
                    )
                pcm = pause_pcm + raw
                total_frames += len(pcm) // (chunk_channels * 2)
                emitted += 1
                previous_paragraph = chunk.paragraph
                raw_frames = len(raw) // (chunk_channels * 2)
                yield PcmChunk(
                    pcm=pcm,
                    sample_rate=chunk_sample_rate,
                    channels=chunk_channels,
                    paragraph=chunk.paragraph,
                    duration=raw_frames / float(chunk_sample_rate),
                    pause_seconds=pause_seconds,
                )

        if emitted and result_sample_rate is not None:
            duration_s = total_frames / float(result_sample_rate)
            if emitted > 1:
                print(
                    f"[irodori-spd] split text into {emitted} chunks "
                    f"(sentence={SENTENCE_PAUSE_SECONDS:g}s, "
                    f"paragraph={PARAGRAPH_PAUSE_SECONDS:g}s pauses)",
                    flush=True,
                )
            print(
                f"[irodori-spd] voice={voice_name} chars={len(text)} chunks={emitted} "
                f"rate={rate:.0f} scale={duration_scale:.2f} vol={volume:.0f} "
                f"audio={duration_s:.2f}s synth={synth_ms:.0f}ms",
                flush=True,
            )


def _send_stream_chunk(conn: socket.socket, chunk: PcmChunk) -> None:
    _send_json_line(
        conn,
        {
            "type": "chunk",
            "content_length": len(chunk.pcm),
            "sample_rate": chunk.sample_rate,
            "channels": chunk.channels,
            "paragraph": chunk.paragraph,
            "duration": round(chunk.duration, 4),
            "pause": round(chunk.pause_seconds, 4),
        },
    )
    if chunk.pcm:
        conn.sendall(chunk.pcm)


def _stream_chunk_producer(
    chunks: Any,
    out_queue: queue.Queue[tuple[str, Any]],
    stop_event: threading.Event,
) -> None:
    """Synthesize chunks ahead on a worker while the sender waits on playback backpressure."""

    def put(item: tuple[str, Any]) -> bool:
        while not stop_event.is_set():
            try:
                out_queue.put(item, timeout=STREAM_QUEUE_POLL_SECONDS)
                return True
            except queue.Full:
                continue
        return False

    error: BaseException | None = None
    try:
        for next_chunk in chunks:
            if stop_event.is_set():
                return
            if not put(("chunk", next_chunk)):
                return
    except BaseException as exc:
        error = exc
    finally:
        try:
            chunks.close()
        except BaseException as exc:
            if error is None:
                error = exc
        if not stop_event.is_set():
            if error is None:
                put(("done", None))
            elif isinstance(error, Exception):
                put(("error", error))
            else:
                put(("error", RuntimeError(f"Streaming synthesis failed: {error!r}")))


def _handle_streaming_synthesis(
    conn: socket.socket,
    engine: Any,
    *,
    text: str,
    voice: str | None,
    rate: float,
    volume: float,
    pitch: float,
    language: str | None,
) -> None:
    chunks = engine.iter_pcm_chunks(
        text=text,
        voice=voice,
        rate=rate,
        volume=volume,
        pitch=pitch,
        language=language,
        conn=conn,
    )
    out_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=STREAM_PREFETCH_CHUNKS)
    stop_event = threading.Event()
    producer = threading.Thread(
        target=_stream_chunk_producer,
        args=(chunks, out_queue, stop_event),
        name="irodori-stream-producer",
        daemon=True,
    )
    producer.start()
    try:
        kind, item = out_queue.get()
        if kind == "done":
            _send_json_line(
                conn,
                {
                    "ok": True,
                    "content_length": 0,
                    "sample_rate": int(engine.sample_rate),
                    "duration": 0.0,
                },
            )
            return
        if kind == "error":
            raise item
        if kind != "chunk":
            raise RuntimeError(f"Invalid stream producer message: {kind!r}")
        first: PcmChunk = item
        sample_rate = int(first.sample_rate)
        channels = int(first.channels)
        total_frames = 0
        chunk: PcmChunk | None = first
        try:
            # A player consumes audio in real time, so sending a long chunk can block on
            # backpressure for the chunk's full playback duration. The request-read timeout
            # must not abort an active stream; disconnect detection still uses select().
            conn.settimeout(None)
            # Wait for the first chunk before announcing a stream: validation errors still
            # arrive as a normal {"ok": false} header that old clients understand.
            _send_json_line(
                conn,
                {
                    "ok": True,
                    "streaming": True,
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "sample_width": 2,
                },
            )
            while chunk is not None:
                if chunk.sample_rate != sample_rate or chunk.channels != channels:
                    raise ValueError("Synthesized chunks returned inconsistent audio formats.")
                _send_stream_chunk(conn, chunk)
                total_frames += len(chunk.pcm) // (channels * 2)
                kind, item = out_queue.get()
                if kind == "chunk":
                    chunk = item
                elif kind == "done":
                    chunk = None
                elif kind == "error":
                    raise item
                else:  # pragma: no cover - producer only sends known kinds
                    raise RuntimeError(f"Invalid stream producer message: {kind!r}")
            _send_json_line(
                conn,
                {
                    "type": "done",
                    "ok": True,
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "duration": round(total_frames / float(sample_rate), 4),
                },
            )
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as exc:
            print(
                f"[irodori-spd] Error during streaming synthesis: {exc}",
                file=sys.stderr,
                flush=True,
            )
            try:
                _send_json_line(conn, {"type": "error", "ok": False, "error": str(exc)})
            except OSError:
                pass
    finally:
        stop_event.set()
        producer.join(timeout=STREAM_WORKER_JOIN_SECONDS)


class _RequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        conn: socket.socket = self.request
        server: _UnixServer = self.server  # type: ignore[assignment]
        try:
            conn.settimeout(CLIENT_IO_TIMEOUT)
            req = _read_json_line(conn)
            cmd = req.get("cmd", "synthesize")
            if not isinstance(cmd, str):
                raise ValueError("'cmd' must be a string.")

            if cmd == "ping":
                _send_json_line(
                    conn,
                    {
                        "ok": True,
                        "sample_rate": server.engine.sample_rate,
                        "voices": list(server.engine.config.voices.keys()),
                    },
                )
                return

            if cmd == "list_voices":
                _send_json_line(
                    conn,
                    {
                        "ok": True,
                        "voices": list(server.engine.config.voices.keys()),
                    },
                )
                return

            if cmd == "info":
                _send_json_line(
                    conn,
                    {
                        "ok": True,
                        "sample_rate": server.engine.sample_rate,
                        "voices": list(server.engine.config.voices.keys()),
                        "runtime": server.engine.describe(),
                    },
                )
                return

            if cmd != "synthesize":
                _send_json_line(conn, {"ok": False, "error": f"Unknown command: {cmd!r}"})
                return

            text = req.get("text", "")
            if not isinstance(text, str):
                raise ValueError("'text' must be a string.")
            voice = req.get("voice")
            if voice is not None and not isinstance(voice, str):
                raise ValueError("'voice' must be a string or null.")
            rate = _request_float(req, "rate", 0.0)
            volume = _request_float(req, "volume", 100.0)
            pitch = _request_float(req, "pitch", 0.0)
            language = req.get("language")
            if language is not None and not isinstance(language, str):
                raise ValueError("'language' must be a string or null.")
            stream = req.get("stream", False)
            if not isinstance(stream, bool):
                raise ValueError("'stream' must be a boolean.")

            if stream and callable(getattr(server.engine, "iter_pcm_chunks", None)):
                _handle_streaming_synthesis(
                    conn,
                    server.engine,
                    text=text,
                    voice=voice,
                    rate=rate,
                    volume=volume,
                    pitch=pitch,
                    language=language,
                )
                return

            wav_bytes, sample_rate, duration_s = server.engine.synthesize(
                text=text,
                voice=voice,
                rate=rate,
                volume=volume,
                pitch=pitch,
                language=language,
                conn=conn,
            )
            _send_json_line(
                conn,
                {
                    "ok": True,
                    "content_length": len(wav_bytes),
                    "sample_rate": sample_rate,
                    "duration": round(duration_s, 4),
                },
            )
            if wav_bytes:
                conn.sendall(wav_bytes)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            print(f"[irodori-spd] Error handling request: {exc}", file=sys.stderr, flush=True)
            try:
                _send_json_line(conn, {"ok": False, "error": str(exc)})
            except OSError:
                pass


class _UnixServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, socket_path: str, handler_class: type, engine: SynthesisEngine) -> None:
        self.engine = engine
        super().__init__(socket_path, handler_class)


def _nonnegative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a number, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and nonnegative, got {value!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Persistent Irodori-TTS daemon for Speech Dispatcher."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"JSON config file (default: {default_config_path()} if it exists).",
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=default_socket_path(),
        help="Unix domain socket path to listen on.",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate the effective config and runtime files, then exit without loading the model.",
    )
    parser.add_argument("--hf-checkpoint", default=None, help="Override HF checkpoint repo ID.")
    parser.add_argument("--checkpoint", default=None, help="Override local checkpoint path.")
    parser.add_argument("--codec-repo", default=None, help="Override DACVAE codec repo ID.")
    parser.add_argument("--model-device", default=None, help="Override model device.")
    parser.add_argument("--codec-device", default=None, help="Override codec device.")
    parser.add_argument("--model-precision", default=None, help="Override model precision.")
    parser.add_argument("--codec-precision", default=None, help="Override codec precision.")
    parser.add_argument(
        "--low-vram",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep idle CUDA weights in system RAM between syntheses.",
    )
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override pinned-memory use.",
    )
    parser.add_argument(
        "--t-schedule-mode",
        choices=("linear", "nonuniform", "sway"),
        default=None,
        help="Override RF schedule mode.",
    )
    parser.add_argument("--num-steps", type=int, default=None, help="Override sampling step count.")
    parser.add_argument(
        "--cfg-guidance-mode",
        choices=("independent", "alternating"),
        default=None,
        help="Override CFG guidance mode.",
    )
    for field_name in (
        "cfg_scale_text",
        "cfg_scale_speaker",
        "cfg_scale_voice",
        "cfg_scale_style",
    ):
        parser.add_argument(
            f"--{field_name.replace('_', '-')}",
            type=_nonnegative_float,
            default=None,
            help=f"Override {field_name}.",
        )
    parser.add_argument(
        "--rf-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override RF CUDA Graph use.",
    )
    parser.add_argument(
        "--mf-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override MeanFlow CUDA Graph use.",
    )
    parser.add_argument(
        "--trim-tail",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override tail trimming of decoded audio.",
    )
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run a short warmup synthesis on startup.",
    )
    parser.add_argument("--warmup-text", default=None, help="Override warmup synthesis text.")
    return parser


def _load_config_with_overrides(args: argparse.Namespace) -> ServerConfig:
    base_dir: Path | None = None
    if args.config is not None:
        raw_path = args.config.expanduser().resolve()
        if not raw_path.exists():
            raise FileNotFoundError(f"Config file not found: {raw_path}")
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        base_dir = raw_path.parent
    else:
        default_path = default_config_path()
        if default_path.exists():
            raw = json.loads(default_path.read_text(encoding="utf-8"))
            base_dir = default_path.resolve().parent
        else:
            raw = {}

    if args.checkpoint is not None:
        raw["checkpoint"] = args.checkpoint
        raw["hf_checkpoint"] = None
    elif args.hf_checkpoint is not None:
        raw["hf_checkpoint"] = args.hf_checkpoint
        raw["checkpoint"] = None

    for field_name in (
        "codec_repo",
        "model_device",
        "codec_device",
        "model_precision",
        "codec_precision",
        "low_vram",
        "pin_memory",
        "t_schedule_mode",
        "num_steps",
        "cfg_guidance_mode",
        "cfg_scale_text",
        "cfg_scale_speaker",
        "cfg_scale_voice",
        "cfg_scale_style",
        "rf_cuda_graph",
        "mf_cuda_graph",
        "trim_tail",
        "warmup",
        "warmup_text",
    ):
        value = getattr(args, field_name)
        if value is not None:
            raw[field_name] = value

    return ServerConfig.from_dict(raw, base_dir=base_dir)


def _print_config_summary(config: ServerConfig, socket_path: Path) -> None:
    checkpoint = config.checkpoint or config.hf_checkpoint
    print("[irodori-spd] Configuration OK", flush=True)
    print(f"[irodori-spd] Checkpoint: {checkpoint}", flush=True)
    print(f"[irodori-spd] Socket: {socket_path}", flush=True)
    print(f"[irodori-spd] Voices: {', '.join(config.voices.keys())}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = _load_config_with_overrides(args)
    sock_path = Path(args.socket).expanduser()

    if args.check_config:
        validate_runtime_files(config)
        _print_config_summary(config, sock_path)
        return 0

    _prepare_socket_path(sock_path)

    engine = SynthesisEngine(config)
    server = _UnixServer(str(sock_path), _RequestHandler, engine)
    os.chmod(sock_path, 0o600)

    def _shutdown(signum: int, _frame: Any) -> None:
        print(f"[irodori-spd] Received signal {signum}, shutting down...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"[irodori-spd] Listening on {sock_path}", flush=True)
    print(f"[irodori-spd] Voices: {', '.join(config.voices.keys())}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if sock_path.exists():
            sock_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
