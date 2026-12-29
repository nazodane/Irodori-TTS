#!/usr/bin/env python3
"""Lightweight stdlib-only client for the Irodori-TTS Speech Dispatcher daemon.

Avoids importing PyTorch so Speech Dispatcher invocations start in milliseconds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, BinaryIO

# Allow running directly as `python3 speech_dispatcher/client.py` from any cwd.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speech_dispatcher.config import default_socket_path  # noqa: E402

MAX_RESPONSE_HEADER_BYTES = 256 * 1024
IRODORI_SERVICE_UNIT = "irodori-tts-spd.service"
CONNECT_WAIT_ENV = "IRODORI_SPD_CONNECT_WAIT"
SOCKET_RETRY_INTERVAL_SECONDS = 0.1
SERVICE_STATE_TIMEOUT_SECONDS = 2.0
SERVICE_STATE_CHECK_INTERVAL_SECONDS = 1.0


def _read_header(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    """Read one newline-terminated JSON header line, returning (header, leftover bytes)."""
    buf = bytearray()
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            raise RuntimeError("Server closed connection before responding.")
        nl = chunk.find(b"\n")
        if nl != -1:
            buf.extend(chunk[:nl])
            leftover = chunk[nl + 1 :]
            break
        buf.extend(chunk)
        if len(buf) > MAX_RESPONSE_HEADER_BYTES:
            raise RuntimeError(
                f"Server response header exceeded {MAX_RESPONSE_HEADER_BYTES} bytes."
            )
    try:
        header = json.loads(buf.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid server response header: {exc}") from exc
    if not isinstance(header, dict):
        raise RuntimeError(f"Invalid server response header: {header!r}")
    return header, leftover


class _SocketReader:
    """Buffered reader that preserves bytes arriving after a newline."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._buf = bytearray()

    def readline(self, max_bytes: int = MAX_RESPONSE_HEADER_BYTES) -> bytes:
        while True:
            newline = self._buf.find(b"\n")
            if newline != -1:
                if newline > max_bytes:
                    raise RuntimeError(f"Server response line exceeded {max_bytes} bytes.")
                line = bytes(self._buf[:newline])
                del self._buf[: newline + 1]
                return line
            if len(self._buf) > max_bytes:
                raise RuntimeError(f"Server response line exceeded {max_bytes} bytes.")
            chunk = self._sock.recv(65536)
            if not chunk:
                raise RuntimeError("Server closed connection before responding.")
            self._buf.extend(chunk)

    def read_some(self, count: int) -> bytes:
        if self._buf:
            out = bytes(self._buf[:count])
            del self._buf[:count]
            return out
        return self._sock.recv(count)


def _parse_header_line(line: bytes) -> dict[str, Any]:
    try:
        header = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid server response header: {exc}") from exc
    if not isinstance(header, dict):
        raise RuntimeError(f"Invalid server response header: {header!r}")
    return header


def _copy_exact(reader: _SocketReader, count: int, sink: BinaryIO) -> None:
    remaining = count
    while remaining:
        chunk = reader.read_some(min(65536, remaining))
        if not chunk:
            raise RuntimeError(f"Truncated audio stream: {remaining} bytes missing.")
        sink.write(chunk)
        remaining -= len(chunk)


def _streaming_wav_header(sample_rate: int, channels: int, sample_width: int = 2) -> bytes:
    """Build a RIFF/WAVE header with unknown sizes for a continuous piped stream."""
    if sample_rate <= 0 or channels <= 0 or sample_width <= 0:
        raise ValueError("Streaming WAV geometry must be positive.")
    block_align = channels * sample_width
    byte_rate = sample_rate * block_align
    unknown_size = 0xFFFFFFFF
    return (
        b"RIFF"
        + struct.pack("<I", unknown_size)
        + b"WAVEfmt "
        + struct.pack(
            "<IHHIIHH",
            16,
            1,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            sample_width * 8,
        )
        + b"data"
        + struct.pack("<I", unknown_size)
    )


def _daemon_service_active(unit: str = IRODORI_SERVICE_UNIT) -> bool:
    """Return True when the systemd user Irodori daemon is running or starting."""
    try:
        proc = subprocess.run(
            [
                "systemctl",
                "--user",
                "show",
                "--property=ActiveState",
                "--no-pager",
                "--",
                unit,
            ],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "LC_ALL": "C"},
            timeout=SERVICE_STATE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == "ActiveState":
            return value.strip() in {"active", "activating", "reloading"}
    return False


def _connect_unix_socket(
    socket_path: Path,
    *,
    timeout: float,
    wait_seconds: float | None = 0.0,
) -> socket.socket:
    """Connect to the daemon socket, retrying while the daemon is still starting.

    The daemon creates its socket only after loading the model. Waiting here lets a
    Speech Dispatcher utterance queued during startup succeed instead of being lost.
    With ``wait_seconds=None``, wait up to ``timeout`` only when the systemd user
    service is active or starting, so a stopped daemon still fails immediately.
    """
    if wait_seconds is not None and (not math.isfinite(wait_seconds) or wait_seconds < 0.0):
        raise ValueError(f"wait_seconds must be finite and nonnegative, got {wait_seconds!r}")
    auto_service_wait = wait_seconds is None
    socket_path = Path(socket_path).expanduser()
    deadline = None if auto_service_wait else time.monotonic() + float(wait_seconds)
    next_service_check = math.inf
    while True:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(str(socket_path))
            return sock
        except FileNotFoundError:
            sock.close()
            error: OSError = FileNotFoundError(
                f"Irodori-TTS daemon socket not found: {socket_path}\n"
                "Start it with: python3 speech_dispatcher/server.py"
            )
        except ConnectionRefusedError as exc:
            sock.close()
            error = ConnectionRefusedError(
                f"Cannot connect to Irodori-TTS daemon at {socket_path}: {exc}"
            )
        except BaseException:
            sock.close()
            raise
        now = time.monotonic()
        if auto_service_wait and deadline is None:
            if not _daemon_service_active():
                raise error
            deadline = now + timeout
            next_service_check = now + SERVICE_STATE_CHECK_INTERVAL_SECONDS
        elif auto_service_wait and now >= next_service_check:
            next_service_check = now + SERVICE_STATE_CHECK_INTERVAL_SECONDS
            if not _daemon_service_active():
                raise error
        if deadline is not None and now >= deadline:
            raise error
        assert deadline is not None
        time.sleep(min(SOCKET_RETRY_INTERVAL_SECONDS, max(0.0, deadline - now)))


def send_request(
    socket_path: Path,
    payload: dict[str, Any],
    *,
    timeout: float = 120.0,
    wait_seconds: float | None = 0.0,
) -> tuple[dict[str, Any], bytes]:
    """Send one JSON request and return (header, binary body bytes)."""
    sock = _connect_unix_socket(
        Path(socket_path),
        timeout=timeout,
        wait_seconds=wait_seconds,
    )
    with sock:
        sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        header, leftover = _read_header(sock)
        if not header.get("ok"):
            raise RuntimeError(str(header.get("error", "Unknown server error")))
        raw_length = header.get("content_length", 0)
        if isinstance(raw_length, bool) or not isinstance(raw_length, int) or raw_length < 0:
            raise RuntimeError(f"Invalid content_length in server response: {raw_length!r}")
        content_length = raw_length
        body = bytearray(leftover)
        while len(body) < content_length:
            chunk = sock.recv(min(65536, content_length - len(body)))
            if not chunk:
                raise RuntimeError(
                    f"Truncated audio stream: received {len(body)} of {content_length} bytes."
                )
            body.extend(chunk)
        return header, bytes(body[:content_length])


def stream_request(
    socket_path: Path,
    payload: dict[str, Any],
    *,
    timeout: float = 120.0,
    wait_seconds: float | None = 0.0,
    sink: BinaryIO,
) -> dict[str, Any]:
    """Send a request and write audio to ``sink`` as each chunk arrives.

    When the daemon supports streaming, ``sink`` receives one continuous WAV stream
    (with unknown RIFF/data sizes) and each chunk is flushed immediately so the player
    can start before the whole transcript is synthesized. Servers without streaming
    support return the existing one-shot WAV response, which is also written to ``sink``.
    """
    sock = _connect_unix_socket(
        Path(socket_path),
        timeout=timeout,
        wait_seconds=wait_seconds,
    )
    with sock:
        sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        reader = _SocketReader(sock)
        header = _parse_header_line(reader.readline())
        if not header.get("ok"):
            raise RuntimeError(str(header.get("error", "Unknown server error")))

        if not header.get("streaming"):
            raw_length = header.get("content_length", 0)
            if isinstance(raw_length, bool) or not isinstance(raw_length, int) or raw_length < 0:
                raise RuntimeError(f"Invalid content_length in server response: {raw_length!r}")
            _copy_exact(reader, raw_length, sink)
            sink.flush()
            return header

        sample_rate = header.get("sample_rate")
        channels = header.get("channels")
        sample_width = header.get("sample_width", 2)
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise RuntimeError(f"Invalid sample_rate in server stream header: {sample_rate!r}")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
            raise RuntimeError(f"Invalid channels in server stream header: {channels!r}")
        if sample_width != 2:
            raise RuntimeError(
                f"Unsupported sample_width in server stream header: {sample_width!r}"
            )

        wrote_header = False
        while True:
            frame = _parse_header_line(reader.readline())
            if frame.get("ok") is False or frame.get("type") == "error":
                raise RuntimeError(str(frame.get("error", "Unknown server error")))
            kind = frame.get("type")
            if kind == "chunk":
                raw_length = frame.get("content_length")
                if (
                    isinstance(raw_length, bool)
                    or not isinstance(raw_length, int)
                    or raw_length < 0
                ):
                    raise RuntimeError(f"Invalid stream chunk length: {raw_length!r}")
                if (
                    frame.get("sample_rate", sample_rate) != sample_rate
                    or frame.get("channels", channels) != channels
                ):
                    raise RuntimeError("Server stream changed audio format mid-stream.")
                if not wrote_header:
                    sink.write(_streaming_wav_header(sample_rate, channels, sample_width))
                    wrote_header = True
                _copy_exact(reader, raw_length, sink)
                sink.flush()
            elif kind == "done":
                sink.flush()
                return frame
            else:
                raise RuntimeError(f"Invalid server stream frame: {frame!r}")


def _finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a number, got {value!r}") from exc
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError(f"must be finite, got {value!r}")
    return parsed


def _positive_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value!r}")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError(f"must be nonnegative, got {value!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send a synthesis request to the Irodori-TTS Speech Dispatcher daemon."
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=default_socket_path(),
        help="Unix domain socket path of the daemon.",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=120.0,
        help="Socket timeout in seconds.",
    )
    parser.add_argument(
        "--connect-wait",
        type=_nonnegative_float,
        default=None,
        help=(
            "Seconds to wait for the daemon socket while starting. By default, wait up to "
            f"--timeout while {IRODORI_SERVICE_UNIT} is active or starting, otherwise 0. "
            f"The {CONNECT_WAIT_ENV} environment variable overrides the default."
        ),
    )
    parser.add_argument("--voice", default=None, help="Voice profile name.")
    parser.add_argument(
        "--rate",
        type=_finite_float,
        default=0.0,
        help="Speech Dispatcher rate (-100..100).",
    )
    parser.add_argument(
        "--volume",
        type=_finite_float,
        default=100.0,
        help="Speech Dispatcher volume (-100..100).",
    )
    parser.add_argument(
        "--pitch",
        type=_finite_float,
        default=0.0,
        help="Speech Dispatcher pitch (-100..100).",
    )
    parser.add_argument("--language", default=None, help="Language code from Speech Dispatcher.")
    parser.add_argument(
        "--output", type=Path, default=None, help="Write WAV to this path instead of stdout."
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", default=None, help="Text to synthesize.")
    mode.add_argument("--stdin", action="store_true", help="Read text to synthesize from stdin.")
    mode.add_argument("--ping", action="store_true", help="Check if the daemon is reachable.")
    mode.add_argument(
        "--info",
        action="store_true",
        help="Print daemon runtime configuration and voice details as JSON.",
    )
    mode.add_argument("--list-voices", action="store_true", help="Print configured voice names.")
    return parser


def _resolve_connect_wait(args: argparse.Namespace) -> float | None:
    """Return an explicit socket wait, or None to wait only while the user service runs."""
    if args.connect_wait is not None:
        return float(args.connect_wait)
    raw_env = os.environ.get(CONNECT_WAIT_ENV)
    if raw_env is not None:
        try:
            wait_seconds = float(raw_env)
        except ValueError as exc:
            raise ValueError(
                f"{CONNECT_WAIT_ENV} must be a nonnegative finite number, got {raw_env!r}"
            ) from exc
        if not math.isfinite(wait_seconds) or wait_seconds < 0.0:
            raise ValueError(
                f"{CONNECT_WAIT_ENV} must be a nonnegative finite number, got {raw_env!r}"
            )
        return wait_seconds
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        wait_seconds = _resolve_connect_wait(args)
        if args.ping:
            header, _ = send_request(
                args.socket,
                {"cmd": "ping"},
                timeout=args.timeout,
                wait_seconds=wait_seconds,
            )
            print(json.dumps(header, ensure_ascii=False))
            return 0

        if args.info:
            header, _ = send_request(
                args.socket,
                {"cmd": "info"},
                timeout=args.timeout,
                wait_seconds=wait_seconds,
            )
            print(json.dumps(header, ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        if args.list_voices:
            header, _ = send_request(
                args.socket,
                {"cmd": "list_voices"},
                timeout=args.timeout,
                wait_seconds=wait_seconds,
            )
            for voice in header.get("voices", []):
                print(voice)
            return 0

        if args.text is not None:
            text = args.text
        else:
            text = sys.stdin.read()

        if not text.strip():
            return 0

        payload: dict[str, Any] = {
            "cmd": "synthesize",
            "text": text,
            "voice": args.voice,
            "rate": args.rate,
            "volume": args.volume,
            "pitch": args.pitch,
            "language": args.language,
        }
        if args.output is not None:
            _, wav_bytes = send_request(
                args.socket,
                payload,
                timeout=args.timeout,
                wait_seconds=wait_seconds,
            )
            if not wav_bytes:
                return 0
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(wav_bytes)
        else:
            payload["stream"] = True
            stream_request(
                args.socket,
                payload,
                timeout=args.timeout,
                wait_seconds=wait_seconds,
                sink=sys.stdout.buffer,
            )
        return 0
    except BrokenPipeError:
        return 0
    except Exception as exc:
        print(f"irodori-spd-client: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
