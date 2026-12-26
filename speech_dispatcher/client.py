#!/usr/bin/env python3
"""Lightweight stdlib-only client for the Irodori-TTS Speech Dispatcher daemon.

Avoids importing PyTorch so Speech Dispatcher invocations start in milliseconds.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python3 speech_dispatcher/client.py` from any cwd.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speech_dispatcher.config import default_socket_path  # noqa: E402

MAX_RESPONSE_HEADER_BYTES = 256 * 1024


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


def send_request(
    socket_path: Path,
    payload: dict[str, Any],
    *,
    timeout: float = 120.0,
) -> tuple[dict[str, Any], bytes]:
    """Send one JSON request and return (header, binary body bytes)."""
    socket_path = Path(socket_path).expanduser()
    if not socket_path.exists():
        raise FileNotFoundError(
            f"Irodori-TTS daemon socket not found: {socket_path}\n"
            "Start it with: python3 speech_dispatcher/server.py"
        )
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(socket_path))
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.ping:
            header, _ = send_request(args.socket, {"cmd": "ping"}, timeout=args.timeout)
            print(json.dumps(header, ensure_ascii=False))
            return 0

        if args.info:
            header, _ = send_request(args.socket, {"cmd": "info"}, timeout=args.timeout)
            print(json.dumps(header, ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        if args.list_voices:
            header, _ = send_request(args.socket, {"cmd": "list_voices"}, timeout=args.timeout)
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
        _, wav_bytes = send_request(args.socket, payload, timeout=args.timeout)
        if not wav_bytes:
            return 0

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(wav_bytes)
        else:
            sys.stdout.buffer.write(wav_bytes)
            sys.stdout.buffer.flush()
        return 0
    except BrokenPipeError:
        return 0
    except Exception as exc:
        print(f"irodori-spd-client: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
