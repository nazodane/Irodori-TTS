#!/usr/bin/env python3
"""Lightweight stdlib-only client for the Irodori-TTS Speech Dispatcher daemon.

Avoids importing PyTorch so Speech Dispatcher invocations start in milliseconds.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any


def default_socket_path() -> Path:
    override = os.environ.get("IRODORI_SPD_SOCKET")
    if override:
        return Path(override).expanduser()
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / "irodori-tts-spd.sock"
    return Path("/tmp") / f"irodori-tts-spd-{os.getuid()}.sock"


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
    header = json.loads(buf.decode("utf-8"))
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
        content_length = int(header.get("content_length", 0))
        body = bytearray(leftover)
        while len(body) < content_length:
            chunk = sock.recv(min(65536, content_length - len(body)))
            if not chunk:
                raise RuntimeError(
                    f"Truncated audio stream: received {len(body)} of {content_length} bytes."
                )
            body.extend(chunk)
        return header, bytes(body[:content_length])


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
    parser.add_argument("--timeout", type=float, default=120.0, help="Socket timeout in seconds.")
    parser.add_argument("--voice", default=None, help="Voice profile name.")
    parser.add_argument(
        "--rate", type=float, default=0.0, help="Speech Dispatcher rate (-100..100)."
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=100.0,
        help="Speech Dispatcher volume (-100..100).",
    )
    parser.add_argument(
        "--pitch",
        type=float,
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
    mode.add_argument("--list-voices", action="store_true", help="Print configured voice names.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.ping:
            header, _ = send_request(args.socket, {"cmd": "ping"}, timeout=args.timeout)
            print(json.dumps(header, ensure_ascii=False))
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
