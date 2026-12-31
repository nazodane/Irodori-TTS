#!/usr/bin/env python3
"""Speech Dispatcher output module for Irodori-TTS.

The module receives the complete utterance over Speech Dispatcher's module protocol and
feeds it to ``client.py`` through stdin. Passing the text over the protocol avoids the
execve argument-size limit that breaks shell pipelines at roughly 43,000 Japanese
characters. Synthesized WAV audio is streamed directly into the configured playback
command while the module's command loop stays available for STOP/PAUSE/QUIT.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

CLIENT_PATH = Path(__file__).resolve().parent / "client.py"
_SPEAK_WRAPPER_RE = re.compile(r"<speak>(.*)</speak>", re.DOTALL)
_RESUME_MARKERS_RE = re.compile(r"speak\s+(.*?)\s+speak", re.DOTALL)
_NUMERIC_SETTINGS = frozenset({"rate", "pitch", "volume", "pitch_range"})


@dataclass(frozen=True)
class VoiceEntry:
    language: str
    voice_type: str
    name: str


@dataclass(frozen=True)
class ModuleConfig:
    play_command: str
    voices: tuple[VoiceEntry, ...]
    default_voice: str
    debug: int = 0

    @classmethod
    def load(cls, path: Path) -> ModuleConfig:
        """Parse the module configuration strictly, naming the offending line on failure."""
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"Cannot read module config {path}: {exc}") from exc

        play_command: str | None = None
        default_voice: str | None = None
        debug = 0
        voices: list[VoiceEntry] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            try:
                parts = shlex.split(line, comments=True, posix=True)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: invalid quoting: {exc}") from exc
            if not parts:
                continue
            directive = parts[0]
            if directive == "Debug":
                if len(parts) != 2:
                    raise ValueError(f"{path}:{lineno}: Debug expects one integer")
                try:
                    debug = int(parts[1])
                except ValueError as exc:
                    raise ValueError(f"{path}:{lineno}: Debug expects an integer") from exc
                if debug < 0:
                    raise ValueError(f"{path}:{lineno}: Debug must be nonnegative")
            elif directive == "PlayCommand":
                if len(parts) < 2:
                    raise ValueError(f"{path}:{lineno}: PlayCommand requires a command")
                play_command = " ".join(parts[1:]).strip()
                if not play_command:
                    raise ValueError(f"{path}:{lineno}: PlayCommand requires a command")
            elif directive == "AddVoice":
                if len(parts) != 4 or not all(parts[1:]):
                    raise ValueError(f"{path}:{lineno}: AddVoice expects language, type, and name")
                language, voice_type, name = parts[1], parts[2], parts[3]
                voices.append(VoiceEntry(language, voice_type, name))
            elif directive == "DefaultVoice":
                if len(parts) != 2 or not parts[1]:
                    raise ValueError(f"{path}:{lineno}: DefaultVoice expects one name")
                default_voice = parts[1]
            else:
                raise ValueError(f"{path}:{lineno}: unknown directive {directive!r}")

        if play_command is None:
            raise ValueError(f"{path}: missing PlayCommand")
        if not voices:
            raise ValueError(f"{path}: missing AddVoice entries")
        if default_voice is None:
            raise ValueError(f"{path}: missing DefaultVoice")
        if default_voice not in {voice.name for voice in voices}:
            raise ValueError(f"{path}: DefaultVoice {default_voice!r} is not an AddVoice")
        return cls(
            play_command=play_command,
            voices=tuple(voices),
            default_voice=default_voice,
            debug=debug,
        )


def strip_speak_wrapper(text: str) -> str:
    """Remove Speech Dispatcher's outer SSML wrapper without touching user tags."""
    stripped = text.strip()
    match = _SPEAK_WRAPPER_RE.fullmatch(stripped)
    if match is not None:
        return match.group(1)
    return text


def strip_resume_markers(text: str) -> str:
    """Undo the `` speak ... speak `` markers Speech Dispatcher adds when replaying resume."""
    match = _RESUME_MARKERS_RE.fullmatch(text.strip())
    if match is not None:
        return match.group(1).strip()
    return text


def _validate_number(key: str, raw: str) -> None:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Setting {key} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Setting {key} must be finite, got {raw!r}")


class SpeechModule:
    """Protocol loop and active utterance management for one module process."""

    def __init__(
        self,
        config: ModuleConfig,
        *,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
    ) -> None:
        self._config = config
        self._in = stdin if stdin is not None else sys.stdin.buffer
        self._out = stdout if stdout is not None else sys.stdout.buffer
        self._out_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._settings: dict[str, str] = {}
        self._generation = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._active_key: tuple[str, ...] | None = None
        self._paused = False
        self._paused_key: tuple[str, ...] | None = None

    # ------------------------------------------------------------------ protocol I/O

    def _write_line(self, line: str) -> None:
        data = f"{line}\n".encode()
        with self._out_lock:
            try:
                self._out.write(data)
                self._out.flush()
            except BrokenPipeError:
                pass

    def _read_line(self) -> str | None:
        raw = self._in.readline()
        if not raw:
            return None
        return raw.decode("utf-8").rstrip("\r\n")

    def _read_block(self) -> list[str] | None:
        lines: list[str] = []
        while True:
            line = self._read_line()
            if line is None:
                return None
            if line == ".":
                return lines
            lines.append(line)

    # ------------------------------------------------------------------ config/settings

    def _apply_settings(self, lines: list[str]) -> None:
        updates: dict[str, str] = {}
        for line in lines:
            if not line:
                continue
            key, separator, value = line.partition("=")
            if not separator or not key:
                raise ValueError(f"Malformed setting line: {line!r}")
            if key in _NUMERIC_SETTINGS:
                _validate_number(key, value)
            updates[key] = value
        with self._state_lock:
            self._settings.update(updates)

    def _resolve_voice(self, settings: dict[str, str]) -> str:
        synthesis_voice = settings.get("synthesis_voice", "").strip()
        if synthesis_voice:
            if synthesis_voice.upper() == "NULL":
                pass
            elif synthesis_voice.lower() == "none":
                return self._config.default_voice
            else:
                return synthesis_voice
        language = settings.get("language", "").strip().lower()
        voice_type = settings.get("voice", "").strip().lower()
        for entry in reversed(self._config.voices):
            if entry.language.lower() == language and entry.voice_type.lower() == voice_type:
                return entry.name
        return self._config.default_voice

    def _client_arguments(self, settings: dict[str, str]) -> list[str]:
        args = [
            sys.executable,
            str(CLIENT_PATH),
            "--stdin",
            "--voice",
            self._resolve_voice(settings),
            "--rate",
            settings.get("rate", "0"),
            "--volume",
            settings.get("volume", "100"),
            "--pitch",
            settings.get("pitch", "0"),
        ]
        language = settings.get("language", "").strip()
        if language:
            args.extend(["--language", language])
        return args

    def _pipeline_command(self, settings: dict[str, str]) -> str:
        client_command = " ".join(shlex.quote(arg) for arg in self._client_arguments(settings))
        return f"{client_command} | {self._config.play_command}"

    def _speech_key(self, text: str, settings: dict[str, str]) -> tuple[str, ...]:
        return (
            text.strip(),
            self._resolve_voice(settings),
            settings.get("rate", "0"),
            settings.get("volume", "100"),
            settings.get("pitch", "0"),
            settings.get("language", "").strip(),
        )

    # ------------------------------------------------------------------ process control

    @staticmethod
    def _signal_group(process: subprocess.Popen[bytes], sig: signal.Signals) -> None:
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _cancel_active_locked(self, sig: signal.Signals = signal.SIGKILL) -> int:
        self._generation += 1
        process = self._process
        self._process = None
        self._active_key = None
        self._paused = False
        self._paused_key = None
        if process is not None:
            self._signal_group(process, sig)
        return self._generation

    def _worker(
        self,
        generation: int,
        process: subprocess.Popen[bytes],
        text: str,
    ) -> None:
        assert process.stdin is not None
        try:
            try:
                process.stdin.write(text.encode("utf-8"))
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            process.wait()
        except Exception as exc:  # pragma: no cover - defensive process failure path
            print(f"sd_irodori: speech worker failed: {exc}", file=sys.stderr)
        finally:
            with self._state_lock:
                if self._generation == generation and self._process is process:
                    self._process = None
                    self._active_key = None
                    self._paused = False
                    self._paused_key = None
                    self._write_line("702 END")

    def _start_speech(self, text: str, settings: dict[str, str]) -> None:
        key = self._speech_key(text, settings)
        command = self._pipeline_command(settings)
        with self._state_lock:
            generation = self._cancel_active_locked()
        self._write_line("200 OK SPEAKING")
        try:
            process = subprocess.Popen(
                ["/bin/sh", "-c", command],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            print(f"sd_irodori: cannot start playback pipeline: {exc}", file=sys.stderr)
            self._write_line("701 BEGIN")
            self._write_line("702 END")
            return
        with self._state_lock:
            if self._generation != generation:
                self._signal_group(process, signal.SIGKILL)
                return
            self._process = process
            self._active_key = key
        self._write_line("701 BEGIN")
        thread = threading.Thread(
            target=self._worker,
            args=(generation, process, text),
            daemon=True,
        )
        thread.start()

    def _handle_speak(self, lines: list[str]) -> None:
        raw_text = "\n".join(lines)
        text = strip_resume_markers(strip_speak_wrapper(raw_text))
        with self._state_lock:
            settings = dict(self._settings)
            paused_match = (
                self._process is not None
                and self._paused
                and self._paused_key is not None
                and self._speech_key(text, settings) == self._paused_key
            )
            if paused_match:
                self._write_line("200 OK SPEAKING")
                assert self._process is not None
                self._paused = False
                self._paused_key = None
                self._signal_group(self._process, signal.SIGCONT)
                return
        self._start_speech(text, settings)

    def _handle_pause(self) -> None:
        with self._state_lock:
            process = self._process
            if process is not None and process.poll() is None:
                self._signal_group(process, signal.SIGSTOP)
                self._paused = True
                self._paused_key = self._active_key
            else:
                self._paused = False
                self._paused_key = None
        self._write_line("704 PAUSED")

    def _handle_resume_command(self) -> None:
        with self._state_lock:
            process = self._process
            if process is not None and self._paused:
                self._signal_group(process, signal.SIGCONT)
                self._paused = False
                self._paused_key = None
        self._write_line("705 RESUMED")

    def _handle_stop(self) -> None:
        with self._state_lock:
            self._cancel_active_locked()
        self._write_line("703 STOP")

    def _handle_quit(self) -> None:
        with self._state_lock:
            self._cancel_active_locked()

    # ------------------------------------------------------------------ main protocol loop

    def run(self) -> int:
        while True:
            line = self._read_line()
            if line is None:
                self._handle_quit()
                return 0
            command = line.strip()
            if not command:
                continue
            if command == "INIT":
                self._write_line("299 OK LOADED SUCCESSFULLY")
            elif command == "AUDIO":
                self._write_line("207 OK RECEIVING AUDIO SETTINGS")
                block = self._read_block()
                if block is None:
                    self._handle_quit()
                    return 0
                if any(item.strip() == "audio_output_method=server" for item in block):
                    # Rejecting server audio makes Speech Dispatcher delegate playback to
                    # this module instead of trying to open its own backend.
                    self._write_line("300 server audio is not supported")
                else:
                    self._write_line("203 OK AUDIO INITIALIZED")
            elif command == "LOGLEVEL":
                self._write_line("207 OK RECEIVING LOGLEVEL SETTINGS")
                if self._read_block() is None:
                    self._handle_quit()
                    return 0
                self._write_line("203 OK LOGLEVEL SET")
            elif command.startswith("LIST VOICES"):
                self._handle_list_voices(command)
            elif command.startswith("LIST"):
                self._write_line("200 OK VOICE LIST SENT")
            elif command == "SET":
                self._write_line("203 OK RECEIVING SETTINGS")
                block = self._read_block()
                if block is None:
                    self._handle_quit()
                    return 0
                try:
                    self._apply_settings(block)
                except ValueError as exc:
                    print(f"sd_irodori: {exc}", file=sys.stderr)
                    self._write_line(f"300 {exc}")
                    continue
                self._write_line("203 OK SETTINGS RECEIVED")
            elif command == "SPEAK":
                self._write_line("202 OK RECEIVING MESSAGE")
                block = self._read_block()
                if block is None:
                    self._handle_quit()
                    return 0
                self._handle_speak(block)
            elif command == "PAUSE":
                self._handle_pause()
            elif command == "RESUME":
                self._handle_resume_command()
            elif command == "STOP":
                self._handle_stop()
            elif command == "QUIT":
                self._handle_quit()
                self._write_line("210 OK QUIT")
                return 0
            else:
                self._write_line("300 ERR UNKNOWN COMMAND")

    def _handle_list_voices(self, command: str) -> None:
        parts = command.split()
        language = parts[2] if len(parts) >= 3 else None
        variant = parts[3] if len(parts) >= 4 else None
        if variant is not None and variant.lower() in {"", "null", "none"}:
            variant = None
        for entry in self._config.voices:
            if language is not None and entry.language.lower() != language.lower():
                continue
            if variant is not None and entry.voice_type.lower() != variant.lower():
                continue
            self._write_line(f"200-{entry.name}\t{entry.language}\t{entry.voice_type}")
        self._write_line("200 OK VOICE LIST SENT")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Usage: sd_irodori.py CONFIG", file=sys.stderr)
        return 2
    try:
        config = ModuleConfig.load(Path(args[0]))
    except ValueError as exc:
        print(f"sd_irodori: {exc}", file=sys.stderr)
        return 2
    return SpeechModule(config).run()


if __name__ == "__main__":
    raise SystemExit(main())
