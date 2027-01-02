#!/usr/bin/python3
"""GTK4 reader window for Speech Dispatcher.

The window is a full SSIP client: it picks the output module, language, voice and
delivery parameters, uses Speech Dispatcher's pause/resume/stop/cancel commands, and
shows the asynchronous message events reported by the server.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python3 speech_dispatcher/app.py` from any cwd.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speech_dispatcher.config import (  # noqa: E402
    DEFAULT_CODEC_REPO,
    DEFAULT_VOICE_NAME,
    ServerConfig,
    VoiceProfile,
    default_config_path,
)

try:
    import gi

    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gdk, Gio, GLib, Gtk, Pango
except Exception:  # Allow helper functions to be imported without PyGObject.
    Gdk = None
    Gio = None
    GLib = None
    Gtk = None
    Pango = None

try:
    import speechd
except Exception:  # The window reports the missing package instead of crashing on import.
    speechd = None

APP_ID = "org.example.SpeechDispatcherReader"
APP_TITLE = "Speech Dispatcher Reader"
DEFAULT_CLIENT_NAME = "gtk4-speech-reader"
DEFAULT_TEXT = "こんにちは。Speech Dispatcher 経由の読み上げテストです。"

MIN_SSIP_VALUE = -100
MAX_SSIP_VALUE = 100
DEFAULT_RATE = 0
DEFAULT_PITCH = 0
DEFAULT_VOLUME = 100
DEFAULT_LANGUAGES = ("ja", "en")
SPEECH_DISPATCHER_SERVICE_UNIT = "speech-dispatcher.service"
SPEECH_DISPATCHER_SOCKET_UNIT = "speech-dispatcher.socket"
IRODORI_SERVICE_UNIT = "irodori-tts-spd.service"
SERVICE_LOG_LINES = 200
READER_STATE_FILENAME = "reader-state.json"
EXAMPLE_TEXT_PLACEHOLDER = "例文を選択…"
READER_STATE_KEYS = frozenset(
    {
        "module",
        "language",
        "voice",
        "rate",
        "pitch",
        "volume",
        "punctuation",
        "spelling",
        "ssml",
    }
)

SERVER_CONFIG_CHECKPOINT_MODES: tuple[tuple[str, str], ...] = (
    ("hf", "Hugging Face"),
    ("local", "ローカルファイル"),
)
SERVER_CONFIG_T_SCHEDULE_MODES = ("nonuniform", "linear", "sway")
SERVER_CONFIG_GUIDANCE_MODES = ("independent", "alternating")

LANGUAGE_NAMES = {
    "ja": "日本語",
    "en": "English",
    "en-US": "English (US)",
    "en-GB": "English (UK)",
    "de": "Deutsch",
    "fr": "Français",
    "es": "Español",
    "it": "Italiano",
    "pt": "Português",
    "ru": "Русский",
    "zh": "中文",
    "ko": "한국어",
}

PUNCTUATION_CHOICES: tuple[tuple[str, str | None], ...] = (
    ("既定 (変更しない)", None),
    ("すべての句読点を読む", "all"),
    ("大半の句読点を読む", "most"),
    ("一部の句読点を読む", "some"),
    ("句読点を読まない", "none"),
)

SPEECH_EVENT_STATUS = {
    "begin": "読み上げ中…",
    "end": "読み上げが完了しました。",
    "cancel": "読み上げはキャンセルされました。",
    "pause": "一時停止中です。",
    "resume": "読み上げを再開しました。",
    "index_marks": "インデックスマークに到達しました。",
}

if Gtk is not None:
    _WindowBase = Gtk.ApplicationWindow
    _ApplicationBase = Gtk.Application
else:

    class _WindowBase:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    class _ApplicationBase:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass


def normalize_voice(voice: Any) -> tuple[str, str | None, str | None]:
    """Normalize one voice item returned by ``list_synthesis_voices``.

    python3-speechd returns ``(name, language, variant)`` triples, but older
    versions and test doubles may return a plain tab-separated string.
    """
    if isinstance(voice, str):
        parts = voice.split("\t")
    else:
        try:
            parts = list(voice)
        except TypeError:
            parts = [voice]
    name = str(parts[0]) if parts else ""
    language = str(parts[1]) if len(parts) > 1 and parts[1] else None
    variant = str(parts[2]) if len(parts) > 2 and parts[2] else None
    return name, language, variant


def format_voice_label(voice: Any) -> str:
    """Build the human-readable label shown in the voice dropdown."""
    name, language, variant = normalize_voice(voice)
    detail = " / ".join(part for part in (language, variant) if part)
    return f"{name} ({detail})" if detail else name


def dedupe_voices(voices: Iterable[Any]) -> list[tuple[str, str | None, str | None]]:
    """Return unique voices in discovery order, dropping empty names."""
    unique: list[tuple[str, str | None, str | None]] = []
    seen: set[tuple[str, str | None, str | None]] = set()
    for raw in voices:
        voice = normalize_voice(raw)
        if not voice[0] or voice in seen:
            continue
        seen.add(voice)
        unique.append(voice)
    return unique


def language_label(code: str) -> str:
    """Map a Speech Dispatcher language code to a dropdown label."""
    name = LANGUAGE_NAMES.get(code)
    return f"{name} ({code})" if name else code


def clamp_ssip_value(value: int) -> int:
    """Clamp an SSIP parameter to the documented -100..+100 range."""
    return max(MIN_SSIP_VALUE, min(MAX_SSIP_VALUE, int(value)))


def parse_ssip_int(value: Any, default: int) -> int:
    """Parse a value from a Speech Dispatcher GET command and clamp its range."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return clamp_ssip_value(parsed)


def punctuation_index(value: Any) -> int:
    """Map an SSIP punctuation mode to its index in ``PUNCTUATION_CHOICES``."""
    if value is None:
        return 0
    normalized = str(value).strip().lower()
    for index, (_label, code) in enumerate(PUNCTUATION_CHOICES):
        if code is not None and code == normalized:
            return index
    return 0


def default_examples_dir() -> Path:
    """Return the example transcript directory shipped next to this application."""
    return Path(__file__).resolve().parent / "examples"


def list_example_texts(directory: Path | str | None = None) -> list[Path]:
    """Return the example ``*.txt`` transcripts sorted by file name."""
    base = Path(directory) if directory is not None else default_examples_dir()
    if not base.is_dir():
        raise FileNotFoundError(f"Examples directory not found: {base}")
    paths = sorted(
        (path for path in base.iterdir() if path.is_file() and path.suffix == ".txt"),
        key=lambda path: path.name,
    )
    if not paths:
        raise FileNotFoundError(f"No .txt example files found in {base}")
    return paths


def default_reader_state_path() -> Path:
    """Return the default JSON file used to remember reader settings."""
    override = os.environ.get("IRODORI_SPD_READER_STATE")
    if override:
        return Path(override).expanduser()
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config) if xdg_config else Path.home() / ".config"
    return base / "irodori-tts-spd" / READER_STATE_FILENAME


def validate_reader_state(data: Any, *, source: str = "reader state") -> dict[str, Any]:
    """Validate reader settings loaded from JSON, rejecting unknown or mistyped keys."""
    if not isinstance(data, dict):
        raise ValueError(f"{source} must be a JSON object, got {type(data).__name__}")
    unknown = sorted(set(data) - READER_STATE_KEYS)
    if unknown:
        raise ValueError(f"Unknown key(s) in {source}: {', '.join(unknown)}")

    result: dict[str, Any] = {}
    for key in ("module", "language", "voice"):
        value = data.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{source}.{key} must be a non-empty string or null")
        result[key] = value
    for key in ("rate", "pitch", "volume"):
        if key not in data:
            continue
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{source}.{key} must be an integer, got {type(value).__name__}")
        if not MIN_SSIP_VALUE <= value <= MAX_SSIP_VALUE:
            raise ValueError(
                f"{source}.{key} must be between {MIN_SSIP_VALUE} and {MAX_SSIP_VALUE}, got {value}"
            )
        result[key] = value
    if data.get("punctuation") is not None:
        punctuation = data["punctuation"]
        valid_modes = {code for _label, code in PUNCTUATION_CHOICES if code is not None}
        if not isinstance(punctuation, str) or punctuation not in valid_modes:
            raise ValueError(
                f"{source}.punctuation must be one of {sorted(valid_modes)} or null, "
                f"got {punctuation!r}"
            )
        result["punctuation"] = punctuation
    for key in ("spelling", "ssml"):
        if key not in data:
            continue
        value = data[key]
        if not isinstance(value, bool):
            raise ValueError(f"{source}.{key} must be a boolean, got {type(value).__name__}")
        result[key] = value
    return result


def load_reader_state(path: Path | str) -> dict[str, Any]:
    """Load and validate saved reader settings; a missing file means no saved settings."""
    state_path = Path(path).expanduser()
    if not state_path.exists():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid reader state file {state_path}: {exc}") from exc
    return validate_reader_state(raw, source=str(state_path))


def save_reader_state(path: Path | str, state: dict[str, Any]) -> None:
    """Validate and atomically write reader settings as UTF-8 JSON."""
    state_path = Path(path).expanduser()
    validated = validate_reader_state(state, source="reader state")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
    payload = json.dumps(validated, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(state_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def validate_server_config_data(data: Any, path: Path | str) -> ServerConfig:
    """Validate an Irodori-TTS server config document against the strict config schema."""
    cfg_path = Path(path).expanduser()
    if not isinstance(data, dict):
        raise ValueError(
            f"サーバー設定 {cfg_path} は JSON オブジェクトである必要があります"
            f"（{type(data).__name__} が指定されています）。"
        )
    return ServerConfig.from_dict(data, base_dir=cfg_path.resolve().parent)


def load_server_config_data(path: Path | str) -> dict[str, Any]:
    """Load and validate one Irodori-TTS server config document without resolving its paths."""
    cfg_path = Path(path).expanduser()
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"サーバー設定ファイルが見つかりません: {cfg_path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"サーバー設定ファイルを読み込めません ({cfg_path}): {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"サーバー設定ファイルが JSON として不正です ({cfg_path}): {exc}") from exc
    validate_server_config_data(data, cfg_path)
    return data


def save_server_config_data(path: Path | str, data: dict[str, Any]) -> None:
    """Validate and atomically write one Irodori-TTS server config document."""
    cfg_path = Path(path).expanduser()
    validate_server_config_data(data, cfg_path)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_name(f".{cfg_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(cfg_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def server_config_form_values(data: dict[str, Any], path: Path | str) -> dict[str, Any]:
    """Return form defaults for the global server settings in a validated config document."""
    cfg = validate_server_config_data(data, path)
    checkpoint = cfg.checkpoint if cfg.checkpoint is not None else cfg.hf_checkpoint
    return {
        "checkpoint_mode": "local" if cfg.checkpoint is not None else "hf",
        "checkpoint": "" if checkpoint is None else str(checkpoint),
        "codec_repo": cfg.codec_repo,
        "model_device": cfg.model_device or "",
        "codec_device": cfg.codec_device or "",
        "model_precision": cfg.model_precision or "",
        "codec_precision": cfg.codec_precision or "",
        "low_vram": cfg.low_vram,
        "pin_memory": cfg.pin_memory,
        "t_schedule_mode": cfg.t_schedule_mode,
        "num_steps": "" if cfg.num_steps is None else str(cfg.num_steps),
        "cfg_guidance_mode": cfg.cfg_guidance_mode,
        "cfg_scale_text": str(cfg.cfg_scale_text),
        "cfg_scale_speaker": str(cfg.cfg_scale_speaker),
        "cfg_scale_voice": str(cfg.cfg_scale_voice),
        "cfg_scale_style": str(cfg.cfg_scale_style),
        "rf_cuda_graph": cfg.rf_cuda_graph,
        "mf_cuda_graph": cfg.mf_cuda_graph,
        "trim_tail": cfg.trim_tail,
        "warmup": cfg.warmup,
        "warmup_text": cfg.warmup_text,
    }


def voice_profile_to_data(profile: VoiceProfile) -> dict[str, Any]:
    """Serialize one voice profile, omitting fields that equal their defaults."""
    data: dict[str, Any] = {}
    if profile.voice_caption is not None:
        data["voice_caption"] = profile.voice_caption
    if profile.ref_wav is not None:
        data["ref_wav"] = profile.ref_wav
    if profile.style_caption is not None:
        data["style_caption"] = profile.style_caption
    if profile.text_prefix:
        data["text_prefix"] = profile.text_prefix
    if profile.text_suffix:
        data["text_suffix"] = profile.text_suffix
    if profile.duration_scale != 1.0:
        data["duration_scale"] = profile.duration_scale
    if profile.seed is not None:
        data["seed"] = profile.seed
    return data


def server_config_voice_data(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return editable raw voice profiles from a validated config document."""
    raw_voices = data.get("voices")
    if raw_voices is None:
        default_cfg = ServerConfig.from_dict({})
        return {DEFAULT_VOICE_NAME: voice_profile_to_data(default_cfg.voices[DEFAULT_VOICE_NAME])}
    return {str(name): dict(profile) for name, profile in raw_voices.items()}


def parse_optional_int_text(value: str, label: str) -> int | None:
    """Parse an optional integer text field, returning None for an empty field."""
    text = value.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{label} は整数で入力してください: {value!r}") from exc


def parse_float_text(value: str, label: str) -> float:
    """Parse a required floating point text field with a field-specific error."""
    text = value.strip()
    if not text:
        raise ValueError(f"{label} を入力してください。")
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"{label} は数値で入力してください: {value!r}") from exc


def build_voice_profile_data(
    name: str,
    *,
    ref_wav: str,
    voice_caption: str,
    style_caption: str,
    text_prefix: str,
    text_suffix: str,
    duration_scale: str,
    seed: str,
) -> dict[str, Any]:
    """Build and validate one voice profile dictionary from text form fields."""
    voice_name = name.strip()
    if not voice_name:
        raise ValueError("音源名を入力してください。")
    ref_wav_text = ref_wav.strip() or None
    voice_caption_text = voice_caption.strip() or None
    style_caption_text = style_caption.strip() or None
    seed_value = parse_optional_int_text(seed, "seed")
    duration_value = parse_float_text(duration_scale, "duration_scale")
    data: dict[str, Any] = {}
    if ref_wav_text is not None:
        data["ref_wav"] = ref_wav_text
    if voice_caption_text is not None:
        data["voice_caption"] = voice_caption_text
    if style_caption_text is not None:
        data["style_caption"] = style_caption_text
    if text_prefix:
        data["text_prefix"] = text_prefix
    if text_suffix:
        data["text_suffix"] = text_suffix
    if duration_value != 1.0:
        data["duration_scale"] = duration_value
    if seed_value is not None:
        data["seed"] = seed_value
    profile = VoiceProfile.from_dict(data, voice_name)
    return voice_profile_to_data(profile)


def build_server_config_data(
    original: dict[str, Any],
    form_values: dict[str, Any],
    voices: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Merge global and voice form values into a server config document for saving."""
    if not isinstance(original, dict):
        raise ValueError("元のサーバー設定が JSON オブジェクトではありません。")
    data = copy.deepcopy(original)

    mode = form_values["checkpoint_mode"]
    if mode not in {"hf", "local"}:
        raise ValueError(f"チェックポイント種別が不正です: {mode!r}")
    checkpoint = str(form_values["checkpoint"]).strip()
    if not checkpoint:
        raise ValueError("チェックポイントを入力してください。")
    if mode == "local":
        data["checkpoint"] = checkpoint
        data["hf_checkpoint"] = None
    else:
        data["checkpoint"] = None
        data["hf_checkpoint"] = checkpoint

    data["codec_repo"] = str(form_values["codec_repo"]).strip() or DEFAULT_CODEC_REPO
    for key in ("model_device", "codec_device", "model_precision", "codec_precision"):
        value = str(form_values[key]).strip()
        data[key] = value or None
    for key in ("low_vram", "pin_memory", "rf_cuda_graph", "mf_cuda_graph", "trim_tail", "warmup"):
        data[key] = bool(form_values[key])
    data["t_schedule_mode"] = str(form_values["t_schedule_mode"])
    data["num_steps"] = parse_optional_int_text(str(form_values["num_steps"]), "num_steps")
    data["cfg_guidance_mode"] = str(form_values["cfg_guidance_mode"])
    for key in ("cfg_scale_text", "cfg_scale_speaker", "cfg_scale_voice", "cfg_scale_style"):
        data[key] = parse_float_text(str(form_values[key]), key)
    data["warmup_text"] = str(form_values["warmup_text"])
    data["voices"] = copy.deepcopy(voices)
    return data


def default_voice_evaluation_output_path(voice_name: str, mode: str) -> Path:
    """Return the predictable WAV path used to audition a voice evaluation result."""
    if mode not in {"reference", "styled"}:
        raise ValueError(f"Unknown evaluation mode: {mode!r}")
    safe_name = "".join(
        char if char.isalnum() or char in "-_." else "_" for char in voice_name.strip()
    )
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError(f"Invalid voice name for an output file: {voice_name!r}")
    cache_root = os.environ.get("XDG_CACHE_HOME")
    base = Path(cache_root).expanduser() if cache_root else Path.home() / ".cache"
    return base / "irodori-tts-spd" / "voice-evaluations" / f"{safe_name}-{mode}.wav"


def format_voice_evaluation_result(result: Any) -> str:
    """Render an evaluation result with explicit Japanese labels, units, and meanings."""
    labels = {
        "reference": "参照音源（ref_wav をそのまま評価）",
        "styled": "style captionなど適用後（現在の設定で合成した音声を評価）",
    }
    label = labels.get(result.mode, str(result.mode))
    metrics = result.metrics

    def metric(key: str, template: str) -> str:
        if key not in metrics:
            return "計測不能"
        try:
            return template.format(metrics[key])
        except (KeyError, TypeError, ValueError):
            return "計測不能"

    lines = [
        f"音源評価結果: {label}",
        "評価方法: 音声を48 kHzへ変換し、AudioSRで高域を復元した後に下記を計測しました。"
        "AADDによる音声劣化検出はAudioSR適用の前後で実施しています。",
        "",
        "■ 音響指標（数値と単位、括弧内は内部キー名）",
        f"- 音声の長さ（dur）: {metric('dur', '{:.2f}')} 秒",
        f"- 声の高さ・YIN法の中央値（yin_f0）: {metric('yin_f0', '{:.1f}')} Hz"
        "（1秒あたりの声帯振動回数。低いほど低い声）",
        f"- 声の高さ・ケプストラム法の中央値（cep_f0）: {metric('cep_f0', '{:.1f}')} Hz"
        "（別方式による声の高さの推定値）",
        f"- 声の抑揚の幅（iqr_st）: {metric('iqr_st', '{:.2f}')} 半音"
        "（声の高さの変動幅の中央50%。12半音=1オクターブ、大きいほど抑揚が豊か）",
        f"- 有声率（periodic）: {metric('periodic', '{:.1f}')} %"
        "（声帯が規則的に振動して声らしく聞こえる時間の割合）",
        f"- 声の明るさ・スペクトル重心の中央値（cent）: {metric('cent', '{:.0f}')} Hz"
        "（高いほど明るい声）",
        f"- 高域の広がり・85%スペクトルロールオフの中央値（roll）: "
        f"{metric('roll', '{:.0f}')} Hz（高いほど高域成分が多い）",
        f"- 低音域（500 Hz未満）のエネルギー比率（e_low）: {metric('e_low', '{:.1f}')} %",
        f"- 中音域（500〜1500 Hz）のエネルギー比率（e_mid）: {metric('e_mid', '{:.1f}')} %",
        f"- 存在感のある帯域（1500〜3500 Hz）のエネルギー比率（e_pres）: "
        f"{metric('e_pres', '{:.1f}')} %",
        f"- 高音域（3500〜8000 Hz）のエネルギー比率（e_hf）: {metric('e_hf', '{:.1f}')} %",
        f"- 空気感の帯域（8000 Hz以上）のエネルギー比率（e_air）: {metric('e_air', '{:.2f}')} %",
        f"- 音量・有声区間のRMS中央値（rms_db）: {metric('rms_db', '{:.1f}')} dBFS"
        "（0 dBFSが最大音量）",
        f"- クリック・ポップ音の発生率（click_rate）: {metric('click_rate', '{:.2f}')} 回/秒"
        "（0が最良。0より大きいとアーティファクト減点）",
        f"- スペクトル平坦度（spectral_flatness）: {metric('spectral_flatness', '{:.4f}')}"
        "（0に近いほど調和的な声、1に近いほどノイズ的。0.04超で減点）",
        f"- 高域の集中度（hf_concentration）: {metric('hf_concentration', '{:.3f}')}"
        "（2〜8 kHzのエネルギーが一部の周波数に集中している度合い。金属音の目安。0.88超で減点）",
        f"- 高域の時間安定度（hf_stability）: {metric('hf_stability', '{:.3f}')}"
        "（同じ高域成分がフレーム間で持続する度合い。金属音の目安。0.88超で減点）",
        f"- 明瞭度（presence_db）: {metric('presence_db', '{:.1f}')} dB"
        "（2.5〜8 kHzの明るい帯域と100〜600 Hzのこもった帯域のエネルギー比。"
        "低いほどこもって聞こえる。-20 dB未満でこもり減点）",
        f"- 高域の明瞭度（hf_presence_db）: {metric('hf_presence_db', '{:.1f}')} dB"
        "（3.5〜8 kHzの細かい高域と1.5〜3.5 kHzの鼻音域のエネルギー比。"
        "低いほど箱鳴り・鼻声っぽい。-16 dB未満でこもり減点）",
        "",
        "■ 判定",
    ]
    if result.score is None:
        lines.append(
            "- 総合スコア: 算出なし（この音源名に対応するプリセットが定義されていないため）"
        )
    else:
        lines.append(
            f"- 総合スコア: {result.score:+.2f}"
            "（高いほど良い。プリセットの音色・声の高さ・抑揚などの目標値との一致度から算出）"
        )
    lines.extend(
        [
            f"- アーティファクト減点: {result.artifact:.1f}"
            "（0が最良。クリック音・ノイズ的なバズ・金属音への減点）",
            f"- こもり減点: {result.muffle:.1f}"
            "（0が最良。こもった・箱鳴り・鼻声っぽい音への減点。0を超えるとこもり判定）",
        ]
    )

    issues: list[str] = []
    if result.artifact > 0.0:
        issues.append("アーティファクト減点あり")
    if result.muffle > 0.0:
        issues.append("こもり判定（こもり減点が0超）")
    for stage, report in (
        ("AudioSR適用前", result.aadd_before),
        ("AudioSR適用後", result.aadd_after),
    ):
        if not report.get("available"):
            issues.append(f"AADD（{stage}）が利用不可で劣化検出は未実施")
        elif report.get("detected"):
            issues.append(f"AADD（{stage}）が劣化を検出")
    if issues:
        lines.append(f"- 総合判定: 注意（{' / '.join(issues)}）")
    else:
        lines.append(
            "- 総合判定: 明示的な劣化は検出されませんでした"
            "（自動判定のため、最終的な聞こえ方は保存された復元音声の試聴で確認してください）"
        )

    lines.extend(
        [
            "",
            "■ AADD（音声の劣化を検出するAIモデル）による劣化検出",
        ]
    )
    for stage, report in (
        ("AudioSR適用前", result.aadd_before),
        ("AudioSR適用後", result.aadd_after),
    ):
        if not report.get("available"):
            detail = report.get("error", "不明なエラー")
            lines.append(
                f"- {stage}: 判定不能（AADDを利用できません: {detail}。この段階の劣化検出は未実施）"
            )
        elif report.get("detected"):
            names = ", ".join(str(name) for name in report["detected"])
            lines.append(f"- {stage}: 劣化を検出（AADDの劣化クラス: {names}）")
        else:
            lines.append(f"- {stage}: 劣化なし（検出されたAADDの劣化クラス: なし）")

    lines.append("")
    lines.append("■ 保存した復元音声")
    if result.output_wav is not None:
        lines.append(f"- 試聴用WAV（AudioSR復元後）: {result.output_wav}")
    else:
        lines.append("- 試聴用WAV: 保存なし")

    lines.append("")
    lines.append("■ 警告")
    if result.warnings:
        for warning in result.warnings:
            lines.append(f"- {warning}")
    else:
        lines.append("- なし")
    return "\n".join(lines)


TAG_CATALOG_PATH = Path(__file__).resolve().parent / "tags.csv"
SCOPED_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")
SCOPED_TAG_JAPANESE = {
    "whisper": "ささやき声",
    "emphasis": "強調",
    "soft": "柔らかな声",
    "fast": "速い話速",
    "slow": "遅い話速",
    "stress": "強勢",
    "forceful": "力強い声",
}
TAG_CATALOG_COLUMNS = ("tag", "tier", "ja")


@dataclass(frozen=True)
class TagEntry:
    """One row of the bundled Japanese tag catalog."""

    tag: str
    tier: int
    japanese: str


@dataclass(frozen=True)
class ScopedTagSuggestion:
    """One scoped tag candidate for completion."""

    name: str
    japanese: str


@dataclass(frozen=True)
class TagCompletionContext:
    """Describe the tag fragment being edited at the cursor."""

    kind: str  # "bracket", "scoped_open" or "scoped_close"
    query: str
    replace_start: int
    replace_end: int
    has_closing: bool = False


@dataclass(frozen=True)
class TagCompletionResult:
    """Text and cursor position after accepting one completion."""

    text: str
    cursor: int


def load_tag_catalog(path: Path | str | None = None) -> tuple[TagEntry, ...]:
    """Load and strictly validate the bundled tag CSV.

    A malformed catalog must stop startup instead of silently offering incomplete or
    mistranslated suggestions.
    """
    catalog_path = Path(path) if path is not None else TAG_CATALOG_PATH
    try:
        with catalog_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"タグ一覧ファイルが見つかりません: {catalog_path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"タグ一覧ファイルを読み込めません ({catalog_path}): {exc}") from exc
    if not rows:
        raise ValueError(f"タグ一覧ファイルが空です: {catalog_path}")
    header = tuple(rows[0])
    if header != TAG_CATALOG_COLUMNS:
        raise ValueError(
            f"タグ一覧のヘッダーが不正です ({catalog_path}): {header!r} "
            f"（期待値: {TAG_CATALOG_COLUMNS!r}）"
        )
    entries: list[TagEntry] = []
    seen: set[str] = set()
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(TAG_CATALOG_COLUMNS):
            raise ValueError(f"タグ一覧 {catalog_path}:{line_number} の列数が不正です: {len(row)}")
        tag = row[0].strip()
        tier_text = row[1].strip()
        japanese = row[2].strip()
        if not tag:
            raise ValueError(f"タグ一覧 {catalog_path}:{line_number} のタグが空です")
        if not japanese:
            raise ValueError(f"タグ一覧 {catalog_path}:{line_number} の日本語訳が空です: {tag!r}")
        if tier_text not in {"1", "2", "3"}:
            raise ValueError(
                f"タグ一覧 {catalog_path}:{line_number} の tier が不正です: {tier_text!r}"
            )
        key = tag.casefold()
        if key in seen:
            raise ValueError(
                f"タグ一覧 {catalog_path}:{line_number} に重複したタグがあります: {tag!r}"
            )
        seen.add(key)
        entries.append(TagEntry(tag=tag, tier=int(tier_text), japanese=japanese))
    return tuple(entries)


def _tag_entry_rank(entry: TagEntry, query: str) -> int | None:
    if not query:
        return 0
    en = entry.tag.casefold()
    ja = entry.japanese.casefold()
    tokens = query.split()
    if not all(token in en or token in ja for token in tokens):
        return None
    if en == query:
        return 0
    if ja == query:
        return 1
    if en.startswith(query):
        return 2
    if ja.startswith(query):
        return 3
    words = re.findall(r"[a-z0-9]+", en)
    if any(word.startswith(query) for word in words):
        return 4
    if query in en:
        return 5
    return 6


def search_tag_catalog(
    catalog: Sequence[TagEntry], query: str, *, limit: int = 50
) -> list[TagEntry]:
    """Return matching tags, most frequent tier first, then best match within the tier."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    normalized = query.strip().casefold()
    ranked: list[tuple[tuple[int, int, int, str], TagEntry]] = []
    for entry in catalog:
        rank = _tag_entry_rank(entry, normalized)
        if rank is None:
            continue
        sort_key = (entry.tier, rank, len(entry.tag), entry.tag.casefold())
        ranked.append((sort_key, entry))
    ranked.sort(key=lambda item: item[0])
    return [entry for _key, entry in ranked[:limit]]


def tag_tier_font_style(tier: int | None) -> tuple[bool, bool]:
    """Return (bold, italic) so each catalog tier has a distinct font style."""
    if tier == 1:
        return (True, False)
    if tier == 3:
        return (False, True)
    return (False, False)


def search_scoped_tags(query: str, *, limit: int = 20) -> list[ScopedTagSuggestion]:
    """Return scoped tags matching the typed tag name."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    normalized = query.strip().casefold()
    matches: list[tuple[int, int, str]] = []
    for index, name in enumerate(SCOPED_TAGS):
        if not normalized or name == normalized:
            rank = 0 if normalized else 1
        elif name.startswith(normalized):
            rank = 2
        elif normalized in name:
            rank = 3
        else:
            continue
        matches.append((rank, index, name))
    matches.sort()
    return [
        ScopedTagSuggestion(name=name, japanese=SCOPED_TAG_JAPANESE[name])
        for _rank, _index, name in matches[:limit]
    ]


def extract_tag_completion_context(text: str, cursor: int) -> TagCompletionContext | None:
    """Find an active bracketed or scoped tag fragment at ``cursor``."""
    if not isinstance(cursor, int) or isinstance(cursor, bool) or not 0 <= cursor <= len(text):
        raise ValueError(f"cursor must be within 0..{len(text)}, got {cursor!r}")
    open_bracket = text.rfind("[", 0, cursor)
    close_before = text.rfind("]", 0, cursor)
    if open_bracket > close_before:
        segment_start = max(text.rfind(",", open_bracket + 1, cursor), open_bracket) + 1
        query_start = segment_start
        while query_start < cursor and text[query_start].isspace():
            query_start += 1
        close_after = text.find("]", cursor)
        next_open = text.find("[", cursor)
        has_closing = close_after != -1 and (next_open == -1 or close_after < next_open)
        return TagCompletionContext(
            kind="bracket",
            query=text[query_start:cursor],
            replace_start=query_start,
            replace_end=cursor,
            has_closing=has_closing,
        )
    open_angle = text.rfind("<", 0, cursor)
    close_before_angle = text.rfind(">", 0, cursor)
    if open_angle > close_before_angle:
        fragment = text[open_angle + 1 : cursor]
        kind = "scoped_open"
        if fragment.startswith("/"):
            kind = "scoped_close"
            fragment = fragment[1:]
        if not re.fullmatch(r"[A-Za-z-]*", fragment):
            return None
        return TagCompletionContext(
            kind=kind,
            query=fragment.casefold(),
            replace_start=open_angle,
            replace_end=cursor,
        )
    return None


def apply_tag_completion(
    text: str, cursor: int, replacement: str, context: TagCompletionContext
) -> TagCompletionResult:
    """Replace the active tag fragment and add a missing closing delimiter/tag."""
    if context.kind == "bracket":
        tag = replacement.strip()
        if not tag:
            raise ValueError("replacement tag must not be empty")
        before = text[: context.replace_start]
        after = text[context.replace_end :]
        if context.has_closing:
            new_text = before + tag + after
        else:
            new_text = before + tag + "]" + after
        return TagCompletionResult(text=new_text, cursor=context.replace_start + len(tag))
    name = replacement.strip()
    if name not in SCOPED_TAGS:
        raise ValueError(f"unknown scoped tag: {replacement!r}")
    before = text[: context.replace_start]
    after = text[context.replace_end :]
    if context.kind == "scoped_close":
        inserted = f"</{name}>"
        return TagCompletionResult(
            text=before + inserted + after,
            cursor=context.replace_start + len(inserted),
        )
    if context.kind != "scoped_open":
        raise ValueError(f"unknown completion context kind: {context.kind!r}")
    opening = f"<{name}>"
    new_text = before + opening + after
    if f"</{name}>" not in new_text.casefold():
        new_text += f"</{name}>"
    return TagCompletionResult(text=new_text, cursor=context.replace_start + len(opening))


class TagAutocomplete:
    """Attach a keyboard-driven inline suggestion list to one GTK entry."""

    def __init__(self, entry: Any, catalog: Sequence[TagEntry]) -> None:
        self.entry = entry
        self.catalog = catalog
        self._applying = False
        self._focused = False
        self._context: TagCompletionContext | None = None
        self._suggestions: list[tuple[str, str, str, int | None]] = []
        self.listbox = Gtk.ListBox()
        self.listbox.set_activate_on_single_click(True)
        self.listbox.set_focusable(False)
        self.listbox.connect("row-activated", self._on_row_activated)
        self._scroll = Gtk.ScrolledWindow()
        self._scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._scroll.set_min_content_height(120)
        self._scroll.set_max_content_height(280)
        self._scroll.set_focusable(False)
        self._scroll.set_child(self.listbox)
        # An inline panel avoids native Wayland popup surfaces, which can be drawn
        # before the compositor configures them and emit GdkWaylandPopup warnings.
        self.panel = Gtk.Frame()
        self.panel.set_child(self._scroll)
        self.panel.set_margin_top(2)
        self.panel.set_margin_bottom(2)
        self.panel.set_visible(False)
        parent = entry.get_parent()
        if parent is not None:
            if hasattr(parent, "insert_child_after"):
                parent.insert_child_after(self.panel, entry)
            else:
                parent.append(self.panel)
        key_controller = Gtk.EventControllerKey()
        key_controller.connect("key-pressed", self._on_key_pressed)
        entry.add_controller(key_controller)
        focus_controller = Gtk.EventControllerFocus()
        focus_controller.connect("enter", self._on_focus_enter)
        focus_controller.connect("leave", self._on_focus_leave)
        entry.add_controller(focus_controller)
        entry.connect("changed", self._on_entry_changed)
        entry.connect("notify::cursor-position", self._on_cursor_moved)

    def close(self) -> None:
        """Hide the inline list before its parent window is destroyed."""
        self._hide()

    def _on_focus_enter(self, _controller: Any) -> None:
        self._focused = True
        if not self._applying:
            self._update_suggestions()

    def _on_focus_leave(self, _controller: Any) -> None:
        self._focused = False
        self._hide()

    def _on_entry_changed(self, _entry: Any) -> None:
        if not self._applying:
            self._update_suggestions()

    def _on_cursor_moved(self, _entry: Any, _param: Any) -> None:
        if not self._applying:
            self._update_suggestions()

    def _update_suggestions(self) -> None:
        if not self._focused:
            self._hide()
            return
        text = self.entry.get_text()
        cursor = self.entry.get_position()
        context = extract_tag_completion_context(text, cursor)
        if context is None or cursor != context.replace_end:
            self._hide()
            return
        suggestions: list[tuple[str, str, str, int | None]] = []
        if context.kind == "bracket":
            for entry in search_tag_catalog(self.catalog, context.query):
                suggestions.append(("bracket", entry.tag, entry.japanese, entry.tier))
        else:
            for scoped in search_scoped_tags(context.query):
                suggestions.append((context.kind, scoped.name, scoped.japanese, None))
        if not suggestions:
            self._hide()
            return
        self._context = context
        self._suggestions = suggestions
        self._rebuild_rows()
        self.panel.set_visible(True)

    def _rebuild_rows(self) -> None:
        child = self.listbox.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self.listbox.remove(child)
            child = next_child
        for index, (kind, value, japanese, tier) in enumerate(self._suggestions):
            row = Gtk.ListBoxRow()
            row.set_focusable(False)
            box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            box.set_margin_top(4)
            box.set_margin_bottom(4)
            box.set_margin_start(8)
            box.set_margin_end(8)
            if kind == "bracket":
                primary = f"[{value}]"
            elif kind == "scoped_close":
                primary = f"</{value}>"
            else:
                primary = f"<{value}>"
            bold, italic = tag_tier_font_style(tier)
            label_en = Gtk.Label(label=primary, xalign=0)
            label_en.set_max_width_chars(22)
            label_en.set_ellipsize(Pango.EllipsizeMode.END)
            label_ja = Gtk.Label(label=japanese, xalign=0)
            label_ja.add_css_class("dim-label")
            label_ja.set_hexpand(True)
            label_ja.set_max_width_chars(22)
            label_ja.set_ellipsize(Pango.EllipsizeMode.END)
            if bold or italic:
                for label in (label_en, label_ja):
                    attrs = Pango.AttrList()
                    if bold:
                        attrs.insert(Pango.attr_weight_new(Pango.Weight.BOLD))
                    if italic:
                        attrs.insert(Pango.attr_style_new(Pango.Style.ITALIC))
                    label.set_attributes(attrs)
            box.append(label_en)
            box.append(label_ja)
            row.set_child(box)
            row.autocomplete_index = index  # type: ignore[attr-defined]
            self.listbox.append(row)
        first = self.listbox.get_row_at_index(0)
        if first is not None:
            self.listbox.select_row(first)

    def _move_selection(self, delta: int) -> None:
        count = len(self._suggestions)
        if count == 0:
            return
        row = self.listbox.get_selected_row()
        index = row.get_index() if row is not None else -1
        self.listbox.select_row(self.listbox.get_row_at_index((index + delta) % count))

    def _on_key_pressed(self, _controller: Any, keyval: int, _keycode: int, _state: Any) -> bool:
        if not self.panel.get_visible():
            return False
        if keyval == Gdk.KEY_Down:
            self._move_selection(1)
            return True
        if keyval == Gdk.KEY_Up:
            self._move_selection(-1)
            return True
        if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter, Gdk.KEY_Tab):
            self._accept_selected()
            return True
        if keyval == Gdk.KEY_Escape:
            self._hide()
            return True
        return False

    def _on_row_activated(self, _listbox: Any, row: Any) -> None:
        index = getattr(row, "autocomplete_index", row.get_index())
        self._accept(index)

    def _accept_selected(self) -> None:
        row = self.listbox.get_selected_row()
        if row is None:
            return
        self._accept(getattr(row, "autocomplete_index", row.get_index()))

    def _accept(self, index: int) -> None:
        if self._context is None or not 0 <= index < len(self._suggestions):
            return
        _kind, value, _japanese, _tier = self._suggestions[index]
        result = apply_tag_completion(
            self.entry.get_text(), self.entry.get_position(), value, self._context
        )
        self._applying = True
        try:
            self.entry.set_text(result.text)
            self.entry.set_position(result.cursor)
        finally:
            self._applying = False
        self._hide()

    def _hide(self) -> None:
        self._context = None
        self._suggestions = []
        self.panel.set_visible(False)


@dataclass(frozen=True)
class ManagedService:
    """A systemd --user service exposed in the reader window."""

    unit: str
    label: str
    stop_units: tuple[str, ...] = ()
    autostart_controls: bool = False

    def stop_targets(self) -> tuple[str, ...]:
        return self.stop_units or (self.unit,)


SPEECH_DISPATCHER_SERVICE = ManagedService(
    unit=SPEECH_DISPATCHER_SERVICE_UNIT,
    label="Speech Dispatcher",
    # The user socket can reactivate the daemon after a plain service stop; stop both
    # when the user explicitly asks for the daemon to stop.
    stop_units=(SPEECH_DISPATCHER_SERVICE_UNIT, SPEECH_DISPATCHER_SOCKET_UNIT),
)
IRODORI_SERVICE = ManagedService(
    unit=IRODORI_SERVICE_UNIT,
    label="Irodori-TTS デーモン",
    autostart_controls=True,
)
MANAGED_SERVICES = (SPEECH_DISPATCHER_SERVICE, IRODORI_SERVICE)
SERVICE_ACTIONS = frozenset({"start", "stop", "force_stop", "restart", "enable", "disable"})
AUTOSTART_ACTIONS = frozenset({"enable", "disable"})
SERVICE_ACTION_LABELS = {
    "start": "開始",
    "stop": "停止",
    "force_stop": "強制停止",
    "restart": "再起動",
    "enable": "自動起動の有効化",
    "disable": "自動起動の無効化",
}
SETUP_ACTIONS = frozenset({"install", "reset", "uninstall"})
SETUP_ACTION_LABELS = {
    "install": "インストール",
    "reset": "標準設定へ戻す",
    "uninstall": "アンインストール",
}
SETUP_ACTION_ARGS = {
    "install": ("--systemd",),
    "reset": ("--systemd", "--reset"),
    "uninstall": ("--uninstall",),
}
SETUP_INSTALL_STATE_CURRENT = "current"
SETUP_INSTALL_STATE_UPDATE = "update"
SETUP_INSTALL_STATE_NOT_INSTALLED = "not_installed"
SETUP_INSTALL_STATES = frozenset(
    {
        SETUP_INSTALL_STATE_CURRENT,
        SETUP_INSTALL_STATE_UPDATE,
        SETUP_INSTALL_STATE_NOT_INSTALLED,
    }
)


def setup_install_button_state(state: str) -> tuple[str, bool, bool]:
    """Return install label, install sensitivity, and uninstall sensitivity."""
    if state == SETUP_INSTALL_STATE_CURRENT:
        return "インストール済", False, True
    if state == SETUP_INSTALL_STATE_UPDATE:
        return "アップデート", True, True
    if state == SETUP_INSTALL_STATE_NOT_INSTALLED:
        return "インストール", True, False
    raise ValueError(f"Unknown setup install state: {state!r}")


def setup_action_label(action: str, install_state: str | None) -> str:
    """Return the status label for an action, using アップデート for install updates."""
    if action == "install" and install_state == SETUP_INSTALL_STATE_UPDATE:
        return "アップデート"
    return SETUP_ACTION_LABELS[action]


SCREEN_READER_SCHEMA = "org.gnome.desktop.a11y.applications"
SCREEN_READER_KEY = "screen-reader-enabled"
FIREFOX_TEST_PAGE_PATH = Path(__file__).resolve().parent / "firefox-tts-test.html"

ACTIVE_STATE_LABELS = {
    "active": "稼働中",
    "activating": "起動中",
    "deactivating": "停止中",
    "inactive": "停止",
    "failed": "失敗",
    "reloading": "再読み込み中",
}
UNIT_FILE_STATE_LABELS = {
    "enabled": "有効",
    "disabled": "無効",
    "static": "固定",
    "masked": "無効化",
    "indirect": "間接",
    "generated": "自動生成",
    "transient": "一時的",
}


@dataclass(frozen=True)
class ServiceStatus:
    """State reported by ``systemctl --user show`` for one unit."""

    unit: str
    load_state: str
    active_state: str
    sub_state: str
    unit_file_state: str


def describe_service_status(status: ServiceStatus) -> str:
    """Render a service state for the Japanese reader UI."""
    if status.load_state == "not-found":
        return "未インストール (ユニットが見つかりません)"
    if status.load_state == "error":
        return "ユニット読み込みエラー"
    if status.load_state == "masked":
        return "無効化されています (masked)"
    state = ACTIVE_STATE_LABELS.get(status.active_state, status.active_state or "不明")
    detail = status.active_state or "unknown"
    if status.sub_state and status.sub_state != status.active_state:
        detail = f"{detail}/{status.sub_state}"
    text = f"{state} ({detail})"
    file_state = UNIT_FILE_STATE_LABELS.get(status.unit_file_state)
    if file_state:
        text += f"・自動起動: {file_state}"
    return text


def _run_command(
    command: Sequence[str],
    *,
    runner: Callable[..., Any],
    timeout: float,
    env_updates: dict[str, str] | None = None,
) -> str:
    argv = list(command)
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    if env_updates:
        env.update(env_updates)
    try:
        proc = runner(
            argv,
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        hints = {
            "systemctl": "systemd が利用可能か確認してください。",
            "journalctl": "systemd の journal が利用可能か確認してください。",
            "bash": "bash が利用可能か確認してください。",
            "gsettings": "GNOME の設定 (gsettings) が利用可能か確認してください。",
        }
        hint = hints.get(argv[0], f"{argv[0]} が利用可能か確認してください。")
        raise RuntimeError(f"{argv[0]} が見つかりません。{hint}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{argv[0]} がタイムアウトしました: {' '.join(argv[1:])}") from exc
    except OSError as exc:
        raise RuntimeError(f"{argv[0]} を実行できません: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if not detail:
            detail = f"終了コード {proc.returncode}"
        raise RuntimeError(detail)
    return str(proc.stdout or "").rstrip("\n")


def _run_systemctl_user(
    args: Sequence[str],
    *,
    runner: Callable[..., Any],
    timeout: float,
) -> str:
    return _run_command(
        ["systemctl", "--user", *args],
        runner=runner,
        timeout=timeout,
    )


def query_service_status(
    unit: str,
    *,
    runner: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> ServiceStatus:
    """Read LoadState/ActiveState/SubState/UnitFileState for a user unit."""
    stdout = _run_systemctl_user(
        [
            "show",
            "--property=LoadState,ActiveState,SubState,UnitFileState",
            "--no-pager",
            "--",
            unit,
        ],
        runner=runner or subprocess.run,
        timeout=timeout,
    )
    values: dict[str, str] = {}
    for line in stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip()] = value.strip()
    if "LoadState" not in values:
        raise RuntimeError(f"systemctl show の出力を解析できません: {unit}")
    return ServiceStatus(
        unit=unit,
        load_state=values.get("LoadState", ""),
        active_state=values.get("ActiveState", ""),
        sub_state=values.get("SubState", ""),
        unit_file_state=values.get("UnitFileState", ""),
    )


def run_service_action(
    action: str,
    service: ManagedService,
    *,
    runner: Callable[..., Any] | None = None,
    timeout: float = 30.0,
) -> str:
    """Control a managed service or its autostart with ``systemctl --user``."""
    if action not in SERVICE_ACTIONS:
        raise ValueError(f"Unknown service action: {action!r}")
    run = runner or subprocess.run
    if action == "force_stop":
        outputs: list[str] = []
        extra_units = tuple(unit for unit in service.stop_targets() if unit != service.unit)
        if extra_units:
            # Stop companion sockets first so killing the service does not immediately respawn it.
            outputs.append(_run_systemctl_user(["stop", *extra_units], runner=run, timeout=timeout))
        outputs.append(
            _run_systemctl_user(
                ["kill", "--kill-who=all", "--signal=SIGKILL", service.unit],
                runner=run,
                timeout=timeout,
            )
        )
        return "\n".join(part for part in outputs if part)
    if action in AUTOSTART_ACTIONS:
        units: tuple[str, ...] = (service.unit,)
    else:
        units = service.stop_targets() if action == "stop" else (service.unit,)
    return _run_systemctl_user(
        [action, *units],
        runner=run,
        timeout=timeout,
    )


def query_screen_reader_enabled(
    *,
    runner: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> bool:
    """Read the GNOME Screen Reader toggle through gsettings."""
    output = _run_command(
        ["gsettings", "get", SCREEN_READER_SCHEMA, SCREEN_READER_KEY],
        runner=runner or subprocess.run,
        timeout=timeout,
    )
    value = output.strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise RuntimeError(f"gsettings の出力を解析できません: {output!r}")


def set_screen_reader_enabled(
    enabled: bool,
    *,
    runner: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> None:
    """Set the same GSettings key as GNOME Settings' Screen Reader switch."""
    if not isinstance(enabled, bool):
        raise ValueError(f"enabled must be a bool, got {type(enabled).__name__}")
    _run_command(
        [
            "gsettings",
            "set",
            SCREEN_READER_SCHEMA,
            SCREEN_READER_KEY,
            "true" if enabled else "false",
        ],
        runner=runner or subprocess.run,
        timeout=timeout,
    )


def open_screen_reader_settings(*, popen: Callable[..., Any] | None = None) -> None:
    """Open Orca's preferences, equivalent to GNOME Settings' Configure button."""
    launch = popen or subprocess.Popen
    try:
        launch(
            ["orca", "--setup"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "orca が見つかりません。GNOME のスクリーンリーダー (orca) をインストールしてください。"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"orca を起動できません: {exc}") from exc


def open_firefox_test_page(
    *,
    page_path: Path = FIREFOX_TEST_PAGE_PATH,
    popen: Callable[..., Any] | None = None,
) -> None:
    """Open the local speech synthesis test page in Firefox."""
    page = Path(page_path)
    if not page.is_file():
        raise FileNotFoundError(f"テストページが見つかりません: {page}")
    launch = popen or subprocess.Popen
    try:
        launch(
            ["firefox", page.resolve().as_uri()],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "firefox が見つかりません。Firefox をインストールしてください。"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Firefox を起動できません: {exc}") from exc


def query_service_logs(
    unit: str,
    *,
    lines: int = SERVICE_LOG_LINES,
    runner: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> str:
    """Read the most recent user-journal entries for one unit, newest first."""
    if isinstance(lines, bool) or not isinstance(lines, int) or lines <= 0:
        raise ValueError(f"lines must be a positive integer, got {lines!r}")
    return _run_command(
        [
            "journalctl",
            "--user",
            "--unit",
            unit,
            "--lines",
            str(lines),
            "--no-pager",
            "--output=short-iso",
            "--reverse",
        ],
        runner=runner or subprocess.run,
        timeout=timeout,
        env_updates={"SYSTEMD_COLORS": "0"},
    )


def install_script_path() -> Path:
    """Return the installer bundled next to the reader window."""
    return Path(__file__).resolve().parent / "install.sh"


def _xdg_config_home() -> Path:
    value = os.environ.get("XDG_CONFIG_HOME")
    return Path(value).expanduser() if value else Path.home() / ".config"


def _shell_single_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def _resolved_python_bin(python_bin: str | None = None) -> str:
    requested = python_bin or os.environ.get("PYTHON_BIN") or sys.executable
    resolved = shutil.which(requested)
    return resolved if resolved is not None else requested


def expected_setup_files(
    *,
    script_path: Path | None = None,
    python_bin: str | None = None,
) -> dict[Path, str]:
    """Return the files install.sh --systemd would write for the current checkout."""
    script = (Path(script_path) if script_path is not None else install_script_path()).resolve()
    source_dir = script.parent
    repo_root = source_dir.parent
    xdg = _xdg_config_home()
    modules_dir = xdg / "speech-dispatcher" / "modules"
    module_bin_dir = Path.home() / ".local" / "libexec" / "speech-dispatcher-modules"
    irodori_dir = xdg / "irodori-tts-spd"
    unit_path = xdg / "systemd" / "user" / "irodori-tts-spd.service"

    python = _resolved_python_bin(python_bin)
    module_script = source_dir / "sd_irodori.py"
    launcher = (
        "#!/bin/sh\n"
        f"exec {_shell_single_quote(python)} {_shell_single_quote(str(module_script))} "
        '"$@"\n'
    )
    conf = (source_dir / "irodori.conf").read_text(encoding="utf-8")
    unit_template = (source_dir / "irodori-tts-spd.service").read_text(encoding="utf-8")
    unit = (
        unit_template.replace("__PYTHON__", python)
        .replace("__REPO_ROOT__", str(repo_root))
        .replace("__CONFIG_PATH__", str(irodori_dir / "config.json"))
    )
    return {
        module_bin_dir / "sd_irodori": launcher,
        modules_dir / "irodori.conf": conf,
        unit_path: unit,
    }


def default_module_button_label(is_default: bool) -> str:
    """Return the toggle button label for making irodori the default or optional module."""
    return "オプションモジュールにする" if is_default else "標準モジュールにする"


def detect_default_module_enabled() -> bool:
    """Return True iff ``irodori`` is the active ``DefaultModule`` in user ``speechd.conf``."""
    from speech_dispatcher import speechd_config

    cfg_path = speechd_config.default_speechd_conf_path(_xdg_config_home())
    if not cfg_path.is_file():
        return False
    try:
        return speechd_config.is_default_module(cfg_path.read_text(encoding="utf-8"))
    except OSError:
        return False


def apply_default_module_setting(
    enabled: bool,
    *,
    runner: Callable[..., Any] | None = None,
    timeout: float = 120.0,
) -> bool:
    """Set ``DefaultModule irodori`` on or off and restart speech-dispatcher if running.

    Returns True if ``speech-dispatcher.service`` was restarted.
    """
    from speech_dispatcher import speechd_config

    cfg_path = speechd_config.default_speechd_conf_path(_xdg_config_home())
    speechd_config.ensure_speechd_conf_exists(cfg_path)
    original = cfg_path.read_text(encoding="utf-8")
    updated = speechd_config.set_default_module(original, enabled)
    if updated != original:
        speechd_config.write_text_atomic(cfg_path, updated)

    run = runner or subprocess.run
    try:
        status = query_service_status("speech-dispatcher.service", runner=run, timeout=timeout)
    except Exception:
        return False
    if status.active_state in {"active", "activating", "reloading"}:
        _run_systemctl_user(["restart", "speech-dispatcher.service"], runner=run, timeout=timeout)
        return True
    return False


def detect_setup_install_state(
    *,
    script_path: Path | None = None,
    python_bin: str | None = None,
) -> str:
    """Classify the user install as current, update available, or not installed."""
    from speech_dispatcher import speechd_config

    script = (Path(script_path) if script_path is not None else install_script_path()).resolve()
    source_dir = script.parent
    xdg = _xdg_config_home()
    irodori_dir = xdg / "irodori-tts-spd"
    module_bin = Path.home() / ".local" / "libexec" / "speech-dispatcher-modules" / "sd_irodori"
    module_conf = xdg / "speech-dispatcher" / "modules" / "irodori.conf"
    expected = expected_setup_files(script_path=script, python_bin=python_bin)
    module_files = (
        module_bin,
        module_conf,
        xdg / "systemd" / "user" / "irodori-tts-spd.service",
    )
    if not any(path.exists() for path in module_files):
        return SETUP_INSTALL_STATE_NOT_INSTALLED
    for path, content in expected.items():
        try:
            if path.read_text(encoding="utf-8") != content:
                return SETUP_INSTALL_STATE_UPDATE
        except OSError:
            return SETUP_INSTALL_STATE_UPDATE
    speechd_conf = speechd_config.default_speechd_conf_path(xdg)
    try:
        conf_text = speechd_conf.read_text(encoding="utf-8")
    except OSError:
        return SETUP_INSTALL_STATE_UPDATE
    if not speechd_config.has_exact_add_module(conf_text, str(module_bin), str(module_conf)):
        return SETUP_INSTALL_STATE_UPDATE
    if not (irodori_dir / "config.json").is_file():
        return SETUP_INSTALL_STATE_UPDATE
    source_voices = source_dir / "voices"
    if source_voices.is_dir():
        for wav in source_voices.glob("*.wav"):
            if not (irodori_dir / "voices" / wav.name).is_file():
                return SETUP_INSTALL_STATE_UPDATE
    return SETUP_INSTALL_STATE_CURRENT


def build_setup_command(action: str, *, script_path: Path | None = None) -> list[str]:
    """Build the installer invocation for one sidebar setup action."""
    if action not in SETUP_ACTIONS:
        raise ValueError(f"Unknown setup action: {action!r}")
    script = Path(script_path) if script_path is not None else install_script_path()
    if not script.is_file():
        raise RuntimeError(f"インストールスクリプトが見つかりません: {script}")
    return ["bash", str(script), *SETUP_ACTION_ARGS[action]]


def run_setup_action(
    action: str,
    *,
    runner: Callable[..., Any] | None = None,
    script_path: Path | None = None,
    python_bin: str | None = None,
    timeout: float = 120.0,
) -> str:
    """Run one install/reset/uninstall action, then reload the user systemd units."""
    command = build_setup_command(action, script_path=script_path)
    run = runner or subprocess.run
    env_update = {
        "PYTHON_BIN": python_bin or os.environ.get("PYTHON_BIN") or sys.executable,
    }
    output = _run_command(command, runner=run, timeout=timeout, env_updates=env_update)
    try:
        _run_systemctl_user(["daemon-reload"], runner=run, timeout=timeout)
    except Exception as exc:
        raise RuntimeError(f"systemd ユーザー設定の再読み込みに失敗しました: {exc}") from exc
    return output


_USE_CONFIG_AUTOSPAWN = object()


@dataclass
class DispatcherSession:
    """A connected Speech Dispatcher client plus the state gathered off the GTK thread."""

    client: Any
    modules: list[str]
    selected_module: str
    warnings: list[str]
    initial_rate: int | None
    initial_pitch: int | None
    initial_volume: int | None
    initial_punctuation: int | None
    languages: list[str]
    target_language: str | None
    voices: list[tuple[str, str | None, str | None]]
    selected_voice_index: int


def build_language_choices(
    preferred_language: str | None,
    current_language: str | None,
    voices: Sequence[tuple[str, str | None, str | None]],
) -> tuple[list[str], str]:
    """Order available language codes and choose the one to activate."""
    languages: list[str] = []

    def add_language(code: str | None) -> None:
        if code and code not in languages:
            languages.append(code)

    add_language(preferred_language)
    add_language(current_language)
    for voice in voices:
        add_language(voice[1])
    for code in DEFAULT_LANGUAGES:
        add_language(code)

    if preferred_language and preferred_language in languages:
        target_language = preferred_language
    elif current_language and current_language in languages:
        target_language = current_language
    elif "ja" in languages:
        target_language = "ja"
    else:
        target_language = languages[0]
    return languages, target_language


def build_voice_choices(
    voices: Sequence[tuple[str, str | None, str | None]],
    target_name: str | None,
) -> tuple[list[str], int]:
    """Build dropdown labels and select a remembered voice when it is present."""
    labels = ["既定音声"] + [format_voice_label(item) for item in voices]
    selected = 0
    if target_name:
        for index, item in enumerate(voices):
            if item[0] == target_name:
                selected = index + 1
                break
    return labels, selected


def read_ssip_setting(client: Any, method_name: str) -> Any:
    """Read one optional SSIP setting, propagating communication loss."""
    getter = getattr(client, method_name, None)
    if getter is None:
        return None
    try:
        return getter()
    except Exception as exc:
        if speechd is not None and isinstance(exc, getattr(speechd, "SSIPCommunicationError", ())):
            raise
        return None


def connect_dispatcher_session(
    *,
    speechd_module: Any,
    client_name: str,
    address: str | None,
    autospawn: Any,
    preferred_module: str | None,
    preferred_language: str | None,
    pending_voice: str | None,
    load_rate: bool,
    load_pitch: bool,
    load_volume: bool,
    load_punctuation: bool,
) -> DispatcherSession:
    """Connect and query Speech Dispatcher without touching GTK widgets.

    The speechd client blocks while waiting for SSIP replies, so this runs in a worker
    thread; the caller applies the returned session on the main loop.
    """
    client = speechd_module.SSIPClient(
        client_name,
        address=address,
        autospawn=autospawn,
    )
    try:
        modules = [str(module) for module in client.list_output_modules()]
        if not modules:
            return DispatcherSession(
                client=client,
                modules=[],
                selected_module="",
                warnings=[],
                initial_rate=None,
                initial_pitch=None,
                initial_volume=None,
                initial_punctuation=None,
                languages=[],
                target_language=None,
                voices=[],
                selected_voice_index=0,
            )

        warnings: list[str] = []
        requested_module = preferred_module
        if requested_module and requested_module in modules:
            selected_module = requested_module
        else:
            if requested_module:
                warnings.append(f"指定された出力モジュール {requested_module!r} が見つかりません。")
            current = client.get_output_module()
            selected_module = current if current in modules else modules[0]
        client.set_output_module(selected_module)

        initial_rate = (
            parse_ssip_int(read_ssip_setting(client, "get_rate"), DEFAULT_RATE)
            if load_rate
            else None
        )
        initial_pitch = (
            parse_ssip_int(read_ssip_setting(client, "get_pitch"), DEFAULT_PITCH)
            if load_pitch
            else None
        )
        initial_volume = (
            parse_ssip_int(read_ssip_setting(client, "get_volume"), DEFAULT_VOLUME)
            if load_volume
            else None
        )
        initial_punctuation = (
            punctuation_index(read_ssip_setting(client, "get_punctuation"))
            if load_punctuation
            else None
        )

        all_voices = dedupe_voices(client.list_synthesis_voices())
        current_language: str | None = None
        try:
            current_language = client.get_language()
        except Exception:
            current_language = None
        languages, target_language = build_language_choices(
            preferred_language, current_language, all_voices
        )
        client.set_language(target_language)
        voices = dedupe_voices(client.list_synthesis_voices(target_language))
        _labels, selected_voice_index = build_voice_choices(voices, pending_voice)
        return DispatcherSession(
            client=client,
            modules=modules,
            selected_module=selected_module,
            warnings=warnings,
            initial_rate=initial_rate,
            initial_pitch=initial_pitch,
            initial_volume=initial_volume,
            initial_punctuation=initial_punctuation,
            languages=languages,
            target_language=target_language,
            voices=voices,
            selected_voice_index=selected_voice_index,
        )
    except Exception:
        try:
            client.close()
        except Exception:
            pass
        raise


def close_dispatcher_session(session: DispatcherSession) -> None:
    """Close a session that will not be installed in the window."""
    try:
        session.client.close()
    except Exception:
        pass


def _ssip_range(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be an integer, got {value!r}") from exc
    if not MIN_SSIP_VALUE <= parsed <= MAX_SSIP_VALUE:
        raise argparse.ArgumentTypeError(
            f"must be between {MIN_SSIP_VALUE} and {MAX_SSIP_VALUE}, got {parsed}"
        )
    return parsed


def sidebar_toggle_icon(sidebar_visible: bool) -> tuple[str, str]:
    """Return the sidebar toggle icon and tooltip for the current visibility."""
    if sidebar_visible:
        return "sidebar-hide-symbolic", "サイドバーを非表示"
    return "sidebar-show-symbolic", "サイドバーを表示"


class ReaderWindow(_WindowBase):
    def __init__(self, app: Any, options: argparse.Namespace | None = None) -> None:
        super().__init__(application=app, title=APP_TITLE)
        self.set_default_size(1200, 700)

        options = options or argparse.Namespace()
        self.client_name = getattr(options, "client_name", None) or DEFAULT_CLIENT_NAME
        self.address = getattr(options, "address", None)
        self.autospawn = getattr(options, "autospawn", None)
        self._state_path: Path | None = None
        self._saved_state: dict[str, Any] = {}
        self._state_warning: str | None = None
        if not bool(getattr(options, "no_state", False)):
            state_file = getattr(options, "state_file", None)
            self._state_path = (
                Path(state_file).expanduser()
                if state_file is not None
                else default_reader_state_path()
            )
            try:
                self._saved_state = load_reader_state(self._state_path)
            except Exception as exc:
                self._state_warning = f"保存設定の読み込みに失敗しました: {exc}"
                print(f"speech_dispatcher/app.py: {self._state_warning}", file=sys.stderr)

        cli_module = getattr(options, "module", None)
        cli_language = getattr(options, "language", None)
        cli_voice = getattr(options, "voice", None)
        self.preferred_module = (
            self._saved_state.get("module") if cli_module is None else cli_module
        )
        self.preferred_language = (
            self._saved_state.get("language") if cli_language is None else cli_language
        )
        self._pending_voice = self._saved_state.get("voice") if cli_voice is None else cli_voice
        self._cli_rate = getattr(options, "rate", None)
        self._cli_pitch = getattr(options, "pitch", None)
        self._cli_volume = getattr(options, "volume", None)
        self._cli_punctuation = getattr(options, "punctuation", None)
        self._cli_spelling = getattr(options, "spelling", None)
        self._cli_ssml = getattr(options, "ssml", None)
        self._settings_synced = False

        self.client: Any = None
        self.modules: list[str] = []
        self.languages: list[str] = []
        self.voices: list[tuple[str, str | None, str | None]] = []
        self._active_module: str | None = None
        self._active_language: str | None = None
        self._updating = False
        self._closing = False
        self._connected = False
        self._service_busy: set[str] = set()
        self._service_log_busy: set[str] = set()
        self._service_status: dict[str, ServiceStatus] = {}
        self._service_widgets: dict[str, dict[str, Any]] = {}
        self._setup_busy = False
        self._setup_widgets: dict[str, Any] = {}
        self._setup_install_state: str | None = None
        self._irodori_default_module: bool | None = None
        self._setup_state_check_generation = 0
        self._screen_reader_widgets: dict[str, Any] = {}
        self._screen_reader_enabled: bool | None = None
        self._screen_reader_busy = False
        self._firefox_widgets: dict[str, Any] = {}
        self._screen_reader_syncing = False
        self._connect_in_progress = False
        self._connect_pending = False
        self._connect_generation = 0
        self._server_config_path = Path(
            getattr(options, "server_config", None) or default_config_path()
        ).expanduser()
        self._server_config_data: dict[str, Any] = {}
        self._server_config_voices: dict[str, dict[str, Any]] = {}
        self._server_config_voice_names: list[str] = []
        self._selected_server_config_voice: str | None = None
        self._server_config_widgets: dict[str, Any] = {}
        self._server_config_loading = False
        self._server_config_loaded = False
        self._server_config_eval_busy = False
        self._server_config_restart_pending = False
        self._tag_catalog: tuple[TagEntry, ...] | None = None
        self._tag_autocompletes: list[TagAutocomplete] = []

        window_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
        window_box.set_margin_top(18)
        window_box.set_margin_bottom(18)
        window_box.set_margin_start(18)
        window_box.set_margin_end(18)
        self.set_child(window_box)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        root.set_hexpand(True)
        root.set_vexpand(True)
        window_box.append(root)

        title_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        root.append(title_row)
        title = Gtk.Label(label=APP_TITLE)
        title.add_css_class("title-2")
        title.set_xalign(0)
        title.set_hexpand(True)
        title_row.append(title)
        self.sidebar_toggle_button = Gtk.Button.new_from_icon_name(sidebar_toggle_icon(True)[0])
        self.sidebar_toggle_button.set_tooltip_text(sidebar_toggle_icon(True)[1])
        self.sidebar_toggle_button.connect("clicked", self.on_sidebar_toggle)
        title_row.append(self.sidebar_toggle_button)
        self._sidebar_visible = True

        self.example_paths = list_example_texts()
        text_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        root.append(text_header)
        label = Gtk.Label(label="読み上げる文章")
        label.set_xalign(0)
        label.set_hexpand(True)
        text_header.append(label)
        self.example_dropdown = Gtk.DropDown.new_from_strings(
            [EXAMPLE_TEXT_PLACEHOLDER, *(path.name for path in self.example_paths)]
        )
        self.example_dropdown.set_tooltip_text(
            "examples/ の .txt ファイルを読み上げる文章へ読み込みます"
        )
        self.example_dropdown.connect("notify::selected", self.on_example_changed)
        text_header.append(self.example_dropdown)

        self.text_view = Gtk.TextView()
        self.text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        initial_text = getattr(options, "text", None)
        if initial_text is None:
            initial_text = DEFAULT_TEXT
        self.text_view.get_buffer().set_text(initial_text)
        self.text_view.get_buffer().connect("changed", self.on_text_changed)
        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_min_content_height(150)
        scroll.set_child(self.text_view)
        root.append(scroll)

        self.grid = Gtk.Grid(column_spacing=12, row_spacing=8)
        root.append(self.grid)

        self.module_dropdown = self._add_dropdown_row(
            0, "出力モジュール", ["取得中…"], self.on_module_changed
        )
        self.language_dropdown = self._add_dropdown_row(
            1, "言語", ["取得中…"], self.on_language_changed
        )
        self.voice_dropdown = self._add_dropdown_row(2, "音声", ["既定音声"])

        self.rate_scale, self.rate_value = self._add_scale_row(
            3,
            "読み上げ速度",
            self._initial_scale_value("rate", self._cli_rate, DEFAULT_RATE),
        )
        self.pitch_scale, self.pitch_value = self._add_scale_row(
            4,
            "声の高さ",
            self._initial_scale_value("pitch", self._cli_pitch, DEFAULT_PITCH),
        )
        self.volume_scale, self.volume_value = self._add_scale_row(
            5,
            "音量",
            self._initial_scale_value("volume", self._cli_volume, DEFAULT_VOLUME),
        )

        self.advanced = Gtk.Expander(label="詳細設定")
        self.advanced.set_expanded(False)
        root.append(self.advanced)

        advanced_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        advanced_box.set_margin_top(8)
        self.advanced.set_child(advanced_box)

        punctuation_grid = Gtk.Grid(column_spacing=12, row_spacing=8)
        advanced_box.append(punctuation_grid)
        self.punctuation_dropdown = self._add_dropdown_row(
            0,
            "句読点の読み上げ",
            [label for label, _value in PUNCTUATION_CHOICES],
            parent=punctuation_grid,
        )
        initial_punctuation = (
            self._cli_punctuation
            if self._cli_punctuation is not None
            else self._saved_state.get("punctuation")
        )
        self.punctuation_dropdown.set_selected(punctuation_index(initial_punctuation))

        self.spelling_check = Gtk.CheckButton(label="1文字ずつ綴って読む (spelling)")
        self.spelling_check.set_active(
            bool(
                self._cli_spelling
                if self._cli_spelling is not None
                else self._saved_state.get("spelling", False)
            )
        )
        advanced_box.append(self.spelling_check)
        self.ssml_check = Gtk.CheckButton(label="テキストを SSML として解釈する")
        self.ssml_check.set_active(
            bool(
                self._cli_ssml
                if self._cli_ssml is not None
                else self._saved_state.get("ssml", False)
            )
        )
        advanced_box.append(self.ssml_check)

        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        root.append(actions)

        self.speak_button = self._add_button(
            actions, "▶ 読み上げ", self.on_speak, css_class="suggested-action"
        )
        self.pause_button = self._add_button(actions, "⏸ 一時停止", self.on_pause)
        self.resume_button = self._add_button(actions, "▶ 再開", self.on_resume)
        self.stop_button = self._add_button(actions, "⏹ 現在を停止", self.on_stop)
        self.cancel_button = self._add_button(actions, "⏹ すべて停止", self.on_cancel)
        self.refresh_button = self._add_button(actions, "↻ 再接続・再取得", self.on_refresh)

        self.count_label = Gtk.Label(label="")
        self.count_label.set_xalign(0)
        root.append(self.count_label)

        self.status = Gtk.Label(label="Speech Dispatcher に接続しています…")
        self.status.set_xalign(0)
        self.status.set_wrap(True)
        self.status.set_selectable(True)
        root.append(self.status)

        self.sidebar_separator = Gtk.Separator(orientation=Gtk.Orientation.VERTICAL)
        window_box.append(self.sidebar_separator)
        self.service_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.service_panel.set_size_request(380, -1)
        window_box.append(self.service_panel)

        self._build_setup_controls(self.service_panel)
        self.service_panel.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        # The service/log sidebar scrolls independently; the main reader column
        # stays fixed and never gains a page scrollbar.
        self.service_scroll = Gtk.ScrolledWindow()
        self.service_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.service_scroll.set_hexpand(True)
        self.service_scroll.set_vexpand(True)
        self.service_panel.append(self.service_scroll)
        service_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.service_content = service_content
        self.service_scroll.set_child(service_content)
        self._build_server_config_controls(service_content)
        service_content.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))
        service_heading = Gtk.Label(label="サービス管理")
        service_heading.add_css_class("heading")
        service_heading.set_xalign(0)
        service_content.append(service_heading)
        self._build_service_controls(service_content)
        service_content.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))
        self._build_screen_reader_controls(service_content)
        service_content.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))
        self._build_firefox_controls(service_content)

        self.on_text_changed(self.text_view.get_buffer())
        self._set_connected(False)
        self.connect("close-request", self.on_close)
        self._install_shortcuts()
        self.connect_dispatcher()
        self.refresh_services()
        self._refresh_setup_install_state_async()
        self.refresh_screen_reader()

    # ------------------------------------------------------------------ UI helpers

    def _add_dropdown_row(
        self,
        row: int,
        title: str,
        labels: list[str],
        on_changed: Any = None,
        *,
        parent: Any = None,
    ) -> Any:
        grid = self.grid if parent is None else parent
        label = Gtk.Label(label=title, xalign=0)
        grid.attach(label, 0, row, 1, 1)
        dropdown = Gtk.DropDown.new_from_strings(labels)
        dropdown.set_hexpand(True)
        grid.attach(dropdown, 1, row, 2, 1)
        if on_changed is not None:
            dropdown.connect("notify::selected", on_changed)
        return dropdown

    def _initial_scale_value(self, key: str, cli_value: int | None, default: int) -> int:
        if cli_value is not None:
            return cli_value
        return int(self._saved_state.get(key, default))

    def _add_scale_row(self, row: int, title: str, initial: Any) -> tuple[Any, Any]:
        label = Gtk.Label(label=title, xalign=0)
        self.grid.attach(label, 0, row, 1, 1)
        scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, MIN_SSIP_VALUE, MAX_SSIP_VALUE, 1
        )
        scale.set_value(clamp_ssip_value(int(initial)))
        scale.set_digits(0)
        scale.set_draw_value(False)
        scale.set_hexpand(True)
        self.grid.attach(scale, 1, row, 1, 1)
        value_label = Gtk.Label(xalign=1.0)
        value_label.set_width_chars(5)
        self.grid.attach(value_label, 2, row, 1, 1)
        self._update_scale_label(scale, value_label)
        scale.connect("value-changed", self._on_scale_changed, value_label)
        return scale, value_label

    def _add_button(
        self,
        box: Any,
        label: str,
        callback: Any,
        *,
        css_class: str | None = None,
    ) -> Any:
        button = Gtk.Button(label=label)
        if css_class:
            button.add_css_class(css_class)
        button.connect("clicked", callback)
        box.append(button)
        return button

    # -------------------------------------------- Irodori-TTS server config panel

    def _append_config_entry(self, parent: Any, key: str, title: str) -> Any:
        label = Gtk.Label(label=title, xalign=0)
        parent.append(label)
        entry = Gtk.Entry()
        entry.set_hexpand(True)
        parent.append(entry)
        self._server_config_widgets[key] = entry
        if key in {"warmup_text", "voice_text_prefix"}:
            self._install_tag_autocomplete(entry)
        return entry

    def _install_tag_autocomplete(self, entry: Any) -> None:
        if self._tag_catalog is None:
            self._tag_catalog = load_tag_catalog()
        self._tag_autocompletes.append(TagAutocomplete(entry, self._tag_catalog))

    def _append_config_dropdown(self, parent: Any, key: str, title: str, labels: list[str]) -> Any:
        label = Gtk.Label(label=title, xalign=0)
        parent.append(label)
        dropdown = Gtk.DropDown.new_from_strings(labels)
        dropdown.set_hexpand(True)
        parent.append(dropdown)
        self._server_config_widgets[key] = dropdown
        return dropdown

    def _append_config_text_view(
        self, parent: Any, key: str, title: str, *, height: int = 64
    ) -> Any:
        label = Gtk.Label(label=title, xalign=0)
        parent.append(label)
        view = Gtk.TextView()
        view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        view.set_size_request(-1, height)
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_min_content_height(height)
        scroll.set_child(view)
        parent.append(scroll)
        self._server_config_widgets[key] = view
        return view

    @staticmethod
    def _config_text_view_text(view: Any) -> str:
        buffer = view.get_buffer()
        start, end = buffer.get_bounds()
        return str(buffer.get_text(start, end, False))

    def _build_server_config_controls(self, container: Any) -> None:
        expander = Gtk.Expander(label="Irodori-TTS サーバー設定（音源含む）")
        expander.set_expanded(False)
        container.append(expander)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(8)
        expander.set_child(box)

        path_label = Gtk.Label(label=f"設定ファイル: {self._server_config_path}", xalign=0)
        path_label.add_css_class("dim-label")
        path_label.set_wrap(True)
        path_label.set_selectable(True)
        box.append(path_label)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        box.append(buttons)
        reload_button = Gtk.Button(label="↻ 再読み込み")
        reload_button.connect("clicked", self.on_server_config_reload)
        buttons.append(reload_button)
        save_button = Gtk.Button(label="保存")
        save_button.add_css_class("suggested-action")
        save_button.set_hexpand(True)
        save_button.connect("clicked", self.on_server_config_save)
        buttons.append(save_button)
        save_and_restart_button = Gtk.Button(label="保存してサーバー再起動")
        save_and_restart_button.connect("clicked", self.on_server_config_save_and_restart)
        buttons.append(save_and_restart_button)
        status_label = Gtk.Label(label="", xalign=0)
        status_label.set_wrap(True)
        status_label.set_selectable(True)
        box.append(status_label)
        self._server_config_widgets = {
            "expander": expander,
            "reload": reload_button,
            "save": save_button,
            "save_and_restart": save_and_restart_button,
            "status": status_label,
        }

        global_expander = Gtk.Expander(label="サーバー基本設定")
        global_expander.set_expanded(False)
        box.append(global_expander)
        global_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        global_box.set_margin_top(6)
        global_expander.set_child(global_box)
        self._append_config_dropdown(
            global_box,
            "checkpoint_mode",
            "チェックポイント種別",
            [label for _value, label in SERVER_CONFIG_CHECKPOINT_MODES],
        )
        self._append_config_entry(global_box, "checkpoint", "チェックポイント")
        self._append_config_entry(global_box, "codec_repo", "コーデックリポジトリ")
        self._append_config_dropdown(
            global_box,
            "t_schedule_mode",
            "t_schedule_mode",
            list(SERVER_CONFIG_T_SCHEDULE_MODES),
        )
        self._append_config_entry(global_box, "num_steps", "num_steps（空欄で既定）")
        self._append_config_dropdown(
            global_box,
            "cfg_guidance_mode",
            "cfg_guidance_mode",
            list(SERVER_CONFIG_GUIDANCE_MODES),
        )
        for key in (
            "cfg_scale_text",
            "cfg_scale_speaker",
            "cfg_scale_voice",
            "cfg_scale_style",
        ):
            self._append_config_entry(global_box, key, key)
        for key in ("model_device", "codec_device", "model_precision", "codec_precision"):
            self._append_config_entry(global_box, key, f"{key}（空欄で自動）")
        for key in (
            "low_vram",
            "pin_memory",
            "rf_cuda_graph",
            "mf_cuda_graph",
            "trim_tail",
            "warmup",
        ):
            check = Gtk.CheckButton(label=key)
            global_box.append(check)
            self._server_config_widgets[key] = check
        self._append_config_entry(global_box, "warmup_text", "warmup_text")

        voices_expander = Gtk.Expander(label="音源プロファイル")
        voices_expander.set_expanded(True)
        box.append(voices_expander)
        voice_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        voice_box.set_margin_top(8)
        voices_expander.set_child(voice_box)
        self._server_config_widgets["voices_expander"] = voices_expander
        self._append_config_dropdown(voice_box, "voice_selector", "編集する音源", ["（未読込）"])
        self._server_config_widgets["voice_selector"].connect(
            "notify::selected", self.on_server_config_voice_changed
        )
        add_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        voice_box.append(add_row)
        new_voice = Gtk.Entry()
        new_voice.set_placeholder_text("新しい音源名")
        new_voice.set_hexpand(True)
        add_row.append(new_voice)
        self._server_config_widgets["new_voice_name"] = new_voice
        add_button = Gtk.Button(label="追加")
        add_button.connect("clicked", self.on_server_config_voice_add)
        add_row.append(add_button)
        delete_button = Gtk.Button(label="削除")
        delete_button.connect("clicked", self.on_server_config_voice_delete)
        add_row.append(delete_button)
        self._append_config_entry(voice_box, "voice_ref_wav", "ref_wav（参照 WAV）")
        self._append_config_text_view(voice_box, "voice_voice_caption", "voice_caption")
        self._append_config_text_view(voice_box, "voice_style_caption", "style_caption")
        self._append_config_entry(voice_box, "voice_text_prefix", "text_prefix")
        self._append_config_entry(voice_box, "voice_text_suffix", "text_suffix")
        self._append_config_entry(voice_box, "voice_duration_scale", "duration_scale")
        self._append_config_entry(voice_box, "voice_seed", "seed（空欄で未指定）")
        eval_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        voice_box.append(eval_row)
        reference_eval_button = Gtk.Button(label="参照音源を評価")
        reference_eval_button.set_hexpand(True)
        reference_eval_button.connect(
            "clicked", lambda _button: self.on_server_config_evaluate("reference")
        )
        eval_row.append(reference_eval_button)
        styled_eval_button = Gtk.Button(label="style captionなど適用後を評価")
        styled_eval_button.set_hexpand(True)
        styled_eval_button.connect(
            "clicked", lambda _button: self.on_server_config_evaluate("styled")
        )
        eval_row.append(styled_eval_button)
        self._server_config_widgets["eval_reference"] = reference_eval_button
        self._server_config_widgets["eval_styled"] = styled_eval_button
        eval_status = Gtk.Label(label="", xalign=0)
        eval_status.set_wrap(True)
        eval_status.set_selectable(True)
        voice_box.append(eval_status)
        self._server_config_widgets["eval_status"] = eval_status
        note = Gtk.Label(
            label=(
                "ref_wav と voice_caption はどちらか一方だけ指定できます。"
                "相対パスは設定ファイルのディレクトリ基準です。"
            ),
            xalign=0,
        )
        note.add_css_class("dim-label")
        note.set_wrap(True)
        voice_box.append(note)
        self._reload_server_config()

    def _set_server_config_status(self, text: str, *, error: bool = False) -> None:
        status_label = self._server_config_widgets.get("status")
        if status_label is None:
            return
        status_label.set_text(text)
        if error:
            status_label.add_css_class("error")
        else:
            status_label.remove_css_class("error")

    def _set_server_config_loaded(self, loaded: bool) -> None:
        self._server_config_loaded = loaded
        for key in ("save", "save_and_restart"):
            save_button = self._server_config_widgets.get(key)
            if save_button is not None:
                save_button.set_sensitive(loaded)
        if not self._server_config_eval_busy:
            for key in ("eval_reference", "eval_styled"):
                button = self._server_config_widgets.get(key)
                if button is not None:
                    button.set_sensitive(loaded)

    def _set_server_config_eval_busy(self, busy: bool) -> None:
        self._server_config_eval_busy = busy
        for key in ("eval_reference", "eval_styled", "reload", "save", "save_and_restart"):
            button = self._server_config_widgets.get(key)
            if button is None:
                continue
            if key in {"save", "save_and_restart"}:
                button.set_sensitive(not busy and self._server_config_loaded)
            elif key in {"eval_reference", "eval_styled"}:
                button.set_sensitive(not busy and self._server_config_loaded)
            else:
                button.set_sensitive(not busy)

    def _populate_server_config_global_form(self, values: dict[str, Any]) -> None:
        widgets = self._server_config_widgets
        modes = [value for value, _label in SERVER_CONFIG_CHECKPOINT_MODES]
        widgets["checkpoint_mode"].set_selected(modes.index(values["checkpoint_mode"]))
        for key in (
            "checkpoint",
            "codec_repo",
            "model_device",
            "codec_device",
            "model_precision",
            "codec_precision",
            "num_steps",
            "cfg_scale_text",
            "cfg_scale_speaker",
            "cfg_scale_voice",
            "cfg_scale_style",
            "warmup_text",
        ):
            widgets[key].set_text(str(values[key]))
        widgets["t_schedule_mode"].set_selected(
            list(SERVER_CONFIG_T_SCHEDULE_MODES).index(values["t_schedule_mode"])
        )
        widgets["cfg_guidance_mode"].set_selected(
            list(SERVER_CONFIG_GUIDANCE_MODES).index(values["cfg_guidance_mode"])
        )
        for key in (
            "low_vram",
            "pin_memory",
            "rf_cuda_graph",
            "mf_cuda_graph",
            "trim_tail",
            "warmup",
        ):
            widgets[key].set_active(bool(values[key]))

    def _read_server_config_global_form(self) -> dict[str, Any]:
        widgets = self._server_config_widgets

        def selected_value(key: str, values: Sequence[str]) -> str:
            index = int(widgets[key].get_selected())
            if not 0 <= index < len(values):
                raise ValueError(f"{key} を選択してください。")
            return str(values[index])

        return {
            "checkpoint_mode": selected_value(
                "checkpoint_mode", [value for value, _label in SERVER_CONFIG_CHECKPOINT_MODES]
            ),
            "checkpoint": widgets["checkpoint"].get_text(),
            "codec_repo": widgets["codec_repo"].get_text(),
            "model_device": widgets["model_device"].get_text(),
            "codec_device": widgets["codec_device"].get_text(),
            "model_precision": widgets["model_precision"].get_text(),
            "codec_precision": widgets["codec_precision"].get_text(),
            "low_vram": bool(widgets["low_vram"].get_active()),
            "pin_memory": bool(widgets["pin_memory"].get_active()),
            "t_schedule_mode": selected_value("t_schedule_mode", SERVER_CONFIG_T_SCHEDULE_MODES),
            "num_steps": widgets["num_steps"].get_text(),
            "cfg_guidance_mode": selected_value("cfg_guidance_mode", SERVER_CONFIG_GUIDANCE_MODES),
            "cfg_scale_text": widgets["cfg_scale_text"].get_text(),
            "cfg_scale_speaker": widgets["cfg_scale_speaker"].get_text(),
            "cfg_scale_voice": widgets["cfg_scale_voice"].get_text(),
            "cfg_scale_style": widgets["cfg_scale_style"].get_text(),
            "rf_cuda_graph": bool(widgets["rf_cuda_graph"].get_active()),
            "mf_cuda_graph": bool(widgets["mf_cuda_graph"].get_active()),
            "trim_tail": bool(widgets["trim_tail"].get_active()),
            "warmup": bool(widgets["warmup"].get_active()),
            "warmup_text": widgets["warmup_text"].get_text(),
        }

    def _populate_server_config_voice_form(self, name: str) -> None:
        profile_data = self._server_config_voices.get(name, {})
        try:
            profile = VoiceProfile.from_dict(profile_data, name)
        except ValueError as exc:
            self._set_server_config_status(f"音源 {name} の設定が不正です: {exc}", error=True)
            return
        widgets = self._server_config_widgets
        widgets["voice_ref_wav"].set_text(profile.ref_wav or "")
        widgets["voice_voice_caption"].get_buffer().set_text(profile.voice_caption or "")
        widgets["voice_style_caption"].get_buffer().set_text(profile.style_caption or "")
        widgets["voice_text_prefix"].set_text(profile.text_prefix)
        widgets["voice_text_suffix"].set_text(profile.text_suffix)
        widgets["voice_duration_scale"].set_text(str(profile.duration_scale))
        widgets["voice_seed"].set_text("" if profile.seed is None else str(profile.seed))

    def _read_server_config_voice_form(self, name: str) -> dict[str, Any]:
        widgets = self._server_config_widgets
        return build_voice_profile_data(
            name,
            ref_wav=widgets["voice_ref_wav"].get_text(),
            voice_caption=self._config_text_view_text(widgets["voice_voice_caption"]),
            style_caption=self._config_text_view_text(widgets["voice_style_caption"]),
            text_prefix=widgets["voice_text_prefix"].get_text(),
            text_suffix=widgets["voice_text_suffix"].get_text(),
            duration_scale=widgets["voice_duration_scale"].get_text(),
            seed=widgets["voice_seed"].get_text(),
        )

    def _load_server_config_voice_selector(self, select_name: str | None) -> None:
        names = list(self._server_config_voices.keys())
        self._server_config_voice_names = names
        selected = names.index(select_name) if select_name in names else 0
        dropdown = self._server_config_widgets["voice_selector"]
        self._server_config_loading = True
        try:
            dropdown.set_model(Gtk.StringList.new(names))
            if names:
                dropdown.set_selected(selected)
        finally:
            self._server_config_loading = False
        self._selected_server_config_voice = names[selected] if names else None
        if self._selected_server_config_voice is not None:
            self._populate_server_config_voice_form(self._selected_server_config_voice)

    def _commit_server_config_voice_form(self) -> bool:
        name = self._selected_server_config_voice
        if name is None:
            return True
        try:
            profile_data = self._read_server_config_voice_form(name)
        except ValueError as exc:
            self._set_server_config_status(f"入力エラー: {exc}", error=True)
            return False
        self._server_config_voices[name] = profile_data
        return True

    def _reload_server_config(self) -> None:
        previous = self._selected_server_config_voice
        eval_status = self._server_config_widgets.get("eval_status")
        if eval_status is not None:
            eval_status.set_text("")
        try:
            data = load_server_config_data(self._server_config_path)
            values = server_config_form_values(data, self._server_config_path)
            voices = server_config_voice_data(data)
        except Exception as exc:
            self._server_config_data = {}
            self._server_config_voices = {}
            self._server_config_voice_names = []
            self._selected_server_config_voice = None
            self._set_server_config_loaded(False)
            message = f"設定を読み込めませんでした: {exc}"
            self._set_server_config_status(message, error=True)
            print(f"speech_dispatcher/app.py: {message}", file=sys.stderr)
            return
        self._server_config_data = data
        self._server_config_voices = voices
        self._populate_server_config_global_form(values)
        self._load_server_config_voice_selector(previous)
        self._set_server_config_loaded(True)
        self._set_server_config_status(
            f"設定を読み込みました（音源 {len(voices)} 件）。編集後は「保存」を押してください。"
        )

    def on_server_config_reload(self, _button: Any) -> None:
        if self._server_config_eval_busy:
            return
        self._reload_server_config()

    def on_server_config_voice_changed(self, dropdown: Any, _pspec: Any) -> None:
        if self._server_config_loading or not self._server_config_loaded:
            return
        names = self._server_config_voice_names
        index = int(dropdown.get_selected())
        if not 0 <= index < len(names):
            return
        new_name = names[index]
        old_name = self._selected_server_config_voice
        if new_name == old_name:
            return
        if old_name is not None and old_name in self._server_config_voices:
            try:
                profile_data = self._read_server_config_voice_form(old_name)
            except ValueError as exc:
                self._set_server_config_status(f"入力エラー: {exc}", error=True)
                self._server_config_loading = True
                try:
                    dropdown.set_selected(names.index(old_name))
                finally:
                    self._server_config_loading = False
                return
            self._server_config_voices[old_name] = profile_data
        self._selected_server_config_voice = new_name
        self._populate_server_config_voice_form(new_name)
        self._set_server_config_status(f"編集中の音源: {new_name}")

    def on_server_config_voice_add(self, _button: Any) -> None:
        if not self._server_config_loaded:
            return
        name_entry = self._server_config_widgets["new_voice_name"]
        name = name_entry.get_text().strip()
        if not name:
            self._set_server_config_status("追加する音源名を入力してください。", error=True)
            return
        if name in self._server_config_voices:
            self._set_server_config_status(f"音源 {name} は既に存在します。", error=True)
            return
        if not self._commit_server_config_voice_form():
            return
        self._server_config_voices[name] = {}
        name_entry.set_text("")
        self._load_server_config_voice_selector(name)
        self._set_server_config_status(f"音源 {name} を追加しました（保存で確定します）。")

    def on_server_config_voice_delete(self, _button: Any) -> None:
        if not self._server_config_loaded:
            return
        name = self._selected_server_config_voice
        if name is None or name not in self._server_config_voices:
            return
        if len(self._server_config_voices) <= 1:
            self._set_server_config_status("最後の音源は削除できません。", error=True)
            return
        names = list(self._server_config_voices.keys())
        index = names.index(name)
        del self._server_config_voices[name]
        remaining = list(self._server_config_voices.keys())
        next_name = remaining[min(index, len(remaining) - 1)]
        self._load_server_config_voice_selector(next_name)
        self._set_server_config_status(f"音源 {name} を削除しました（保存で確定します）。")

    def _save_server_config(self) -> bool:
        if self._server_config_eval_busy:
            return False
        if not self._server_config_loaded:
            self._set_server_config_status("先に設定ファイルを読み込んでください。", error=True)
            return False
        try:
            if not self._commit_server_config_voice_form():
                return False
            data = build_server_config_data(
                self._server_config_data,
                self._read_server_config_global_form(),
                self._server_config_voices,
            )
            save_server_config_data(self._server_config_path, data)
        except Exception as exc:
            message = f"保存に失敗しました: {exc}"
            self._set_server_config_status(message, error=True)
            print(f"speech_dispatcher/app.py: {message}", file=sys.stderr)
            return False
        self._server_config_data = data
        return True

    def on_server_config_save(self, _button: Any) -> None:
        if self._server_config_eval_busy:
            return
        if self._save_server_config():
            self._set_server_config_status(
                "保存しました。Irodori-TTS デーモンを再起動すると反映されます。"
            )

    def on_server_config_save_and_restart(self, _button: Any) -> None:
        if self._server_config_eval_busy:
            return
        if IRODORI_SERVICE.unit in self._service_busy:
            self._set_server_config_status(
                "Irodori-TTS デーモンの操作中です。完了後にもう一度お試しください。",
                error=True,
            )
            return
        if not self._save_server_config():
            return
        self._server_config_restart_pending = True
        self._set_server_config_status("保存しました。Irodori-TTS デーモンを再起動しています…")
        self._start_service_task(IRODORI_SERVICE, "restart")

    def _current_server_config_for_evaluation(self) -> ServerConfig | None:
        if not self._server_config_loaded:
            self._set_server_config_status("先に設定ファイルを読み込んでください。", error=True)
            return None
        if not self._commit_server_config_voice_form():
            return None
        try:
            form_values = self._read_server_config_global_form()
            data = build_server_config_data(
                self._server_config_data,
                form_values,
                self._server_config_voices,
            )
            return ServerConfig.from_dict(data, base_dir=self._server_config_path.resolve().parent)
        except Exception as exc:
            self._set_server_config_status(f"評価前の設定確認に失敗しました: {exc}", error=True)
            return None

    def on_server_config_evaluate(self, mode: str) -> None:
        if self._server_config_eval_busy:
            return
        if mode not in {"reference", "styled"}:
            self._set_server_config_status(f"不明な評価種別です: {mode!r}", error=True)
            return
        name = self._selected_server_config_voice
        if name is None:
            self._set_server_config_status("評価する音源を選択してください。", error=True)
            return
        cfg = self._current_server_config_for_evaluation()
        if cfg is None:
            return
        try:
            output_path = default_voice_evaluation_output_path(name, mode)
        except ValueError as exc:
            self._set_server_config_status(str(exc), error=True)
            return
        label = "参照音源" if mode == "reference" else "style captionなど適用後"
        self._set_server_config_eval_busy(True)
        eval_status = self._server_config_widgets.get("eval_status")
        if eval_status is not None:
            eval_status.remove_css_class("error")
            eval_status.set_text(f"{label}を評価中…（AudioSRとAADDを実行します）")
        thread = threading.Thread(
            target=self._server_config_evaluation_worker,
            args=(cfg, name, mode, output_path),
            name=f"speech-voice-eval-{mode}",
            daemon=True,
        )
        thread.start()

    def _server_config_evaluation_worker(
        self,
        cfg: ServerConfig,
        name: str,
        mode: str,
        output_path: Path,
    ) -> None:
        result: Any = None
        error: str | None = None
        try:
            from speech_dispatcher.voice_evaluation import evaluate_voice_profile

            result = evaluate_voice_profile(cfg, name, mode, output_wav=output_path)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if GLib is not None and not self._closing:
            GLib.idle_add(self._server_config_evaluation_done, mode, result, error)

    def _server_config_evaluation_done(
        self,
        mode: str,
        result: Any,
        error: str | None,
    ) -> bool:
        if self._closing:
            return False
        self._set_server_config_eval_busy(False)
        eval_status = self._server_config_widgets.get("eval_status")
        if error is not None:
            label = "参照音源" if mode == "reference" else "style captionなど適用後"
            message = f"{label}の評価に失敗しました: {error}"
            if eval_status is not None:
                eval_status.add_css_class("error")
                eval_status.set_text(message)
            print(f"speech_dispatcher/app.py: {message}", file=sys.stderr)
            return False
        if eval_status is not None:
            eval_status.remove_css_class("error")
            eval_status.set_text(format_voice_evaluation_result(result))
        return False

    def _build_setup_controls(self, panel: Any) -> None:
        heading = Gtk.Label(label="セットアップ", xalign=0)
        heading.add_css_class("heading")
        panel.append(heading)

        buttons: dict[str, Any] = {}
        first_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        panel.append(first_row)
        for action in ("install", "reset"):
            button = Gtk.Button(label=SETUP_ACTION_LABELS[action])
            button.set_hexpand(True)
            button.connect("clicked", lambda _button, act=action: self.on_setup_action(act))
            first_row.append(button)
            buttons[action] = button

        second_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        panel.append(second_row)

        default_button = Gtk.Button(label=default_module_button_label(False))
        default_button.set_hexpand(True)
        default_button.connect("clicked", lambda _button: self.on_toggle_default_module())
        second_row.append(default_button)
        buttons["default_module"] = default_button

        uninstall_button = Gtk.Button(label=SETUP_ACTION_LABELS["uninstall"])
        uninstall_button.set_hexpand(True)
        uninstall_button.connect(
            "clicked", lambda _button, act="uninstall": self.on_setup_action(act)
        )
        second_row.append(uninstall_button)
        buttons["uninstall"] = uninstall_button

        status_label = Gtk.Label(label="", xalign=0)
        status_label.set_wrap(True)
        status_label.set_selectable(True)
        status_label.set_visible(False)
        panel.append(status_label)
        self._setup_widgets = {"buttons": buttons, "status": status_label}

    def _set_setup_buttons_sensitive(self, enabled: bool) -> None:
        buttons = self._setup_widgets.get("buttons", {})
        if not enabled:
            for button in buttons.values():
                button.set_sensitive(False)
            return
        if self._setup_install_state is None:
            for button in buttons.values():
                button.set_sensitive(True)
            return
        self._apply_setup_install_state()

    def _apply_setup_install_state(self) -> None:
        state = self._setup_install_state
        buttons = self._setup_widgets.get("buttons", {})
        if state not in SETUP_INSTALL_STATES or not buttons:
            return
        install_label, install_sensitive, uninstall_sensitive = setup_install_button_state(state)
        if "install" in buttons:
            buttons["install"].set_label(install_label)
            buttons["install"].set_sensitive(install_sensitive and not self._setup_busy)
        if "reset" in buttons:
            buttons["reset"].set_sensitive(not self._setup_busy)
        if "default_module" in buttons:
            is_default = bool(getattr(self, "_irodori_default_module", False))
            buttons["default_module"].set_label(default_module_button_label(is_default))
            buttons["default_module"].set_sensitive(uninstall_sensitive and not self._setup_busy)
        if "uninstall" in buttons:
            buttons["uninstall"].set_sensitive(uninstall_sensitive and not self._setup_busy)

    def _refresh_setup_install_state_async(self) -> None:
        self._setup_state_check_generation += 1
        generation = self._setup_state_check_generation
        thread = threading.Thread(
            target=self._setup_state_worker,
            args=(generation,),
            name="speech-setup-state",
            daemon=True,
        )
        thread.start()

    def _setup_state_worker(self, generation: int) -> None:
        state: str | None = None
        is_default: bool | None = None
        error: str | None = None
        try:
            state = detect_setup_install_state()
            is_default = detect_default_module_enabled()
        except Exception as exc:
            error = str(exc)
        if GLib is not None and not self._closing:
            GLib.idle_add(self._setup_state_done, generation, state, error, is_default)

    def _setup_state_done(
        self,
        generation: int,
        state: str | None,
        error: str | None,
        is_default: bool | None = None,
    ) -> bool:
        if self._closing or generation != self._setup_state_check_generation:
            return False
        if error is not None or state not in SETUP_INSTALL_STATES:
            if error:
                print(
                    f"speech_dispatcher/app.py: インストール状態を判定できません: {error}",
                    file=sys.stderr,
                )
            return False
        self._setup_install_state = state
        if is_default is not None:
            self._irodori_default_module = bool(is_default)
        self._apply_setup_install_state()
        return False

    def on_toggle_default_module(self) -> None:
        if self._closing or self._setup_busy:
            return
        currently_default = bool(getattr(self, "_irodori_default_module", False))
        target_enabled = not currently_default
        label = default_module_button_label(currently_default)
        self._setup_busy = True
        self._set_setup_buttons_sensitive(False)
        self._set_setup_status(f"{label}を実行中…")
        self._set_status(f"{label}を実行しています…")
        thread = threading.Thread(
            target=self._default_module_worker,
            args=(target_enabled,),
            name="speech-default-module",
            daemon=True,
        )
        thread.start()

    def _default_module_worker(self, enabled: bool) -> None:
        restarted = False
        error: str | None = None
        try:
            restarted = apply_default_module_setting(enabled)
        except Exception as exc:
            error = str(exc)
        if GLib is not None and not self._closing:
            GLib.idle_add(self._default_module_done, enabled, restarted, error)

    def _default_module_done(
        self,
        enabled: bool,
        restarted: bool,
        error: str | None,
    ) -> bool:
        if self._closing:
            return False
        self._setup_busy = False
        if error is not None:
            self._set_setup_buttons_sensitive(True)
            message = f"標準モジュールの切り替えに失敗しました: {error}"
            self._set_setup_status(message)
            self._set_status(message)
            return False
        self._irodori_default_module = enabled
        self._set_setup_buttons_sensitive(True)
        mode_text = "標準モジュール" if enabled else "オプションモジュール"
        suffix = (
            "Speech Dispatcher を再起動しました。"
            if restarted
            else "次回 Speech Dispatcher 起動時から反映されます。"
        )
        message = f"Irodori-TTS を{mode_text}に設定しました。{suffix}"
        self._set_setup_status(message)
        self._set_status(message)
        self.refresh_services()
        return False

    def _set_setup_status(self, text: str) -> None:
        status_label = self._setup_widgets.get("status")
        if status_label is None:
            return
        status_label.set_text(text)
        status_label.set_visible(bool(text))

    def on_setup_action(self, action: str) -> None:
        if action not in SETUP_ACTIONS:
            return
        if self._closing or self._setup_busy:
            return
        self._setup_busy = True
        self._set_setup_buttons_sensitive(False)
        label = setup_action_label(action, getattr(self, "_setup_install_state", None))
        self._set_setup_status(f"{label}を実行中…")
        self._set_status(f"{label}を実行しています…")
        thread = threading.Thread(
            target=self._setup_worker,
            args=(action,),
            name=f"speech-setup-{action}",
            daemon=True,
        )
        thread.start()

    def _setup_worker(self, action: str) -> None:
        output: str | None = None
        error: str | None = None
        try:
            output = run_setup_action(action)
        except Exception as exc:
            error = str(exc)
        if GLib is not None and not self._closing:
            GLib.idle_add(self._setup_task_done, action, output, error)

    def _setup_task_done(
        self,
        action: str,
        output: str | None,
        error: str | None,
    ) -> bool:
        if self._closing:
            return False
        self._setup_busy = False
        self._set_setup_buttons_sensitive(True)
        label = setup_action_label(action, getattr(self, "_setup_install_state", None))
        status_label = self._setup_widgets.get("status")
        if status_label is not None:
            status_label.set_tooltip_text((output or "").strip() or None)
        if error is not None:
            message = f"{label}に失敗しました: {error}"
            self._set_setup_status(message)
            self._set_status(message)
            return False
        if action == "install":
            message = f"{label}が完了しました。必要に応じてサービスを起動してください。"
        elif action == "reset":
            message = "標準設定へ戻しました。Irodori-TTS デーモンを再起動すると反映されます。"
        else:
            message = (
                "アンインストールが完了しました。Speech Dispatcher を再起動すると反映されます。"
            )
        self._set_setup_status(message)
        self._set_status(message)
        self.refresh_services()
        refresh_state = getattr(self, "_refresh_setup_install_state_async", None)
        if refresh_state is not None:
            refresh_state()
        return False

    def _build_service_controls(self, container: Any) -> None:
        for index, service in enumerate(MANAGED_SERVICES):
            if index:
                container.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))
            group = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            container.append(group)

            header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            group.append(header)
            title = Gtk.Label(label=service.label, xalign=0)
            title.add_css_class("heading")
            title.set_hexpand(True)
            header.append(title)
            log_button = Gtk.Button(label="ログを表示")
            log_button.connect(
                "clicked", lambda _button, item=service: self.on_service_log_toggle(item)
            )
            header.append(log_button)
            refresh_button = Gtk.Button(label="↻ 更新")
            refresh_button.connect(
                "clicked", lambda _button, item=service: self.refresh_service(item)
            )
            header.append(refresh_button)

            unit_label = Gtk.Label(label=service.unit, xalign=0)
            unit_label.add_css_class("dim-label")
            unit_label.set_wrap(True)
            unit_label.set_selectable(True)
            group.append(unit_label)

            status_label = Gtk.Label(label="状態を確認中…", xalign=0)
            status_label.set_wrap(True)
            status_label.set_selectable(True)
            group.append(status_label)

            buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            group.append(buttons)
            action_buttons: dict[str, Any] = {}
            for action in ("start", "stop", "force_stop", "restart"):
                button = Gtk.Button(label=SERVICE_ACTION_LABELS[action])
                button.connect(
                    "clicked",
                    lambda _button, item=service, act=action: self.on_service_action(item, act),
                )
                buttons.append(button)
                action_buttons[action] = button

            if service.autostart_controls:
                autostart_buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
                group.append(autostart_buttons)
                for action, label in (
                    ("enable", "自動起動を有効化"),
                    ("disable", "自動起動を無効化"),
                ):
                    button = Gtk.Button(label=label)
                    button.set_hexpand(True)
                    button.connect(
                        "clicked",
                        lambda _button, item=service, act=action: self.on_service_action(item, act),
                    )
                    autostart_buttons.append(button)
                    action_buttons[action] = button

            log_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
            log_box.set_visible(False)
            log_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            log_box.append(log_header)
            log_title = Gtk.Label(label=f"ログ (直近 {SERVICE_LOG_LINES} 行)", xalign=0)
            log_title.set_hexpand(True)
            log_header.append(log_title)
            log_refresh_button = Gtk.Button(label="ログ更新")
            log_refresh_button.connect(
                "clicked", lambda _button, item=service: self.refresh_service_logs(item)
            )
            log_header.append(log_refresh_button)
            log_close_button = Gtk.Button(label="閉じる")
            log_close_button.connect(
                "clicked", lambda _button, item=service: self.close_service_log(item)
            )
            log_header.append(log_close_button)

            log_view = Gtk.TextView()
            log_view.set_editable(False)
            log_view.set_cursor_visible(False)
            log_view.add_css_class("monospace")
            log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
            log_scroll = Gtk.ScrolledWindow()
            log_scroll.set_min_content_height(150)
            log_scroll.set_hexpand(True)
            log_scroll.set_child(log_view)
            log_box.append(log_scroll)
            group.append(log_box)

            self._service_widgets[service.unit] = {
                "status": status_label,
                "refresh": refresh_button,
                "log_button": log_button,
                "log_box": log_box,
                "log_refresh": log_refresh_button,
                "log_close": log_close_button,
                "log_view": log_view,
                **action_buttons,
            }

    # ------------------------------------------------------------------ GNOME screen reader

    def _build_screen_reader_controls(self, container: Any) -> None:
        heading = Gtk.Label(label="GNOME スクリーンリーダー", xalign=0)
        heading.add_css_class("heading")
        container.append(heading)

        switch_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        container.append(switch_row)
        label = Gtk.Label(label="スクリーンリーダーを有効にする", xalign=0)
        label.set_hexpand(True)
        label.set_wrap(True)
        switch_row.append(label)
        switch = Gtk.Switch()
        switch.set_valign(Gtk.Align.CENTER)
        switch.set_sensitive(False)
        switch.connect("notify::active", self.on_screen_reader_switch)
        switch_row.append(switch)

        status_label = Gtk.Label(label="状態を確認中…", xalign=0)
        status_label.set_wrap(True)
        status_label.set_selectable(True)
        container.append(status_label)

        configure_button = Gtk.Button(label="スクリーンリーダーの設定を開く")
        configure_button.set_tooltip_text("スクリーンリーダーを有効にすると設定を開けます")
        configure_button.set_sensitive(False)
        configure_button.connect("clicked", self.on_screen_reader_configure)
        container.append(configure_button)
        self._screen_reader_widgets = {
            "switch": switch,
            "status": status_label,
            "configure": configure_button,
        }

    def _build_firefox_controls(self, container: Any) -> None:
        heading = Gtk.Label(label="Firefox", xalign=0)
        heading.add_css_class("heading")
        container.append(heading)

        open_button = Gtk.Button(label="Firefox でテストページを開く")
        open_button.set_tooltip_text(
            "speech_dispatcher/firefox-tts-test.html を Firefox で開きます"
        )
        open_button.connect("clicked", self.on_open_firefox_test_page)
        container.append(open_button)
        self._firefox_widgets = {"open": open_button}

    def _sync_screen_reader_switch(self, enabled: bool) -> None:
        switch = self._screen_reader_widgets.get("switch")
        if switch is None:
            return
        self._screen_reader_syncing = True
        try:
            switch.set_active(enabled)
        finally:
            self._screen_reader_syncing = False

    def _apply_screen_reader_state(self, enabled: bool) -> None:
        self._screen_reader_enabled = enabled
        widgets = self._screen_reader_widgets
        self._sync_screen_reader_switch(enabled)
        switch = widgets.get("switch")
        if switch is not None:
            switch.set_sensitive(not self._screen_reader_busy)
        configure = widgets.get("configure")
        if configure is not None:
            configure.set_sensitive(enabled and not self._screen_reader_busy)
            configure.set_tooltip_text(
                "GNOME のスクリーンリーダー設定 (Orca) を開きます"
                if enabled
                else "スクリーンリーダーを有効にすると設定を開けます"
            )
        status = widgets.get("status")
        if status is not None:
            status.set_text("有効" if enabled else "無効")

    def refresh_screen_reader(self) -> None:
        if self._closing or self._screen_reader_busy or not self._screen_reader_widgets:
            return
        self._screen_reader_busy = True
        widgets = self._screen_reader_widgets
        switch = widgets.get("switch")
        configure = widgets.get("configure")
        status = widgets.get("status")
        if switch is not None:
            switch.set_sensitive(False)
        if configure is not None:
            configure.set_sensitive(False)
        if status is not None:
            status.set_text("状態を確認中…")
        thread = threading.Thread(
            target=self._screen_reader_query_worker,
            name="speech-screen-reader-query",
            daemon=True,
        )
        thread.start()

    def _screen_reader_query_worker(self) -> None:
        enabled: bool | None = None
        error: str | None = None
        try:
            enabled = query_screen_reader_enabled()
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if GLib is not None and not self._closing:
            GLib.idle_add(self._screen_reader_query_done, enabled, error)

    def _screen_reader_query_done(self, enabled: bool | None, error: str | None) -> bool:
        if self._closing:
            return False
        self._screen_reader_busy = False
        if error is not None or enabled is None:
            status = self._screen_reader_widgets.get("status")
            if status is not None:
                status.set_text(f"状態取得エラー: {error}")
            self._set_status(f"GNOME スクリーンリーダーの状態取得に失敗しました: {error}")
            return False
        self._apply_screen_reader_state(enabled)
        return False

    def on_screen_reader_switch(self, switch: Any, _pspec: Any) -> None:
        if self._screen_reader_syncing or self._screen_reader_busy or self._closing:
            return
        enabled = bool(switch.get_active())
        previous = self._screen_reader_enabled
        self._screen_reader_busy = True
        widgets = self._screen_reader_widgets
        switch_widget = widgets.get("switch")
        configure = widgets.get("configure")
        status = widgets.get("status")
        if switch_widget is not None:
            switch_widget.set_sensitive(False)
        if configure is not None:
            configure.set_sensitive(False)
        if status is not None:
            status.set_text("有効化中…" if enabled else "無効化中…")
        thread = threading.Thread(
            target=self._screen_reader_set_worker,
            args=(enabled, previous),
            name="speech-screen-reader-set",
            daemon=True,
        )
        thread.start()

    def _screen_reader_set_worker(self, enabled: bool, previous: bool | None) -> None:
        error: str | None = None
        try:
            set_screen_reader_enabled(enabled)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if GLib is not None and not self._closing:
            GLib.idle_add(self._screen_reader_set_done, enabled, previous, error)

    def _screen_reader_set_done(
        self,
        enabled: bool,
        previous: bool | None,
        error: str | None,
    ) -> bool:
        if self._closing:
            return False
        self._screen_reader_busy = False
        if error is not None:
            if previous is not None:
                self._apply_screen_reader_state(previous)
            status = self._screen_reader_widgets.get("status")
            if status is not None:
                status.set_text(f"設定エラー: {error}")
            self._set_status(f"GNOME スクリーンリーダーの設定に失敗しました: {error}")
            return False
        self._apply_screen_reader_state(enabled)
        self._set_status(f"GNOME スクリーンリーダーを{'有効' if enabled else '無効'}にしました。")
        return False

    def on_screen_reader_configure(self, _button: Any) -> None:
        if self._closing or self._screen_reader_busy:
            return
        if self._screen_reader_enabled is not True:
            return
        try:
            open_screen_reader_settings()
        except Exception as exc:
            message = f"スクリーンリーダーの設定を開けませんでした: {exc}"
            status = self._screen_reader_widgets.get("status")
            if status is not None:
                status.set_text(message)
            self._set_status(message)
            return
        self._set_status("スクリーンリーダーの設定を開きました。")

    def on_open_firefox_test_page(self, _button: Any) -> None:
        if self._closing:
            return
        try:
            open_firefox_test_page()
        except Exception as exc:
            self._set_status(f"Firefox でテストページを開けませんでした: {exc}")
            return
        self._set_status("Firefox でテストページを開きました。")

    def _set_service_buttons_sensitive(self, service: ManagedService, *, enabled: bool) -> None:
        widgets = self._service_widgets.get(service.unit)
        if widgets is None:
            return
        for name in (
            "refresh",
            "start",
            "stop",
            "restart",
            "enable",
            "disable",
            "log_button",
        ):
            widget = widgets.get(name)
            if widget is not None:
                widget.set_sensitive(enabled)

    def refresh_services(self) -> None:
        for service in MANAGED_SERVICES:
            self.refresh_service(service)

    def refresh_service(self, service: ManagedService) -> None:
        self._start_service_task(service, "status")

    def on_service_action(self, service: ManagedService, action: str) -> None:
        if action not in SERVICE_ACTIONS:
            return
        self._start_service_task(service, action)

    def _start_service_task(self, service: ManagedService, action: str) -> None:
        if self._closing or service.unit in self._service_busy:
            return
        widgets = self._service_widgets.get(service.unit)
        if widgets is None:
            return
        self._service_busy.add(service.unit)
        self._set_service_buttons_sensitive(service, enabled=False)
        if action == "status":
            widgets["status"].set_text("状態を確認中…")
        elif action in AUTOSTART_ACTIONS:
            verb = "有効化" if action == "enable" else "無効化"
            widgets["status"].set_text(f"自動起動を{verb}中…")
        else:
            widgets["status"].set_text(f"{SERVICE_ACTION_LABELS[action]}を実行中…")
        thread = threading.Thread(
            target=self._service_worker,
            args=(service, action),
            name=f"speech-service-{action}-{service.unit}",
            daemon=True,
        )
        thread.start()

    def _service_worker(self, service: ManagedService, action: str) -> None:
        action_error: str | None = None
        if action != "status":
            try:
                run_service_action(action, service)
            except Exception as exc:
                action_error = str(exc)
        status: ServiceStatus | None = None
        status_error: str | None = None
        try:
            status = query_service_status(service.unit)
        except Exception as exc:
            status_error = str(exc)
        if GLib is not None and not self._closing:
            GLib.idle_add(
                self._service_task_done,
                service,
                action,
                status,
                action_error,
                status_error,
            )

    def _service_task_done(
        self,
        service: ManagedService,
        action: str,
        status: ServiceStatus | None,
        action_error: str | None,
        status_error: str | None,
    ) -> bool:
        if self._closing:
            return False
        self._service_busy.discard(service.unit)
        widgets = self._service_widgets.get(service.unit)
        if widgets is None:
            return False
        widgets["refresh"].set_sensitive(True)
        widgets["log_button"].set_sensitive(True)
        if status is not None:
            self._service_status[service.unit] = status
            widgets["status"].set_text(describe_service_status(status))
            widgets["status"].set_tooltip_text(
                f"{service.unit}: {status.load_state}/{status.active_state}/{status.sub_state}"
            )
            can_control = status.load_state not in {"not-found", "masked"}
            for name in SERVICE_ACTIONS:
                widget = widgets.get(name)
                if widget is not None:
                    widget.set_sensitive(can_control)
        else:
            widgets["status"].set_text(f"状態取得エラー: {status_error}")
            widgets["status"].set_tooltip_text(str(status_error))
            for name in SERVICE_ACTIONS:
                widget = widgets.get(name)
                if widget is not None:
                    widget.set_sensitive(False)

        if action == "status":
            if status_error:
                self._set_status(f"{service.label} の状態取得に失敗しました: {status_error}")
            return False

        if (
            getattr(self, "_server_config_restart_pending", False)
            and service.unit == IRODORI_SERVICE_UNIT
            and action == "restart"
        ):
            self._server_config_restart_pending = False
            if action_error:
                self._set_server_config_status(
                    f"保存しましたが、Irodori-TTS デーモンの再起動に失敗しました: {action_error}",
                    error=True,
                )
            else:
                message = "保存して Irodori-TTS デーモンを再起動しました。"
                if status_error:
                    message += f"（状態取得エラー: {status_error}）"
                self._set_server_config_status(message)

        action_label = SERVICE_ACTION_LABELS[action]
        if action_error:
            self._set_status(f"{service.label} の{action_label}に失敗しました: {action_error}")
            return False

        if service.unit == SPEECH_DISPATCHER_SERVICE.unit:
            if action in {"stop", "force_stop"}:
                self._cancel_connect_attempt()
                self._close_client()
                self._clear_dispatcher_state(connecting=False)
                self._set_connected(False)
                verb = "強制停止" if action == "force_stop" else "停止"
                self._set_status(f"Speech Dispatcher サービスを{verb}しました。")
            else:
                # The systemd socket listens before the daemon finishes initializing;
                # connect in the background and retry briefly instead of freezing GTK.
                self.connect_dispatcher(force=True, autospawn=False, retry_seconds=5.0)
        elif action in AUTOSTART_ACTIONS:
            verb = "有効化" if action == "enable" else "無効化"
            self._set_status(f"{service.label} の自動起動を{verb}しました。")
        else:
            self._set_status(f"{service.label} を{action_label}しました。")
        if status_error:
            self._set_status(
                f"{service.label} の状態取得に失敗しました: {status_error}", append=True
            )
        if widgets["log_box"].get_visible():
            self.refresh_service_logs(service)
        return False

    def on_service_log_toggle(self, service: ManagedService) -> None:
        widgets = self._service_widgets.get(service.unit)
        if widgets is None:
            return
        show_logs = not widgets["log_box"].get_visible()
        widgets["log_box"].set_visible(show_logs)
        widgets["log_button"].set_label("ログを隠す" if show_logs else "ログを表示")
        if show_logs:
            self.refresh_service_logs(service)
            if GLib is not None:
                GLib.idle_add(self._scroll_service_log_into_view, service)

    def _scroll_service_log_into_view(self, service: ManagedService) -> bool:
        if self._closing:
            return False
        widgets = self._service_widgets.get(service.unit)
        if widgets is None or not widgets["log_box"].get_visible():
            return False
        ok, bounds = widgets["log_box"].compute_bounds(self.service_content)
        if not ok:
            return False
        adjustment = self.service_scroll.get_vadjustment()
        target_bottom = bounds.get_y() + bounds.get_height()
        visible_bottom = adjustment.get_value() + adjustment.get_page_size()
        if target_bottom > visible_bottom:
            value = min(
                adjustment.get_upper() - adjustment.get_page_size(),
                target_bottom - adjustment.get_page_size(),
            )
            adjustment.set_value(max(0.0, value))
        return False

    def close_service_log(self, service: ManagedService) -> None:
        widgets = self._service_widgets.get(service.unit)
        if widgets is None:
            return
        widgets["log_box"].set_visible(False)
        widgets["log_button"].set_label("ログを表示")

    def refresh_service_logs(self, service: ManagedService) -> None:
        if self._closing or service.unit in self._service_log_busy:
            return
        widgets = self._service_widgets.get(service.unit)
        if widgets is None:
            return
        self._service_log_busy.add(service.unit)
        widgets["log_refresh"].set_sensitive(False)
        widgets["log_view"].get_buffer().set_text("ログを読み込んでいます…")
        thread = threading.Thread(
            target=self._service_log_worker,
            args=(service,),
            name=f"speech-service-logs-{service.unit}",
            daemon=True,
        )
        thread.start()

    def _service_log_worker(self, service: ManagedService) -> None:
        logs: str | None = None
        error: str | None = None
        try:
            logs = query_service_logs(service.unit)
        except Exception as exc:
            error = str(exc)
        if GLib is not None and not self._closing:
            GLib.idle_add(self._service_log_done, service, logs, error)

    def _service_log_done(
        self,
        service: ManagedService,
        logs: str | None,
        error: str | None,
    ) -> bool:
        if self._closing:
            return False
        self._service_log_busy.discard(service.unit)
        widgets = self._service_widgets.get(service.unit)
        if widgets is None:
            return False
        widgets["log_refresh"].set_sensitive(True)
        if error is not None:
            widgets["log_view"].get_buffer().set_text(f"ログ取得エラー: {error}")
            self._set_status(f"{service.label} のログ取得に失敗しました: {error}")
            return False
        text = (logs or "").strip("\n")
        widgets["log_view"].get_buffer().set_text(text if text else "(ログはありません)")
        return False

    def _install_shortcuts(self) -> None:
        controller = Gtk.EventControllerKey()
        controller.connect("key-pressed", self.on_key_pressed)
        self.add_controller(controller)

    def on_sidebar_toggle(self, _button: Any) -> None:
        self._set_sidebar_visible(not self._sidebar_visible)

    def _set_sidebar_visible(self, visible: bool) -> None:
        self._sidebar_visible = visible
        self.sidebar_separator.set_visible(visible)
        self.service_panel.set_visible(visible)
        icon_name, tooltip = sidebar_toggle_icon(visible)
        self.sidebar_toggle_button.set_icon_name(icon_name)
        self.sidebar_toggle_button.set_tooltip_text(tooltip)

    def _update_scale_label(self, scale: Any, value_label: Any) -> None:
        value = int(round(scale.get_value()))
        value_label.set_text(f"{value:+d}")

    def _on_scale_changed(self, scale: Any, value_label: Any) -> None:
        self._update_scale_label(scale, value_label)

    def _set_connected(self, connected: bool) -> None:
        self._connected = connected
        for button in (
            self.speak_button,
            self.pause_button,
            self.resume_button,
            self.stop_button,
            self.cancel_button,
        ):
            button.set_sensitive(connected)

    def _set_status(self, text: str, *, append: bool = False) -> None:
        if append:
            current = self.status.get_text()
            if current:
                text = f"{current}\n{text}"
        self.status.set_text(text)

    @contextlib.contextmanager
    def _suppress_dropdown_changes(self) -> Iterator[None]:
        """Temporarily ignore ``notify::selected`` while dropdown models are rebuilt."""
        previous = self._updating
        self._updating = True
        try:
            yield
        finally:
            self._updating = previous

    def _clear_dispatcher_state(self, *, connecting: bool = True) -> None:
        self.modules = []
        self.languages = []
        self.voices = []
        self._active_module = None
        self._active_language = None
        placeholder = "取得中…" if connecting else "未接続"
        with self._suppress_dropdown_changes():
            self.module_dropdown.set_model(Gtk.StringList.new([placeholder]))
            self.language_dropdown.set_model(Gtk.StringList.new([placeholder]))
            self.voice_dropdown.set_model(Gtk.StringList.new(["既定音声"]))

    def _handle_error(self, prefix: str, exc: Exception) -> None:
        message = f"{prefix}: {exc}"
        if speechd is not None and isinstance(exc, getattr(speechd, "SSIPCommunicationError", ())):
            self._close_client()
            self._set_connected(False)
            message += "\n↻ 再接続してください。"
        self._set_status(message)

    def _client(self) -> Any:
        if self.client is None:
            self._set_status("Speech Dispatcher に接続されていません。↻ 再接続してください。")
            return None
        return self.client

    # --------------------------------------------------------------- state queries

    def _selected_index(self, dropdown: Any) -> int:
        return int(dropdown.get_selected())

    def _current_module(self) -> str | None:
        index = self._selected_index(self.module_dropdown)
        if 0 <= index < len(self.modules):
            return self.modules[index]
        return None

    def _current_language(self) -> str | None:
        index = self._selected_index(self.language_dropdown)
        if 0 <= index < len(self.languages):
            return self.languages[index]
        return None

    def _selected_voice(self) -> tuple[str, str | None, str | None] | None:
        index = self._selected_index(self.voice_dropdown)
        if 0 < index <= len(self.voices):
            return self.voices[index - 1]
        return None

    def _selected_punctuation(self) -> str | None:
        index = self._selected_index(self.punctuation_dropdown)
        if 0 <= index < len(PUNCTUATION_CHOICES):
            return PUNCTUATION_CHOICES[index][1]
        return None

    # ------------------------------------------------------------------- connection

    def connect_dispatcher(
        self,
        *,
        force: bool = False,
        autospawn: Any = _USE_CONFIG_AUTOSPAWN,
        retry_seconds: float = 0.0,
    ) -> None:
        # Preserve the current selections across reconnect attempts.
        if self.preferred_module is None:
            self.preferred_module = self._current_module()
        if self.preferred_language is None:
            self.preferred_language = self._current_language()
        selected_voice = self._selected_voice()
        if self._pending_voice is None and selected_voice is not None:
            self._pending_voice = selected_voice[0]

        if speechd is None:
            self._connect_generation += 1
            self._connect_in_progress = False
            self._connect_pending = False
            self._close_client()
            self._clear_dispatcher_state(connecting=False)
            self._set_connected(False)
            self._set_status(
                "接続エラー: python3-speechd が見つかりません。\n"
                "speech-dispatcher / python3-speechd パッケージをインストールしてください。"
            )
            return

        if self._connect_in_progress and not force:
            self._connect_pending = True
            return

        self._connect_generation += 1
        generation = self._connect_generation
        self._connect_in_progress = True
        self._connect_pending = False
        self._close_client()
        self._clear_dispatcher_state()
        self._set_connected(False)
        self._set_status("Speech Dispatcher に接続しています…")
        sync_settings = not self._settings_synced
        request = {
            "speechd_module": speechd,
            "client_name": self.client_name,
            "address": self.address,
            "autospawn": (self.autospawn if autospawn is _USE_CONFIG_AUTOSPAWN else autospawn),
            "preferred_module": self.preferred_module,
            "preferred_language": self.preferred_language,
            "pending_voice": self._pending_voice,
            "load_rate": (
                sync_settings and self._cli_rate is None and "rate" not in self._saved_state
            ),
            "load_pitch": (
                sync_settings and self._cli_pitch is None and "pitch" not in self._saved_state
            ),
            "load_volume": (
                sync_settings and self._cli_volume is None and "volume" not in self._saved_state
            ),
            "load_punctuation": (
                sync_settings
                and self._cli_punctuation is None
                and "punctuation" not in self._saved_state
            ),
        }
        thread = threading.Thread(
            target=self._connect_worker,
            args=(generation, request, retry_seconds),
            name="speech-dispatcher-connect",
            daemon=True,
        )
        thread.start()

    def _connect_worker(
        self,
        generation: int,
        request: dict[str, Any],
        retry_seconds: float,
    ) -> None:
        deadline = time.monotonic() + max(0.0, retry_seconds)
        session: DispatcherSession | None = None
        error: str | None = None
        while True:
            if self._closing or generation != self._connect_generation:
                return
            try:
                session = connect_dispatcher_session(**request)
                break
            except Exception as exc:
                if self._closing or generation != self._connect_generation:
                    return
                if time.monotonic() < deadline:
                    time.sleep(0.15)
                    continue
                error = str(exc)
                break
        if self._closing or GLib is None:
            if session is not None:
                close_dispatcher_session(session)
            return
        GLib.idle_add(self._connect_done, generation, session, error)

    def _connect_done(
        self,
        generation: int,
        session: DispatcherSession | None,
        error: str | None,
    ) -> bool:
        if self._closing:
            if session is not None:
                close_dispatcher_session(session)
            return False
        if generation != self._connect_generation:
            if session is not None:
                close_dispatcher_session(session)
            return False
        self._connect_in_progress = False
        if error is not None or session is None:
            self._clear_dispatcher_state(connecting=False)
            self._set_connected(False)
            self._set_status(
                f"接続エラー: {error or '不明なエラー'}\n"
                "Speech Dispatcher が起動しているか確認してください。"
            )
        elif not session.modules:
            close_dispatcher_session(session)
            self._clear_dispatcher_state(connecting=False)
            with self._suppress_dropdown_changes():
                self.module_dropdown.set_model(Gtk.StringList.new(["モジュールなし"]))
            self._set_connected(False)
            self._set_status(
                "接続できましたが出力モジュールがありません。"
                "Speech Dispatcher のモジュール設定を確認してください。"
            )
        else:
            self._apply_dispatcher_session(session)
        if self._connect_pending and not self._closing:
            self._connect_pending = False
            self.connect_dispatcher()
        return False

    def _apply_dispatcher_session(self, session: DispatcherSession) -> None:
        self.client = session.client
        self.modules = session.modules
        self._active_module = session.selected_module
        self._active_language = session.target_language
        self.languages = session.languages
        self.voices = session.voices
        if session.initial_rate is not None:
            self.rate_scale.set_value(session.initial_rate)
            self._update_scale_label(self.rate_scale, self.rate_value)
        if session.initial_pitch is not None:
            self.pitch_scale.set_value(session.initial_pitch)
            self._update_scale_label(self.pitch_scale, self.pitch_value)
        if session.initial_volume is not None:
            self.volume_scale.set_value(session.initial_volume)
            self._update_scale_label(self.volume_scale, self.volume_value)
        with self._suppress_dropdown_changes():
            if session.initial_punctuation is not None:
                self.punctuation_dropdown.set_selected(session.initial_punctuation)
            self.module_dropdown.set_model(Gtk.StringList.new(session.modules))
            self.module_dropdown.set_selected(session.modules.index(session.selected_module))
            target_language = session.target_language or session.languages[0]
            self.language_dropdown.set_model(
                Gtk.StringList.new([language_label(code) for code in session.languages])
            )
            self.language_dropdown.set_selected(session.languages.index(target_language))
            labels, _selected = build_voice_choices(session.voices, None)
            self.voice_dropdown.set_model(Gtk.StringList.new(labels))
            self.voice_dropdown.set_selected(session.selected_voice_index)
        self._settings_synced = True
        self._set_connected(True)
        self.preferred_module = None
        self.preferred_language = None
        self._pending_voice = None
        status = f"Speech Dispatcher に接続しました（モジュール: {session.selected_module}）。"
        if session.warnings:
            status += " " + " ".join(session.warnings)
        if self._state_warning:
            status += f"\n{self._state_warning}"
        self._set_status(status)

    def _cancel_connect_attempt(self) -> None:
        if self._connect_in_progress or self._connect_pending:
            self._connect_generation += 1
            self._connect_in_progress = False
            self._connect_pending = False

    def _reload_languages_and_voices(self, preferred_language: str | None = None) -> str | None:
        client = self.client
        if client is None:
            return None

        all_voices = dedupe_voices(client.list_synthesis_voices())

        current_language: str | None = None
        if self.languages:
            current_language = self._current_language()
        if not current_language:
            try:
                current_language = client.get_language()
            except Exception:
                current_language = None

        languages, target_language = build_language_choices(
            preferred_language, current_language, all_voices
        )
        self.languages = languages
        with self._suppress_dropdown_changes():
            self.language_dropdown.set_model(
                Gtk.StringList.new([language_label(code) for code in languages])
            )
            self.language_dropdown.set_selected(languages.index(target_language))

        client.set_language(target_language)
        self.refresh_voices()
        return target_language

    def refresh_voices(self) -> None:
        client = self.client
        if client is None:
            return

        previous_selected = None
        voice = self._selected_voice()
        if voice is not None:
            previous_selected = voice[0]
        target_name = self._pending_voice or previous_selected

        language = self._current_language()
        raw_voices = (
            client.list_synthesis_voices(language) if language else client.list_synthesis_voices()
        )
        voices = dedupe_voices(raw_voices)
        self.voices = voices
        labels, selected = build_voice_choices(voices, target_name)

        with self._suppress_dropdown_changes():
            self.voice_dropdown.set_model(Gtk.StringList.new(labels))
            self.voice_dropdown.set_selected(selected)
        self._pending_voice = None

    def _close_client(self) -> None:
        if self.client is None:
            return
        client = self.client
        self.client = None
        self._active_module = None
        self._active_language = None
        try:
            client.close()
        except Exception:
            pass

    # --------------------------------------------------------------- control events

    def on_text_changed(self, buffer: Any) -> None:
        start, end = buffer.get_bounds()
        text = buffer.get_text(start, end, True)
        self.count_label.set_text(f"文字数: {len(text)}")

    def on_example_changed(self, dropdown: Any, _pspec: Any) -> None:
        index = self._selected_index(dropdown)
        if index <= 0 or index > len(self.example_paths):
            return
        path = self.example_paths[index - 1]
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            message = f"例文の読み込みに失敗しました ({path.name}): {exc}"
            print(f"speech_dispatcher/app.py: {message}", file=sys.stderr)
            self._set_status(message)
            return
        buffer = self.text_view.get_buffer()
        buffer.set_text(text)
        buffer.place_cursor(buffer.get_start_iter())
        self._set_status(f"例文を読み込みました: {path.name}")

    def on_refresh(self, _button: Any) -> None:
        self.connect_dispatcher()
        self.refresh_services()

    def on_module_changed(self, dropdown: Any, _pspec: Any) -> None:
        if self._updating or self.client is None or not self.modules:
            return
        index = self._selected_index(dropdown)
        if not 0 <= index < len(self.modules):
            return
        module = self.modules[index]
        try:
            keep_language = self._current_language()
            self.client.set_output_module(module)
            self._active_module = module
            language = self._reload_languages_and_voices(keep_language)
            self._active_language = language
            self._set_status(f"出力モジュールを {module} に変更しました。")
        except Exception as exc:
            self._handle_error("モジュール切替エラー", exc)

    def on_language_changed(self, _dropdown: Any, _pspec: Any) -> None:
        if self._updating or self.client is None:
            return
        language = self._current_language()
        if not language:
            return
        try:
            self.client.set_language(language)
            self._active_language = language
            self.refresh_voices()
            self._set_status(f"言語を {language_label(language)} に変更しました。")
        except Exception as exc:
            self._handle_error("言語切替エラー", exc)

    def _apply_speech_settings(self) -> bool:
        client = self._client()
        if client is None:
            return False
        selected_module = self._current_module()
        if selected_module and selected_module != self._active_module:
            client.set_output_module(selected_module)
            self._active_module = selected_module
        language = self._current_language()
        if language and language != self._active_language:
            client.set_language(language)
            self._active_language = language

        client.set_rate(int(round(self.rate_scale.get_value())))
        client.set_pitch(int(round(self.pitch_scale.get_value())))
        client.set_volume(int(round(self.volume_scale.get_value())))

        punctuation = self._selected_punctuation()
        if punctuation is not None:
            client.set_punctuation(punctuation)
        client.set_spelling(bool(self.spelling_check.get_active()))
        if speechd is not None:
            data_mode = (
                speechd.DataMode.SSML if self.ssml_check.get_active() else speechd.DataMode.TEXT
            )
            client.set_data_mode(data_mode)

        voice = self._selected_voice()
        client.set_synthesis_voice(voice[0] if voice is not None else "none")
        return True

    def on_speak(self, _button: Any) -> None:
        if self.client is None:
            self._set_status("Speech Dispatcher に接続されていません。")
            return
        start, end = self.text_view.get_buffer().get_bounds()
        text = self.text_view.get_buffer().get_text(start, end, True).strip()
        if not text:
            self._set_status("読み上げる文章を入力してください。")
            return
        try:
            if not self._apply_speech_settings():
                return
            result = self.client.speak(text, callback=self._on_speech_event)
            message_id = None
            if isinstance(result, tuple) and len(result) >= 3 and result[2]:
                message_id = result[2][0]
            if message_id is not None:
                self._set_status(
                    f"読み上げを Speech Dispatcher に送信しました (ID: {message_id})。"
                )
            else:
                self._set_status("読み上げを Speech Dispatcher に送信しました。")
        except Exception as exc:
            self._handle_error("読み上げエラー", exc)

    def _on_speech_event(self, event_type: str, **kwargs: Any) -> None:
        if self._closing or GLib is None:
            return
        index_mark = kwargs.get("index_mark")
        GLib.idle_add(self._apply_speech_event, event_type, index_mark)

    def _apply_speech_event(self, event_type: str, index_mark: str | None) -> bool:
        if self._closing:
            return False
        text = SPEECH_EVENT_STATUS.get(event_type, f"イベント: {event_type}")
        if event_type == "index_marks" and index_mark:
            text = f"インデックスマークに到達しました: {index_mark}"
        self._set_status(text)
        return False

    def on_pause(self, _button: Any) -> None:
        client = self._client()
        if client is None:
            return
        try:
            client.pause()
            self._set_status("一時停止を要求しました。")
        except Exception as exc:
            self._handle_error("一時停止エラー", exc)

    def on_resume(self, _button: Any) -> None:
        client = self._client()
        if client is None:
            return
        try:
            client.resume()
            self._set_status("再開を要求しました。")
        except Exception as exc:
            self._handle_error("再開エラー", exc)

    def on_stop(self, _button: Any) -> None:
        """Stop only the utterance currently playing; queued messages continue."""
        client = self._client()
        if client is None:
            return
        try:
            client.stop()
            self._set_status("現在の読み上げを停止しました。")
        except Exception as exc:
            self._handle_error("停止エラー", exc)

    def on_cancel(self, _button: Any) -> None:
        """Discard the current utterance and everything queued."""
        client = self._client()
        if client is None:
            return
        try:
            client.cancel()
            self._set_status("読み上げをすべて停止・キャンセルしました。")
        except Exception as exc:
            self._handle_error("キャンセルエラー", exc)

    def on_key_pressed(self, _controller: Any, keyval: int, _keycode: int, state: Any) -> bool:
        if Gdk is None:
            return False
        control = bool(state & Gdk.ModifierType.CONTROL_MASK)
        if control and keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter):
            self.on_speak(None)
            return True
        if control and keyval in (Gdk.KEY_r, Gdk.KEY_R):
            self.on_refresh(None)
            return True
        if keyval == Gdk.KEY_Escape:
            self.on_cancel(None)
            return True
        return False

    def _collect_reader_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "rate": clamp_ssip_value(int(round(self.rate_scale.get_value()))),
            "pitch": clamp_ssip_value(int(round(self.pitch_scale.get_value()))),
            "volume": clamp_ssip_value(int(round(self.volume_scale.get_value()))),
            "spelling": bool(self.spelling_check.get_active()),
            "ssml": bool(self.ssml_check.get_active()),
        }
        if not self._connected:
            # Keep selections loaded from disk when closing during a failed connection.
            for key in ("module", "language", "voice", "punctuation"):
                if key in self._saved_state:
                    state[key] = self._saved_state[key]
            return state
        module = self._current_module()
        if module:
            state["module"] = module
        language = self._current_language()
        if language:
            state["language"] = language
        voice = self._selected_voice()
        if voice is not None:
            state["voice"] = voice[0]
        punctuation = self._selected_punctuation()
        if punctuation is not None:
            state["punctuation"] = punctuation
        return state

    def _save_reader_state(self) -> None:
        if self._state_path is None:
            return
        try:
            save_reader_state(self._state_path, self._collect_reader_state())
        except Exception as exc:
            print(
                f"speech_dispatcher/app.py: failed to save reader settings to "
                f"{self._state_path}: {exc}",
                file=sys.stderr,
            )

    def on_close(self, _window: Any) -> bool:
        self._closing = True
        for autocomplete in self._tag_autocompletes:
            autocomplete.close()
        self._save_reader_state()
        self._close_client()
        return False


class ReaderApp(_ApplicationBase):
    def __init__(self, options: argparse.Namespace | None = None) -> None:
        super().__init__(
            application_id=APP_ID,
            flags=Gio.ApplicationFlags.DEFAULT_FLAGS if Gio is not None else 0,
        )
        self.options = options

    def do_activate(self) -> None:
        window = self.props.active_window
        if window is None:
            window = ReaderWindow(self, options=self.options)
        window.present()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GTK4 reader client for Speech Dispatcher.")
    parser.add_argument(
        "--address",
        default=None,
        help=(
            "Speech Dispatcher address (unix:/path or inet:host:port); "
            "default uses the client library."
        ),
    )
    parser.add_argument(
        "--autospawn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether to let the client library autospawn speech-dispatcher.",
    )
    parser.add_argument("--client-name", default=DEFAULT_CLIENT_NAME, help="SSIP client name.")
    parser.add_argument("--module", default=None, help="Initial output module name.")
    parser.add_argument("--language", default=None, help="Initial language code, e.g. ja.")
    parser.add_argument("--voice", default=None, help="Initial synthesis voice name.")
    parser.add_argument("--rate", type=_ssip_range, default=None, help="Initial rate (-100..100).")
    parser.add_argument(
        "--pitch", type=_ssip_range, default=None, help="Initial pitch (-100..100)."
    )
    parser.add_argument(
        "--volume", type=_ssip_range, default=None, help="Initial volume (-100..100)."
    )
    parser.add_argument("--text", default=None, help="Initial text shown in the editor.")
    parser.add_argument(
        "--punctuation",
        choices=("none", "some", "most", "all"),
        default=None,
        help="Initial punctuation mode (default: use Speech Dispatcher's current value).",
    )
    parser.add_argument(
        "--spelling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Start with spelling mode enabled.",
    )
    parser.add_argument(
        "--ssml",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Start with SSML mode enabled.",
    )
    parser.add_argument(
        "--server-config",
        type=Path,
        default=None,
        help=(
            "Irodori-TTS server config.json to edit in the sidebar "
            "(default: IRODORI_SPD_CONFIG or the XDG config path)."
        ),
    )
    state_group = parser.add_mutually_exclusive_group()
    state_group.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="JSON file for remembered reader settings (default: XDG config directory).",
    )
    state_group.add_argument(
        "--no-state",
        action="store_true",
        help="Do not load or save remembered reader settings.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if Gtk is None or Gio is None:
        print(
            "app.py requires PyGObject with GTK 4 (python3-gi / gir1.2-gtk-4.0).",
            file=sys.stderr,
        )
        return 1
    app = ReaderApp(args)
    program = sys.argv[0] if sys.argv else "speech-dispatcher-reader"
    return int(app.run([program]))


if __name__ == "__main__":
    raise SystemExit(main())
