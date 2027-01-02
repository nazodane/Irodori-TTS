"""Shared configuration, validation, and parameter mapping for Speech Dispatcher integration.

Kept free of PyTorch imports so the CLI client and unit tests stay fast.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_HF_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small"
DEFAULT_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
DEFAULT_SOCKET_NAME = "irodori-tts-spd.sock"
DEFAULT_VOICE_NAME = "default"
# Below roughly 0.85 the flow model runs out of latent frames before the sentence is
# finished, cutting off the end of the sentence. The bundled voice profiles bottom out
# near this value, so fast Speech Dispatcher rates must not scale shorter than it.
MIN_DURATION_SCALE = 0.85
MAX_DURATION_SCALE = 3.0


def default_socket_path() -> Path:
    """Return the Unix domain socket path shared by server and client."""
    override = os.environ.get("IRODORI_SPD_SOCKET")
    if override:
        return Path(override).expanduser()
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / DEFAULT_SOCKET_NAME
    return Path("/tmp") / f"irodori-tts-spd-{os.getuid()}.sock"


def default_config_path() -> Path:
    """Return the default user configuration file path."""
    override = os.environ.get("IRODORI_SPD_CONFIG")
    if override:
        return Path(override).expanduser()
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config) if xdg_config else Path.home() / ".config"
    return base / "irodori-tts-spd" / "config.json"


def _check_unknown_keys(data: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in {context}: {', '.join(unknown)}")


def _optional_str(data: dict[str, Any], key: str, context: str) -> str | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{context}.{key} must be a string or null, got {type(val).__name__}")
    return val


def _optional_int(data: dict[str, Any], key: str, context: str) -> int | None:
    val = data.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{context}.{key} must be an integer or null, got {type(val).__name__}")
    return val


def _optional_float(data: dict[str, Any], key: str, context: str) -> float | None:
    val = data.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{context}.{key} must be a number or null, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{context}.{key} must be finite, got {val!r}")
    return out


def _optional_bool(data: dict[str, Any], key: str, default: bool, context: str) -> bool:
    if key not in data:
        return default
    val = data[key]
    if not isinstance(val, bool):
        raise ValueError(f"{context}.{key} must be a boolean, got {type(val).__name__}")
    return val


@dataclass(frozen=True)
class VoiceProfile:
    """Per-voice synthesis overrides selectable from Speech Dispatcher."""

    voice_caption: str | None = None
    style_caption: str | None = None
    ref_wav: str | None = None
    text_prefix: str = ""
    text_suffix: str = ""
    duration_scale: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.voice_caption and self.ref_wav:
            raise ValueError("VoiceProfile cannot set both 'voice_caption' and 'ref_wav'.")
        if not math.isfinite(self.duration_scale) or self.duration_scale <= 0.0:
            raise ValueError(
                f"VoiceProfile.duration_scale must be positive and finite, got {self.duration_scale!r}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any], name: str) -> VoiceProfile:
        context = f"voices.{name}"
        if not isinstance(data, dict):
            raise ValueError(f"{context} must be an object, got {type(data).__name__}")
        allowed = {f.name for f in fields(cls)}
        _check_unknown_keys(data, allowed, context)
        text_prefix = _optional_str(data, "text_prefix", context)
        text_suffix = _optional_str(data, "text_suffix", context)
        duration_scale = _optional_float(data, "duration_scale", context)
        return cls(
            voice_caption=_optional_str(data, "voice_caption", context),
            style_caption=_optional_str(data, "style_caption", context),
            ref_wav=_optional_str(data, "ref_wav", context),
            text_prefix="" if text_prefix is None else text_prefix,
            text_suffix="" if text_suffix is None else text_suffix,
            duration_scale=1.0 if duration_scale is None else duration_scale,
            seed=_optional_int(data, "seed", context),
        )


def _default_voices() -> dict[str, VoiceProfile]:
    return {
        DEFAULT_VOICE_NAME: VoiceProfile(
            text_prefix="[calm, clear narration]",
        )
    }


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the persistent Irodori-TTS Speech Dispatcher daemon."""

    checkpoint: str | None = None
    hf_checkpoint: str | None = DEFAULT_HF_CHECKPOINT
    codec_repo: str = DEFAULT_CODEC_REPO
    model_device: str | None = None
    codec_device: str | None = None
    model_precision: str | None = None
    codec_precision: str | None = None
    low_vram: bool = False
    pin_memory: bool = True
    t_schedule_mode: str = "nonuniform"
    num_steps: int | None = None
    cfg_guidance_mode: str = "independent"
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 5.0
    cfg_scale_voice: float = 3.0
    cfg_scale_style: float = 5.0
    rf_cuda_graph: bool = True
    mf_cuda_graph: bool = True
    trim_tail: bool = True
    warmup: bool = True
    warmup_text: str = "こんにちは。"
    voices: dict[str, VoiceProfile] = field(default_factory=_default_voices)

    def __post_init__(self) -> None:
        if bool(self.checkpoint) == bool(self.hf_checkpoint):
            raise ValueError("Set exactly one of 'checkpoint' or 'hf_checkpoint'.")
        if not self.voices:
            raise ValueError("'voices' must define at least one voice profile.")
        if self.t_schedule_mode not in {"linear", "nonuniform", "sway"}:
            raise ValueError(
                f"Unsupported t_schedule_mode: {self.t_schedule_mode!r} "
                "(expected 'linear', 'nonuniform', or 'sway')."
            )
        if self.cfg_guidance_mode.strip().lower() not in {"independent", "alternating"}:
            raise ValueError(
                f"Unsupported cfg_guidance_mode: {self.cfg_guidance_mode!r} "
                "(expected 'independent' or 'alternating')."
            )
        for name in ("cfg_scale_text", "cfg_scale_speaker", "cfg_scale_voice", "cfg_scale_style"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
        if self.num_steps is not None and self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps!r}")

    def resolve_voice(self, name: str | None) -> tuple[str, VoiceProfile]:
        """Look up a voice profile by name, falling back to 'default' or the first voice."""
        if name and name in self.voices:
            return name, self.voices[name]
        if DEFAULT_VOICE_NAME in self.voices:
            return DEFAULT_VOICE_NAME, self.voices[DEFAULT_VOICE_NAME]
        first = next(iter(self.voices))
        return first, self.voices[first]

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, base_dir: Path | None = None) -> ServerConfig:
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be an object, got {type(data).__name__}")
        allowed = {f.name for f in fields(cls)}
        _check_unknown_keys(data, allowed, "config")

        checkpoint = _optional_str(data, "checkpoint", "config")
        if "hf_checkpoint" in data:
            hf_checkpoint = _optional_str(data, "hf_checkpoint", "config")
        elif checkpoint is not None:
            hf_checkpoint = None
        else:
            hf_checkpoint = DEFAULT_HF_CHECKPOINT

        codec_repo = _optional_str(data, "codec_repo", "config") or DEFAULT_CODEC_REPO
        t_schedule_mode = _optional_str(data, "t_schedule_mode", "config") or "nonuniform"
        cfg_guidance_mode = _optional_str(data, "cfg_guidance_mode", "config") or "independent"
        warmup_text = _optional_str(data, "warmup_text", "config")

        raw_voices = data.get("voices")
        if raw_voices is None:
            voices = _default_voices()
        else:
            if not isinstance(raw_voices, dict):
                raise ValueError(
                    f"config.voices must be an object, got {type(raw_voices).__name__}"
                )
            voices = {}
            for name, profile in raw_voices.items():
                parsed = VoiceProfile.from_dict(profile, str(name))
                if parsed.ref_wav is not None and base_dir is not None:
                    ref_path = Path(parsed.ref_wav).expanduser()
                    if not ref_path.is_absolute():
                        parsed = VoiceProfile(
                            voice_caption=parsed.voice_caption,
                            style_caption=parsed.style_caption,
                            ref_wav=str((base_dir / ref_path).resolve()),
                            text_prefix=parsed.text_prefix,
                            text_suffix=parsed.text_suffix,
                            duration_scale=parsed.duration_scale,
                            seed=parsed.seed,
                        )
                voices[str(name)] = parsed

        def _float_default(key: str, default: float) -> float:
            val = _optional_float(data, key, "config")
            return default if val is None else val

        return cls(
            checkpoint=checkpoint,
            hf_checkpoint=hf_checkpoint,
            codec_repo=codec_repo,
            model_device=_optional_str(data, "model_device", "config"),
            codec_device=_optional_str(data, "codec_device", "config"),
            model_precision=_optional_str(data, "model_precision", "config"),
            codec_precision=_optional_str(data, "codec_precision", "config"),
            low_vram=_optional_bool(data, "low_vram", False, "config"),
            pin_memory=_optional_bool(data, "pin_memory", True, "config"),
            t_schedule_mode=t_schedule_mode,
            num_steps=_optional_int(data, "num_steps", "config"),
            cfg_guidance_mode=cfg_guidance_mode,
            cfg_scale_text=_float_default("cfg_scale_text", 3.0),
            cfg_scale_speaker=_float_default("cfg_scale_speaker", 5.0),
            cfg_scale_voice=_float_default("cfg_scale_voice", 3.0),
            cfg_scale_style=_float_default("cfg_scale_style", 5.0),
            rf_cuda_graph=_optional_bool(data, "rf_cuda_graph", True, "config"),
            mf_cuda_graph=_optional_bool(data, "mf_cuda_graph", True, "config"),
            trim_tail=_optional_bool(data, "trim_tail", True, "config"),
            warmup=_optional_bool(data, "warmup", True, "config"),
            warmup_text="こんにちは。" if warmup_text is None else warmup_text,
            voices=voices,
        )

    @classmethod
    def load(cls, path: Path | str | None) -> ServerConfig:
        if path is None:
            return cls()
        cfg_path = Path(path).expanduser().resolve()
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, base_dir=cfg_path.parent)


def rate_to_duration_scale(rate: float, base_scale: float = 1.0) -> float:
    """Map Speech Dispatcher rate (-100..+100, default 0) to Irodori-TTS duration_scale.

    Positive rates speak faster (smaller duration_scale); negative rates speak slower.
    """
    clamped_rate = max(-100.0, min(100.0, float(rate)))
    scale = base_scale * (2.0 ** (-clamped_rate / 100.0))
    return max(MIN_DURATION_SCALE, min(MAX_DURATION_SCALE, scale))


def volume_to_gain(volume: float) -> float:
    """Map Speech Dispatcher volume (-100..+100, default +100) to linear gain (0.0..1.0)."""
    clamped = max(-100.0, min(100.0, float(volume)))
    return (clamped + 100.0) / 200.0


def default_precision_for_device(device: str) -> str:
    """Return the inference precision used when the config leaves it unset."""
    return "fp16" if device.startswith("cuda") else "fp32"


def apply_text_prefix(text: str, prefix: str, suffix: str = "") -> str:
    """Wrap text with a delivery tag prefix/suffix unless it already begins with a tag."""
    stripped = text.strip()
    if not stripped or (not prefix and not suffix):
        return stripped
    if stripped.startswith("[") or stripped.startswith("<"):
        return stripped
    return f"{prefix}{stripped}{suffix}"
