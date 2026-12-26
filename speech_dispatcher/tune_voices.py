#!/usr/bin/env python3
"""Generate, acoustically score, and verify Speech Dispatcher reference voice presets.

Requires optional analysis packages (``librosa``, ``matplotlib``, ``numpy``, ``soundfile``)
in addition to the repository's inference dependencies.

Examples:
  # Audit the current presets on an unseen sentence and render a spectrogram grid
  python3 speech_dispatcher/tune_voices.py --audit-only --output-dir outputs/voice_audit

  # Search 6 candidates per preset for selected voices and verify them with ref_wav
  python3 speech_dispatcher/tune_voices.py \\
    --voices default calm_male deep_male whisper_female \\
    --candidates 6 --output-dir outputs/voice_tune

  # Apply the winning WAVs directly into speech_dispatcher/voices/
  python3 speech_dispatcher/tune_voices.py --voices deep_male --candidates 8 --apply
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speech_dispatcher.config import (  # noqa: E402
    ServerConfig,
    apply_text_prefix,
    default_precision_for_device,
)

DEFAULT_VERIFY_TEXT = "本日は晴天なり。設定が正しく反映されているか、確認しています。"
DEFAULT_CONFIG = REPO_ROOT / "speech_dispatcher" / "config.example.json"
DEFAULT_VOICES_DIR = REPO_ROOT / "speech_dispatcher" / "voices"


@dataclass(frozen=True)
class PresetSpec:
    """Target acoustic and caption specification used when searching candidate ref WAVs."""

    name: str
    voice_caption: str | None
    style_caption: str
    fix_line: str
    text_prefix: str
    text_suffix: str
    duration_scale: float
    f0_target: float | None
    f0_tol: float
    e_low_max: float
    cent_min: float
    cent_max: float
    iqr_min: float
    iqr_max: float
    min_periodic: float
    f0_min: float | None = None
    f0_max: float | None = None
    whisper: bool = False


PRESET_SPECS: list[PresetSpec] = [
    PresetSpec(
        name="default",
        voice_caption="明るく澄んだ響きと透明感のある、可愛らしくて芯の通った若い女性の声。濁りのない滑らかな質感。",
        style_caption="親しみやすく魅力的な話し方。自然な笑顔が浮かぶような抑揚と、はっきりした明瞭な発音で読む。",
        fix_line="[cheerful, smiling tone]こんにちは！今日はとてもいい天気ですね。これから、よろしくお願いしますね。",
        text_prefix="[cheerful, smiling tone]",
        text_suffix="",
        duration_scale=0.98,
        f0_target=252.0,
        f0_tol=22.0,
        e_low_max=40.0,
        cent_min=1500.0,
        cent_max=2600.0,
        iqr_min=3.0,
        iqr_max=6.5,
        min_periodic=0.62,
        f0_min=215.0,
    ),
    PresetSpec(
        name="news_female",
        voice_caption="澄んで凛とした響きを持つ、中高音域の若い成人女性の声。濁りがなく滑らかでクリアな質感。",
        style_caption="知的で華やか、聞き取りやすいアナウンサー風の口調。適度な抑揚と上品な明るさを添えて明瞭に読む。",
        fix_line="[composed, smiling tone]こんにちは。本日のご案内をお届けします。これから、よろしくお願いします。",
        text_prefix="[composed, professional newsreading tone]",
        text_suffix="",
        duration_scale=0.96,
        f0_target=228.0,
        f0_tol=20.0,
        e_low_max=42.0,
        cent_min=1450.0,
        cent_max=2500.0,
        iqr_min=2.6,
        iqr_max=5.8,
        min_periodic=0.62,
    ),
    PresetSpec(
        name="calm_female",
        voice_caption="A warm mid-low pitched adult female voice with clear, gentle resonance and smooth texture.",
        style_caption="優しく包み込むような、微笑みを帯びた穏やかな語り口。綺麗な抑揚と明瞭な発音で丁寧に読む。",
        fix_line="[gentle, warm]こんにちは。ゆっくりで大丈夫ですよ。これから、よろしくお願いしますね。",
        text_prefix="[gentle, reassuring]",
        text_suffix="",
        duration_scale=1.0,
        f0_target=195.0,
        f0_tol=20.0,
        e_low_max=52.0,
        cent_min=1250.0,
        cent_max=2250.0,
        iqr_min=2.4,
        iqr_max=6.0,
        min_periodic=0.55,
    ),
    PresetSpec(
        name="cool_female",
        voice_caption="A sleek, alluring low-pitched young woman's voice with crisp, velvety, focused resonance and clear glossy texture.",
        style_caption="A cool, confident, composed delivery with subtle charm, crisp diction, and poised melodic intonation.",
        fix_line="[calm, composed]こんにちは。準備はもう整っています。これから、よろしくお願いします。",
        text_prefix="[serious, composed]",
        text_suffix="",
        duration_scale=0.99,
        f0_target=188.0,
        f0_tol=18.0,
        e_low_max=48.0,
        cent_min=1300.0,
        cent_max=2300.0,
        iqr_min=2.2,
        iqr_max=5.5,
        min_periodic=0.55,
    ),
    PresetSpec(
        name="soft_female",
        voice_caption="A sweet, translucent young female voice in a mid-high register, soft airy resonance, delicate lightly breathy glossy texture.",
        style_caption="A gentle, shy, tender soft-spoken delivery with sweet melodic inflection and clear close-mic diction.",
        fix_line="<soft>[gentle, breathy]こんにちは…今日は静かでいい天気ですね。よろしくお願いしますね。</soft>",
        text_prefix="<soft>[gentle, breathy]",
        text_suffix="</soft>",
        duration_scale=1.04,
        f0_target=235.0,
        f0_tol=28.0,
        e_low_max=52.0,
        cent_min=1250.0,
        cent_max=2400.0,
        iqr_min=2.2,
        iqr_max=6.0,
        min_periodic=0.45,
    ),
    PresetSpec(
        name="whisper_female",
        voice_caption=None,
        style_caption="A sweet, intimate, tender whispered delivery close to the microphone, silky airy breath and crystal-clear articulation.",
        fix_line="<whisper>[tender, breathy]こんにちは…今日はいい天気ですね。これから、よろしくお願いしますね。</whisper>",
        text_prefix="<whisper>[tender, breathy]",
        text_suffix="</whisper>",
        duration_scale=1.04,
        f0_target=None,
        f0_tol=0.0,
        e_low_max=15.0,
        cent_min=2200.0,
        cent_max=5200.0,
        iqr_min=0.0,
        iqr_max=10.0,
        min_periodic=0.0,
        whisper=True,
    ),
    PresetSpec(
        name="bright_female",
        voice_caption="A bright, clear young adult female voice in a mid-high register with crisp resonance and smooth texture.",
        style_caption="弾けるように明るく、親しみやすい快活な話し方。豊かな抑揚とはきはきした発音で楽しく読む。",
        fix_line="[cheerful, animated]こんにちは！今日はいい天気だね！これから、よろしくお願いします！",
        text_prefix="[cheerful, animated]",
        text_suffix="",
        duration_scale=0.94,
        f0_target=260.0,
        f0_tol=24.0,
        e_low_max=40.0,
        cent_min=1350.0,
        cent_max=2600.0,
        iqr_min=2.8,
        iqr_max=7.0,
        min_periodic=0.60,
        f0_max=318.0,
    ),
    PresetSpec(
        name="calm_male",
        voice_caption="A deep, low-pitched adult masculine voice with warm, clear, crisp studio chest resonance.",
        style_caption="優しく頼もしい、落ち着いた魅力的な語り口。心地よい抑揚と明瞭な発音で丁寧に話す。",
        fix_line="[gentle, reassuring]こんにちは。大丈夫、任せておいて。これから、よろしくな。",
        text_prefix="[gentle, reassuring]",
        text_suffix="",
        duration_scale=0.99,
        f0_target=116.0,
        f0_tol=14.0,
        e_low_max=55.0,
        cent_min=1200.0,
        cent_max=2200.0,
        iqr_min=2.4,
        iqr_max=6.0,
        min_periodic=0.30,
        f0_max=138.0,
    ),
    PresetSpec(
        name="news_male",
        voice_caption="A deep, clear low-pitched adult masculine voice with crisp, resonant studio broadcast tone.",
        style_caption="知的で精悍、品格のある落ち着いた話し方。歯切れよく明瞭な発音で読む。",
        fix_line="[serious, composed]こんにちは。準備は整っております。これよりご案内いたします。",
        text_prefix="[composed, professional newsreading tone]",
        text_suffix="",
        duration_scale=0.96,
        f0_target=114.0,
        f0_tol=14.0,
        e_low_max=52.0,
        cent_min=1250.0,
        cent_max=2250.0,
        iqr_min=2.4,
        iqr_max=5.8,
        min_periodic=0.30,
        f0_max=138.0,
    ),
    PresetSpec(
        name="deep_male",
        voice_caption="非常に低く重厚な音域を持ち、胸に響く豊かな低音と色気のある成人男性の声。クリアで滑らかな質感。",
        style_caption="落ち着きと貫禄のある魅力的な低い語り口。余裕のあるリズムと明瞭な発音で語る。",
        fix_line="[calm, composed]……こんにちは。いい風だ。これから、頼むぞ。",
        text_prefix="[solemn, measured narration]",
        text_suffix="",
        duration_scale=1.03,
        f0_target=96.0,
        f0_tol=13.0,
        e_low_max=58.0,
        cent_min=1150.0,
        cent_max=2150.0,
        iqr_min=2.2,
        iqr_max=5.5,
        min_periodic=0.20,
        f0_max=138.0,
    ),
    PresetSpec(
        name="elder_male",
        voice_caption="A dignified, charismatic older gentleman mentor voice, low warm resonance, clear crisp studio tone with gentle refined texture.",
        style_caption="A wise, warm, genial storytelling delivery with noble poise, relaxed rhythm, and crisp clear diction.",
        fix_line="[warm, reflective]ふむ、こんにちは。今日はいい日になりそうじゃな。よろしく頼むよ。",
        text_prefix="[calm, reflective narration]",
        text_suffix="",
        duration_scale=1.06,
        f0_target=122.0,
        f0_tol=18.0,
        e_low_max=58.0,
        cent_min=1100.0,
        cent_max=2050.0,
        iqr_min=2.4,
        iqr_max=6.0,
        min_periodic=0.22,
        f0_max=150.0,
    ),
    PresetSpec(
        name="bright_male",
        voice_caption="A clear, youthful adult masculine voice in a lower-mid register with bright, crisp studio resonance.",
        style_caption="爽やかで勢いのある、生き生きとした話し方。弾むような抑揚とはきはきした発音で話す。",
        fix_line="[cheerful, energetic]こんにちは！今日はすごくいい天気だな！これから、よろしくな！",
        text_prefix="[animated, conversational]",
        text_suffix="",
        duration_scale=0.94,
        f0_target=142.0,
        f0_tol=15.0,
        e_low_max=48.0,
        cent_min=1350.0,
        cent_max=2350.0,
        iqr_min=2.8,
        iqr_max=6.8,
        min_periodic=0.45,
        f0_min=120.0,
        f0_max=168.0,
    ),
    PresetSpec(
        name="boy",
        voice_caption="明るく透明感のある響きを持つ、高めの少年の声。元気で素直、澄み切ったクリアな質感。",
        style_caption="明るく前向きで、生き生きとした少年の話し方。弾むリズムとはっきりした発音で元気に話す。",
        fix_line="[cheerful, energetic]こんにちは！今日も元気いっぱいだよ！これから、よろしくね！",
        text_prefix="[cheerful, energetic]",
        text_suffix="",
        duration_scale=0.93,
        f0_target=248.0,
        f0_tol=22.0,
        e_low_max=40.0,
        cent_min=1400.0,
        cent_max=2500.0,
        iqr_min=3.0,
        iqr_max=6.8,
        min_periodic=0.58,
        f0_min=210.0,
    ),
    PresetSpec(
        name="girl",
        voice_caption="A sweet, sparkling young girl's voice with crystal-clear light resonance, adorable pure timbre, and smooth glossy texture.",
        style_caption="A joyful, adorable, lively delivery with sweet bouncy intonation and crisp clear diction.",
        fix_line="[cheerful, smiling tone]こんにちは！えへへ、今日はいいお天気だね！これから、よろしくね！",
        text_prefix="[cheerful, smiling tone]",
        text_suffix="",
        duration_scale=0.95,
        f0_target=305.0,
        f0_tol=24.0,
        e_low_max=34.0,
        cent_min=1600.0,
        cent_max=2800.0,
        iqr_min=3.5,
        iqr_max=7.5,
        min_periodic=0.65,
    ),
]


def score_candidate(spec: PresetSpec, metrics: dict[str, float]) -> float:
    """Score measured acoustic metrics against ``spec`` (higher is better)."""
    import math

    score = 0.0
    if metrics["dur"] < 2.8 or metrics["dur"] > 9.5:
        score -= 4.0

    if spec.whisper:
        score -= metrics["periodic"] * 0.22
        score += min(metrics["e_pres"] + metrics["e_hf"], 80.0) * 0.20
        score += min(metrics["e_air"], 5.0) * 0.5
        if metrics["e_low"] > spec.e_low_max:
            score -= (metrics["e_low"] - spec.e_low_max) * 0.28
        if metrics["cent"] < spec.cent_min:
            score -= (spec.cent_min - metrics["cent"]) / 200.0
        elif metrics["cent"] > spec.cent_max:
            score -= (metrics["cent"] - spec.cent_max) / 450.0
        return round(score, 2)

    assert spec.f0_target is not None
    f0 = (
        metrics["cep_f0"]
        if metrics["periodic"] >= 20.0 and metrics["cep_f0"] > 0
        else metrics["yin_f0"]
    )
    if f0 <= 0:
        score -= 20.0
    else:
        st_err = abs(12.0 * math.log2(f0 / spec.f0_target))
        tol_st = 12.0 * math.log2((spec.f0_target + spec.f0_tol) / spec.f0_target)
        score -= (st_err / max(tol_st, 0.5)) ** 1.5 * 3.2

    # Hard guardrails against octave jumps / wrong-gender candidates.
    yin_f0 = metrics["yin_f0"]
    if spec.f0_min is not None and yin_f0 < spec.f0_min:
        score -= (spec.f0_min - yin_f0) * 0.4
    if spec.f0_max is not None and yin_f0 > spec.f0_max:
        score -= (yin_f0 - spec.f0_max) * 0.4

    if metrics["e_low"] > spec.e_low_max:
        score -= (metrics["e_low"] - spec.e_low_max) * 0.25
    score += min(metrics["e_pres"], 30.0) * 0.20
    score += min(metrics["e_hf"], 10.0) * 0.25
    score += min(metrics["e_air"], 1.5) * 0.6

    if metrics["cent"] < spec.cent_min:
        score -= (spec.cent_min - metrics["cent"]) / 130.0
    elif metrics["cent"] > spec.cent_max:
        score -= (metrics["cent"] - spec.cent_max) / 220.0

    if metrics["iqr_st"] < spec.iqr_min:
        score -= (spec.iqr_min - metrics["iqr_st"]) * 1.4
    elif metrics["iqr_st"] > spec.iqr_max:
        score -= (metrics["iqr_st"] - spec.iqr_max) * 0.8
    else:
        score += 1.0

    if metrics["periodic"] < spec.min_periodic * 100.0:
        score -= (spec.min_periodic * 100.0 - metrics["periodic"]) * 0.11
    else:
        score += min((metrics["periodic"] - spec.min_periodic * 100.0) * 0.05, 1.8)

    return round(score, 2)


def measure_audio(wav: Any, sr: int) -> dict[str, float]:
    """Compute F0 (YIN and cepstrum), intonation spread, periodicity, and spectral energy bands."""
    import librosa
    import numpy as np

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    dur = len(wav) / sr
    hop = 480
    frame_len = 2048
    rms = librosa.feature.rms(y=wav, frame_length=frame_len, hop_length=hop)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-8), ref=1.0)
    active = rms_db > max(float(np.max(rms_db)) - 28.0, -55.0)
    if not np.any(active):
        active = np.ones_like(rms_db, dtype=bool)

    cent = librosa.feature.spectral_centroid(y=wav, sr=sr, n_fft=frame_len, hop_length=hop)[0]
    roll = librosa.feature.spectral_rolloff(
        y=wav, sr=sr, n_fft=frame_len, hop_length=hop, roll_percent=0.85
    )[0]

    # Downsample to 16 kHz for stable, fast pitch tracking.
    wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    rms16 = librosa.feature.rms(y=wav16, frame_length=1024, hop_length=160)[0]
    active16 = rms16 > max(float(np.max(rms16)) * 0.12, 1e-4)
    yin = librosa.yin(wav16, fmin=50, fmax=550, sr=16000, frame_length=1024, hop_length=160)

    n = min(len(active16), len(yin))
    spec = np.abs(librosa.stft(wav16, n_fft=2048, hop_length=160))[:, :n]
    cep = np.fft.irfft(np.log(spec + 1e-8), axis=0)
    q_min, q_max = int(16000 / 480), int(16000 / 55)
    cep_band = cep[q_min:q_max, active16[:n]] if np.any(active16[:n]) else cep[q_min:q_max]
    peaks = np.argmax(cep_band, axis=0) + q_min
    peak_vals = np.max(cep_band, axis=0)
    good = peak_vals > 0.15
    periodic = float(np.mean(good))
    cep_f0 = float(np.median(16000.0 / peaks[good])) if np.any(good) else 0.0

    yin_a = yin[:n][active16[:n]] if np.any(active16[:n]) else yin[:n]
    yin_f0 = float(np.median(yin_a)) if len(yin_a) else 0.0
    yin_iqr = (
        float(12.0 * np.log2(np.percentile(yin_a, 75) / max(1.0, np.percentile(yin_a, 25))))
        if len(yin_a) >= 4
        else 0.0
    )

    stft_pow = np.abs(librosa.stft(wav, n_fft=frame_len, hop_length=hop)) ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=frame_len)
    tot = float(np.sum(stft_pow)) + 1e-12
    e_low = 100.0 * float(np.sum(stft_pow[fr < 500])) / tot
    e_mid = 100.0 * float(np.sum(stft_pow[(fr >= 500) & (fr < 1500)])) / tot
    e_pres = 100.0 * float(np.sum(stft_pow[(fr >= 1500) & (fr < 3500)])) / tot
    e_hf = 100.0 * float(np.sum(stft_pow[(fr >= 3500) & (fr < 8000)])) / tot
    e_air = 100.0 * float(np.sum(stft_pow[fr >= 8000])) / tot

    return {
        "dur": round(dur, 2),
        "yin_f0": round(yin_f0, 1),
        "cep_f0": round(cep_f0, 1),
        "iqr_st": round(yin_iqr, 2),
        "periodic": round(periodic * 100.0, 1),
        "cent": round(float(np.median(cent[active])), 0),
        "roll": round(float(np.median(roll[active])), 0),
        "e_low": round(e_low, 1),
        "e_mid": round(e_mid, 1),
        "e_pres": round(e_pres, 1),
        "e_hf": round(e_hf, 1),
        "e_air": round(e_air, 2),
        "rms_db": round(float(np.median(rms_db[active])), 1),
    }


def save_spectrogram_grid(items: list[tuple[str, Path, dict[str, float]]], out_png: Path) -> None:
    """Save a 2-column mel-spectrogram grid annotated with each preset's acoustic metrics."""
    import librosa
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import soundfile as sf

    cols = 2
    rows = max(1, (len(items) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.5 * rows), squeeze=False)
    for idx, (name, wav_path, m) in enumerate(items):
        ax = axes[idx // cols][idx % cols]
        wav, sr = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        mel = librosa.feature.melspectrogram(
            y=wav, sr=sr, n_fft=2048, hop_length=480, n_mels=80, fmax=12000
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        ax.imshow(
            mel_db,
            origin="lower",
            aspect="auto",
            extent=[0, len(wav) / sr, 0, 80],
            vmin=-75,
            vmax=0,
            cmap="magma",
        )
        ax.set_yticks([])
        ax.set_title(
            f"{name} | F0={m['yin_f0']:.0f}/{m['cep_f0']:.0f}Hz iqr={m['iqr_st']:.1f}st "
            f"| p={m['periodic']:.0f}% | c={m['cent']:.0f}Hz "
            f"| low={m['e_low']:.0f}% pres={m['e_pres']:.0f}% hf={m['e_hf']:.0f}% | {m['dur']:.2f}s",
            fontsize=8.5,
        )
    for idx in range(len(items), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def _format_metrics(m: dict[str, float]) -> str:
    return (
        f"F0={m['yin_f0']:5.1f}/{m['cep_f0']:5.1f} iqr={m['iqr_st']:4.2f}st "
        f"p={m['periodic']:4.1f}% c={m['cent']:4.0f} "
        f"low={m['e_low']:4.1f}% pres={m['e_pres']:4.1f}% hf={m['e_hf']:4.1f}% "
        f"rms={m['rms_db']:+5.1f}dB dur={m['dur']:.2f}s"
    )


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
        description="Search, acoustically score, and verify Speech Dispatcher voice presets."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "voice_tune",
    )
    parser.add_argument("--voices", nargs="*", default=None, help="Subset of preset names.")
    parser.add_argument("--candidates", type=int, default=6, help="Candidates per preset.")
    parser.add_argument("--base-seed", type=int, default=12000)
    parser.add_argument("--verify-seed", type=int, default=777)
    parser.add_argument("--verify-text", default=DEFAULT_VERIFY_TEXT)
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
            help=f"Override config {field_name} during candidate search and verification.",
        )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Print available preset names and style captions, then exit without loading a model.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Skip candidate search; synthesize and analyze the configured presets directly.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help=f"Copy winning reference WAVs into {DEFAULT_VOICES_DIR}.",
    )
    parser.add_argument("--no-grid", action="store_true", help="Skip saving spectrogram PNG.")
    return parser


def select_voice_names(args: argparse.Namespace, cfg: ServerConfig) -> list[str]:
    """Return unique selected voice names, defaulting to applicable presets."""
    if args.voices:
        selected = list(dict.fromkeys(args.voices))
    elif args.audit_only:
        selected = list(cfg.voices.keys())
    else:
        spec_names = {spec.name for spec in PRESET_SPECS}
        selected = [name for name in cfg.voices if name in spec_names]
    if not selected:
        raise ValueError("No voice presets selected.")
    return selected


def _request_runtime_kwargs(cfg: ServerConfig) -> dict[str, Any]:
    return {
        "t_schedule_mode": cfg.t_schedule_mode,
        "num_steps": cfg.num_steps,
        "cfg_guidance_mode": cfg.cfg_guidance_mode,
        "rf_cuda_graph": cfg.rf_cuda_graph,
        "mf_cuda_graph": cfg.mf_cuda_graph,
        "trim_tail": cfg.trim_tail,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.candidates <= 0:
        raise ValueError(f"--candidates must be positive, got {args.candidates}")
    if args.audit_only and args.apply:
        raise ValueError("--apply cannot be combined with --audit-only.")
    if not args.verify_text.strip():
        raise ValueError("--verify-text must not be empty.")
    if args.list_presets:
        if args.audit_only or args.apply or args.voices is not None:
            raise ValueError(
                "--list-presets cannot be combined with --audit-only, --apply, or --voices."
            )
        for spec in PRESET_SPECS:
            print(f"{spec.name}: {spec.style_caption}")
        return 0

    cfg = ServerConfig.load(args.config)
    spec_by_name = {spec.name: spec for spec in PRESET_SPECS}
    selected = select_voice_names(args, cfg)
    if args.audit_only:
        unknown = [name for name in selected if name not in cfg.voices]
        if unknown:
            raise ValueError(f"Unknown voice profile(s) in config: {', '.join(unknown)}")
    else:
        unknown = [name for name in selected if name not in spec_by_name]
        if unknown:
            raise ValueError(f"Unknown preset spec(s): {', '.join(unknown)}")

    scale_text = cfg.cfg_scale_text if args.cfg_scale_text is None else args.cfg_scale_text
    scale_speaker = (
        cfg.cfg_scale_speaker if args.cfg_scale_speaker is None else args.cfg_scale_speaker
    )
    scale_voice = cfg.cfg_scale_voice if args.cfg_scale_voice is None else args.cfg_scale_voice
    scale_style = cfg.cfg_scale_style if args.cfg_scale_style is None else args.cfg_scale_style
    runtime_kwargs = _request_runtime_kwargs(cfg)

    import numpy as np
    import soundfile as sf

    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        SamplingRequest,
        default_runtime_device,
        download_hf_checkpoint,
    )

    if cfg.checkpoint is not None:
        ckpt_file = Path(cfg.checkpoint).expanduser().resolve()
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")
        ckpt = str(ckpt_file)
    else:
        assert cfg.hf_checkpoint is not None
        ckpt = str(download_hf_checkpoint(cfg.hf_checkpoint))
    model_device = cfg.model_device or default_runtime_device()
    codec_device = cfg.codec_device or model_device
    default_precision = default_precision_for_device(model_device)
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=ckpt,
            model_device=model_device,
            codec_device=codec_device,
            codec_repo=cfg.codec_repo,
            model_precision=cfg.model_precision or default_precision,
            codec_precision=cfg.codec_precision or default_precision,
            low_vram=cfg.low_vram,
            pin_memory=cfg.pin_memory,
        )
    )

    out_dir = args.output_dir.expanduser()
    refs_dir = out_dir / "refs"
    verify_dir = out_dir / "verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    if not args.audit_only:
        refs_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, Any]] = {}
    verify_grid: list[tuple[str, Path, dict[str, float]]] = []

    if not args.audit_only:
        print(f"=== CANDIDATE SEARCH ({args.candidates} candidates/preset) ===", flush=True)
        for idx, name in enumerate(selected):
            if name not in spec_by_name:
                raise ValueError(f"Unknown preset spec for candidate search: {name!r}")
            spec = spec_by_name[name]
            base_seed = args.base_seed + idx * 53
            req = SamplingRequest(
                text=spec.fix_line,
                voice_caption=spec.voice_caption,
                style_caption=spec.style_caption,
                num_candidates=args.candidates,
                seed=base_seed,
                cfg_scale_text=scale_text,
                cfg_scale_speaker=scale_speaker,
                cfg_scale_voice=scale_voice,
                cfg_scale_style=scale_style,
                cfg_scale_tag=5.0,
                cfg_min_t_voice=0.5 if spec.voice_caption else 0.7,
                **runtime_kwargs,
            )
            t0 = time.monotonic()
            res = runtime.synthesize(req, log_fn=None)
            dt = time.monotonic() - t0

            best_i, best_sc, best_m = -1, -1e9, {}
            for i, audio in enumerate(res.audios):
                wav_np = audio.detach().cpu().float().squeeze(0).numpy()
                metrics = measure_audio(wav_np, res.sample_rate)
                sc = score_candidate(spec, metrics)
                if sc > best_sc:
                    best_i, best_sc, best_m = i, sc, metrics

            best_wav = res.audios[best_i].detach().cpu().float().squeeze(0).numpy()
            rms = float(np.sqrt(np.mean(best_wav**2) + 1e-12))
            target_rms = 10 ** (-21.0 / 20.0) if spec.whisper else 10 ** (-17.5 / 20.0)
            gain = min(target_rms / rms, 0.98 / max(float(np.max(np.abs(best_wav))), 1e-6))
            ref_path = refs_dir / f"{name}.wav"
            sf.write(ref_path, np.clip(best_wav * gain, -1.0, 1.0), res.sample_rate)

            summary[name] = {
                "picked_seed": base_seed + best_i * 100000,
                "score": best_sc,
                "ref_metrics": best_m,
            }
            print(
                f"[{name:14s}] #{best_i} sc={best_sc:+5.2f} ({dt:4.1f}s) | {_format_metrics(best_m)}",
                flush=True,
            )

            if args.apply:
                DEFAULT_VOICES_DIR.mkdir(parents=True, exist_ok=True)
                dest = DEFAULT_VOICES_DIR / f"{name}.wav"
                shutil.copy2(ref_path, dest)
                print(f"Copied {dest}", flush=True)

    print("\n=== VERIFY ON UNSEEN SENTENCE ===", flush=True)
    for name in selected:
        if args.audit_only:
            profile = cfg.voices[name]
            v_text = apply_text_prefix(args.verify_text, profile.text_prefix, profile.text_suffix)
            vreq = SamplingRequest(
                text=v_text,
                voice_caption=profile.voice_caption,
                style_caption=profile.style_caption,
                ref_wav=profile.ref_wav,
                duration_scale=profile.duration_scale,
                seed=args.verify_seed if profile.seed is None else profile.seed,
                cfg_scale_text=scale_text,
                cfg_scale_speaker=scale_speaker,
                cfg_scale_voice=scale_voice,
                cfg_scale_style=scale_style,
                cfg_scale_tag=5.5,
                **runtime_kwargs,
            )
        else:
            spec = spec_by_name[name]
            v_text = apply_text_prefix(args.verify_text, spec.text_prefix, spec.text_suffix)
            vreq = SamplingRequest(
                text=v_text,
                ref_wav=str(refs_dir / f"{name}.wav"),
                style_caption=spec.style_caption,
                duration_scale=spec.duration_scale,
                seed=args.verify_seed,
                cfg_scale_text=scale_text,
                cfg_scale_speaker=scale_speaker,
                cfg_scale_voice=scale_voice,
                cfg_scale_style=scale_style,
                cfg_scale_tag=5.5,
                **runtime_kwargs,
            )

        vres = runtime.synthesize(vreq, log_fn=None)
        wav_np = vres.audio.detach().cpu().float().squeeze(0).numpy()
        vp = verify_dir / f"{name}.wav"
        sf.write(vp, wav_np, vres.sample_rate)
        vm = measure_audio(wav_np, vres.sample_rate)
        verify_grid.append((name, vp, vm))
        summary.setdefault(name, {})["verify_metrics"] = vm
        print(f"[{name:14s}] VER | {_format_metrics(vm)}", flush=True)

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not args.no_grid and verify_grid:
        grid_path = out_dir / "verify_grid.png"
        save_spectrogram_grid(verify_grid, grid_path)
        print(f"Saved spectrogram grid: {grid_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
