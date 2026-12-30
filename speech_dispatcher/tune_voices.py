#!/usr/bin/env python3
"""Generate, acoustically score, and verify Speech Dispatcher reference voice presets.

Requires optional analysis packages (``librosa``, ``matplotlib``, ``numpy``, ``soundfile``)
in addition to the repository's inference dependencies. Generated audio is low-pass
filtered and super-resolved with the AudioSR checkout at
``speech_dispatcher/KG.versatile_audio_super_resolution`` before acoustic scoring and
verification.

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

from speech_dispatcher.aadd_diagnostics import diagnose_audio_aadd  # noqa: E402
from speech_dispatcher.config import (  # noqa: E402
    ServerConfig,
    apply_text_prefix,
    default_precision_for_device,
)

DEFAULT_VERIFY_TEXT = "本日は晴天なり。設定が正しく反映されているか、確認しています。"
DEFAULT_CONFIG = REPO_ROOT / "speech_dispatcher" / "config.example.json"
DEFAULT_VOICES_DIR = REPO_ROOT / "speech_dispatcher" / "voices"
AUDIOSR_REPO_DIR = Path(__file__).resolve().parent / "KG.versatile_audio_super_resolution"
AUDIOSR_SAMPLE_RATE = 48000
AUDIOSR_MODEL_NAMES = ("basic", "speech")
AUDIOSR_SAMPLERS = ("ddim", "dpmpp2m", "ddpm")
DEFAULT_AUDIOSR_MODEL = "speech"
DEFAULT_AUDIOSR_DEVICE = "auto"
DEFAULT_AUDIOSR_STEPS = 50
DEFAULT_AUDIOSR_SAMPLER = "ddim"
DEFAULT_AUDIOSR_GUIDANCE_SCALE = 3.5
DEFAULT_AUDIOSR_SEED = 42
# Irodori-TTS outputs 24 kHz audio, so its bandwidth ends at 12 kHz. A clean
# low-pass there matches AudioSR's low-pass training condition and removes
# unfamiliar high-frequency cutoff holes before AudioSR estimates its cutoff.
DEFAULT_AUDIOSR_LOWPASS_HZ = 12000.0
# AudioSR's generated band can overshoot by 10-28 dB (harsh high end and hiss
# in pauses), and the checkout ships a learned envelope calibration that
# tempers it. Keep it opt-in because calibration also changes the voice's
# character; the uncalibrated output is the default.
DEFAULT_AUDIOSR_CALIBRATION = "off"
AUDIOSR_CALIBRATION_BUNDLED = "bundled"
AUDIOSR_CALIBRATION_OFF = "off"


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


def artifact_penalty(metrics: dict[str, float]) -> float:
    """Penalize clicks/pops and metallic or buzzy artifacts (higher is worse).

    The thresholds leave natural speech and whispers unpenalized. Click events are
    isolated high-frequency impulses; spectral flatness catches noise-like buzz or
    quantization, while high-band concentration and stability catch ringing or
    metallic resonances that do not move like natural formants.
    """
    penalty = 0.0
    click_rate = max(0.0, float(metrics["click_rate"]))
    if click_rate > 0.0:
        penalty += min(click_rate * 15.0, 30.0)

    flatness = max(0.0, float(metrics["spectral_flatness"]))
    if flatness > 0.04:
        penalty += min((flatness - 0.04) * 120.0, 24.0)

    concentration = max(0.0, float(metrics["hf_concentration"]))
    if concentration > 0.88:
        penalty += min((concentration - 0.88) * 90.0, 18.0)

    stability = max(0.0, float(metrics["hf_stability"]))
    if stability > 0.88:
        penalty += min((stability - 0.88) * 50.0, 12.0)
    return round(penalty, 2)


def muffle_penalty(metrics: dict[str, float]) -> float:
    """Penalize a dull or boxy cheap-microphone sound (higher is worse).

    ``presence_db`` compares the 2.5-8 kHz clarity band with the 100-600 Hz
    low-mid band in active frames. ``hf_presence_db`` compares 3.5-8 kHz with
    1.5-3.5 kHz using per-frame medians: a voice with a strong narrow mid
    resonance and little energy above it sounds hollow or nasal even when a
    few sibilant bursts make its total high-frequency energy look healthy.
    """
    penalty = 0.0
    presence_db = float(metrics["presence_db"])
    if presence_db < -20.0:
        penalty += min((-20.0 - presence_db) * 2.0, 24.0)
    hf_presence_db = float(metrics["hf_presence_db"])
    if hf_presence_db < -16.0:
        penalty += min((-16.0 - hf_presence_db) * 2.5, 24.0)
    return round(penalty, 2)


def score_candidate(spec: PresetSpec, metrics: dict[str, float]) -> float:
    """Score measured acoustic metrics against ``spec`` (higher is better)."""
    import math

    score = -artifact_penalty(metrics) - muffle_penalty(metrics)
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


def _measure_click_rate(wav: Any, sr: int) -> float:
    """Return isolated high-frequency transient events per second (pops and clicks)."""
    import numpy as np
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import butter, sosfiltfilt

    if wav.size < 64:
        return 0.0
    # AudioSR output has little speech energy above 12 kHz; an isolated impulse there is
    # a click. At lower sample rates keep the cutoff below Nyquist.
    cutoff = min(12000.0, float(sr) * 0.3)
    sos = butter(4, cutoff / (float(sr) / 2.0), btype="highpass", output="sos")
    high = sosfiltfilt(sos, wav).astype(np.float32)
    abs_high = np.abs(high)
    local_window = max(1, int(round(sr * 0.010)))
    local_rms = np.sqrt(uniform_filter1d(high * high, size=local_window, mode="nearest") + 1e-12)
    global_rms = float(np.sqrt(np.mean(wav * wav)) + 1e-12)
    radius = max(1, int(round(sr * 0.005)))
    local_peak = maximum_filter1d(abs_high, size=2 * radius + 1, mode="nearest")
    peaks = (abs_high >= local_peak) & (abs_high > 8.0 * local_rms) & (abs_high > 0.02 * global_rms)
    indices = np.flatnonzero(peaks)
    events = 0
    last = -(10**9)
    gap = max(1, int(round(sr * 0.005)))
    for index in indices:
        if index - last > gap:
            events += 1
        last = index
    return float(events) / (len(wav) / float(sr))


def measure_audio(wav: Any, sr: int) -> dict[str, float]:
    """Compute acoustic quality metrics: pitch, spectrum, and artifact indicators."""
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

    # Flatness catches noise-like buzz and quantization. Restrict it to the speech band
    # and active frames so silence does not dominate.
    active_stft = active[: stft_pow.shape[1]]
    if not np.any(active_stft):
        active_stft = np.ones(stft_pow.shape[1], dtype=bool)
    flat_mask = (fr >= 100.0) & (fr < min(12000.0, sr / 2.0))
    flat_band = stft_pow[flat_mask][:, active_stft]
    flat_gm = np.exp(np.mean(np.log(flat_band + 1e-12), axis=0))
    flat_am = np.mean(flat_band, axis=0) + 1e-12
    spectral_flatness = float(np.median(flat_gm / flat_am)) if flat_band.size else 0.0

    # Metallic ring: narrow spectral lines in 2-8 kHz that stay at the same frequencies
    # across frames. Natural speech formants move, so its concentration/stability is lower.
    hf_mask = (fr >= 2000.0) & (fr < min(8000.0, sr / 2.0))
    hf_band = stft_pow[hf_mask]
    if hf_band.size:
        hf_total = np.sum(hf_band, axis=0) + 1e-12
        top_count = max(1, hf_band.shape[0] // 20)
        hf_top = np.sort(hf_band, axis=0)[-top_count:].sum(axis=0) / hf_total
        hf_concentration = float(np.median(hf_top[active_stft]))
        hf_norm = hf_band / (np.sqrt(np.sum(hf_band * hf_band, axis=0, keepdims=True)) + 1e-12)
        adjacent_active = active_stft[1:] & active_stft[:-1]
        similarities = np.sum(hf_norm[:, 1:] * hf_norm[:, :-1], axis=0)
        hf_stability = (
            float(np.median(similarities[adjacent_active])) if np.any(adjacent_active) else 0.0
        )
    else:
        hf_concentration = 0.0
        hf_stability = 0.0

    # Cheap-microphone muffling comes from a strong high-frequency rolloff
    # and/or excessive low-mid energy. Compare the clarity band with the
    # low-mid band in active frames so pitch and loudness do not dominate.
    lowmid_mask = (fr >= 100.0) & (fr < 600.0)
    presence_mask = (fr >= 2500.0) & (fr < min(8000.0, sr / 2.0))
    if np.any(lowmid_mask) and np.any(presence_mask):
        lowmid_energy = np.sum(stft_pow[lowmid_mask][:, active_stft], axis=0) + 1e-12
        presence_energy = np.sum(stft_pow[presence_mask][:, active_stft], axis=0) + 1e-12
        presence_db = float(np.median(10.0 * np.log10(presence_energy / lowmid_energy)))
    else:
        presence_db = 0.0

    # A hollow or nasal boxy timbre concentrates energy in the 1.5-3.5 kHz
    # presence band and starves the 3.5-8 kHz detail band. Use a per-frame
    # median so momentary sibilants cannot hide the dull body of the voice.
    upper_presence_mask = (fr >= 1500.0) & (fr < 3500.0)
    high_detail_mask = (fr >= 3500.0) & (fr < min(8000.0, sr / 2.0))
    if np.any(upper_presence_mask) and np.any(high_detail_mask):
        upper_presence_energy = (
            np.sum(stft_pow[upper_presence_mask][:, active_stft], axis=0) + 1e-12
        )
        high_detail_energy = np.sum(stft_pow[high_detail_mask][:, active_stft], axis=0) + 1e-12
        hf_presence_db = float(
            np.median(10.0 * np.log10(high_detail_energy / upper_presence_energy))
        )
    else:
        hf_presence_db = 0.0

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
        "click_rate": round(_measure_click_rate(wav, sr), 2),
        "spectral_flatness": round(spectral_flatness, 4),
        "hf_concentration": round(hf_concentration, 3),
        "hf_stability": round(hf_stability, 3),
        "presence_db": round(presence_db, 1),
        "hf_presence_db": round(hf_presence_db, 1),
    }


def _validate_audiosr_repo(repo_dir: Path | str | None = None) -> Path:
    """Return the local AudioSR checkout path after verifying its package exists."""
    repo = Path(AUDIOSR_REPO_DIR if repo_dir is None else repo_dir).expanduser().resolve()
    if not (repo / "audiosr" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"AudioSR repository not found at {repo}; expected the audiosr/ package "
            "from KG.versatile_audio_super_resolution"
        )
    return repo


def _import_audiosr() -> Any:
    """Import the audiosr package from the local checkout and verify its origin."""
    repo = _validate_audiosr_repo()
    repo_str = str(repo)
    if sys.path[:1] != [repo_str]:
        while repo_str in sys.path:
            sys.path.remove(repo_str)
        sys.path.insert(0, repo_str)
    import audiosr

    module_file = getattr(audiosr, "__file__", None)
    if module_file is None or Path(module_file).resolve().parent != repo / "audiosr":
        raise RuntimeError(
            f"Imported audiosr from {module_file!r}, expected the checkout at {repo / 'audiosr'}"
        )
    return audiosr


def _load_audiosr_components() -> tuple[Any, Any]:
    """Import build_model and super_resolution_batch from the local AudioSR checkout."""
    _import_audiosr()
    from audiosr import build_model, super_resolution_batch

    return build_model, super_resolution_batch


def _load_audiosr_calibration(calibration: str) -> tuple[Any, Any]:
    """Return the AudioSR calibration module and loaded envelope predictor."""
    if calibration == AUDIOSR_CALIBRATION_OFF:
        raise ValueError("calibration is disabled; do not load it")
    _import_audiosr()
    from audiosr import calibration as calibration_module

    path = (
        calibration_module.bundled_calibration_path()
        if calibration == AUDIOSR_CALIBRATION_BUNDLED
        else calibration
    )
    if not Path(path).is_file():
        raise FileNotFoundError(f"AudioSR calibration file not found: {path}")
    return calibration_module, calibration_module.load_calibration(path)


def _apply_audiosr_calibration(
    calibration_module: Any,
    calibration_model: Any,
    restored: Any,
    source: Any,
) -> Any:
    """Temper AudioSR's generated band with the learned envelope calibration."""
    import numpy as np
    import torch

    source_array = np.asarray(source, dtype=np.float32)
    if source_array.shape != restored.shape:
        raise RuntimeError(
            f"Calibration source shape {source_array.shape} does not match "
            f"AudioSR output shape {restored.shape}"
        )
    if not np.all(np.isfinite(source_array)):
        raise RuntimeError("Calibration source contains non-finite samples")
    with torch.no_grad():
        calibrated = calibration_module.apply_calibration(
            torch.from_numpy(np.ascontiguousarray(restored)).unsqueeze(0),
            torch.from_numpy(np.ascontiguousarray(source_array)).unsqueeze(0),
            calibration_model,
        )
    output = calibrated.squeeze(0).to(dtype=torch.float32).cpu().numpy()
    if output.shape != restored.shape:
        raise RuntimeError(
            f"AudioSR calibration changed audio shape from {restored.shape} to {output.shape}"
        )
    if not np.all(np.isfinite(output)):
        raise RuntimeError("AudioSR calibration produced non-finite samples")
    return output


def _resolve_audiosr_device(device: str) -> Any:
    """Resolve AudioSR's device string the same way its build_model does."""
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _lowpass_audio(audio: Any, sample_rate: int, cutoff_hz: float) -> Any:
    """Apply a zero-phase low-pass so AudioSR sees a clean low-pass cutoff.

    AudioSR is trained on low-pass filtered audio and can leave holes near
    unfamiliar cutoffs such as codec artifacts. Filtering after resampling to
    48 kHz gives it the cutoff pattern it expects before feature extraction.
    """
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    sos = butter(8, cutoff_hz, btype="low", fs=sample_rate, output="sos")
    # Keep sosfiltfilt usable for the tiny waveforms in unit tests as well as real audio.
    padlen = min(audio.size - 1, 3 * (2 * len(sos) + 1))
    filtered = np.asarray(sosfiltfilt(sos, audio, padlen=padlen), dtype=np.float32)
    if filtered.shape != audio.shape:
        raise RuntimeError(
            f"Low-pass filter changed audio shape from {audio.shape} to {filtered.shape}"
        )
    if not np.all(np.isfinite(filtered)):
        raise RuntimeError("Low-pass filter produced non-finite samples")
    return filtered


def _release_device_cache(device: Any) -> None:
    """Return allocator-cached memory for ``device`` after weights move to RAM."""
    import torch

    if device.type == "cuda":
        if device.index is None:
            torch.cuda.empty_cache()
        else:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    elif device.type == "mps":
        mps = getattr(torch, "mps", None)
        if mps is not None and callable(getattr(mps, "empty_cache", None)):
            mps.empty_cache()


def _requires_low_vram_serialization(model_device: str, codec_device: str) -> bool:
    """Whether Irodori-TTS uses CUDA and must offload weights around AudioSR."""
    return any(
        str(device).strip().lower().startswith("cuda") for device in (model_device, codec_device)
    )


class AudioSRUpscaler:
    """Restore high-frequency detail in generated mono audio with AudioSR."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_AUDIOSR_MODEL,
        device: str = DEFAULT_AUDIOSR_DEVICE,
        ddim_steps: int = DEFAULT_AUDIOSR_STEPS,
        sampler: str = DEFAULT_AUDIOSR_SAMPLER,
        guidance_scale: float = DEFAULT_AUDIOSR_GUIDANCE_SCALE,
        seed: int = DEFAULT_AUDIOSR_SEED,
        lowpass_hz: float = DEFAULT_AUDIOSR_LOWPASS_HZ,
        calibration: str = DEFAULT_AUDIOSR_CALIBRATION,
    ) -> None:
        if model_name not in AUDIOSR_MODEL_NAMES:
            raise ValueError(f"model_name must be one of {AUDIOSR_MODEL_NAMES}, got {model_name!r}")
        if not isinstance(device, str) or not device.strip():
            raise ValueError(f"device must be a non-empty string, got {device!r}")
        if (
            isinstance(ddim_steps, bool)
            or not isinstance(ddim_steps, int)
            or not 1 <= ddim_steps <= 1000
        ):
            raise ValueError(
                f"ddim_steps must be an integer between 1 and 1000, got {ddim_steps!r}"
            )
        if sampler not in AUDIOSR_SAMPLERS:
            raise ValueError(f"sampler must be one of {AUDIOSR_SAMPLERS}, got {sampler!r}")
        if (
            isinstance(guidance_scale, bool)
            or not isinstance(guidance_scale, (int, float))
            or not math.isfinite(float(guidance_scale))
            or float(guidance_scale) < 0.0
        ):
            raise ValueError(
                f"guidance_scale must be finite and nonnegative, got {guidance_scale!r}"
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        if (
            isinstance(lowpass_hz, bool)
            or not isinstance(lowpass_hz, (int, float))
            or not math.isfinite(float(lowpass_hz))
            or not 0.0 < float(lowpass_hz) < AUDIOSR_SAMPLE_RATE / 2.0
        ):
            raise ValueError(
                f"lowpass_hz must be finite and between 0 and {AUDIOSR_SAMPLE_RATE / 2.0:g} Hz, "
                f"got {lowpass_hz!r}"
            )
        if not isinstance(calibration, str) or not calibration.strip():
            raise ValueError(f"calibration must be a non-empty string, got {calibration!r}")
        calibration = calibration.strip()
        if calibration not in (AUDIOSR_CALIBRATION_BUNDLED, AUDIOSR_CALIBRATION_OFF):
            calibration_path = Path(calibration).expanduser()
            if not calibration_path.is_file():
                raise FileNotFoundError(f"AudioSR calibration file not found: {calibration}")
            calibration = str(calibration_path.resolve())
        self.model_name = model_name
        self.device = device.strip()
        self.ddim_steps = ddim_steps
        self.sampler = sampler
        self.guidance_scale = float(guidance_scale)
        self.seed = seed
        self.lowpass_hz = float(lowpass_hz)
        self.calibration = calibration
        self._model: Any = None
        self._super_resolution_batch: Any = None
        self._calibration_module: Any = None
        self._calibration_model: Any = None
        self._model_device: Any = None
        self._weights_parked = False

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        build_model, super_resolution_batch = _load_audiosr_components()
        model = build_model(model_name=self.model_name, device=self.device)
        if not callable(getattr(model, "cpu", None)) or not callable(getattr(model, "to", None)):
            raise RuntimeError(
                f"AudioSR build_model returned a non-movable model of type {type(model).__name__}"
            )
        calibration_module = None
        calibration_model = None
        if self.calibration != AUDIOSR_CALIBRATION_OFF:
            calibration_module, calibration_model = _load_audiosr_calibration(self.calibration)
        self._model = model
        self._model_device = _resolve_audiosr_device(self.device)
        self._super_resolution_batch = super_resolution_batch
        self._calibration_module = calibration_module
        self._calibration_model = calibration_model

    def park_weights(self) -> None:
        """Move AudioSR weights to CPU so Irodori-TTS can use the same GPU alone."""
        if self._model is None or self._weights_parked:
            return
        if self._model_device.type != "cpu":
            self._model.cpu()
            _release_device_cache(self._model_device)
        self._weights_parked = True

    def _wake_weights(self) -> None:
        if self._model is None or not self._weights_parked:
            return
        if self._model_device.type != "cpu":
            self._model.to(self._model_device)
        self._weights_parked = False

    def upscale(self, waveform: Any, sample_rate: int) -> tuple[Any, int]:
        """Return a mono float32 waveform at 48 kHz after AudioSR super-resolution."""
        import numpy as np

        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")
        audio = np.asarray(waveform, dtype=np.float32)
        if audio.ndim == 2 and audio.shape[0] == 1:
            audio = audio[0]
        if audio.ndim != 1:
            raise ValueError(f"AudioSR expects mono audio, got shape {audio.shape}")
        if audio.size == 0:
            raise ValueError("AudioSR input must contain at least one sample")
        if not np.all(np.isfinite(audio)):
            raise ValueError("AudioSR input must contain only finite samples")
        if sample_rate != AUDIOSR_SAMPLE_RATE:
            import torch
            import torchaudio

            resampled = torchaudio.functional.resample(
                torch.from_numpy(np.ascontiguousarray(audio)),
                orig_freq=sample_rate,
                new_freq=AUDIOSR_SAMPLE_RATE,
            )
            audio = resampled.to(dtype=torch.float32).cpu().numpy()

        audio = _lowpass_audio(audio, AUDIOSR_SAMPLE_RATE, self.lowpass_hz)
        self._ensure_model()
        self._wake_weights()
        results = self._super_resolution_batch(
            self._model,
            [audio],
            seed=self.seed,
            ddim_steps=self.ddim_steps,
            guidance_scale=self.guidance_scale,
            sampler=self.sampler,
        )
        if not isinstance(results, (list, tuple)) or len(results) != 1:
            raise RuntimeError(f"AudioSR returned an unexpected result container: {results!r}")
        restored = np.asarray(results[0], dtype=np.float32)
        if restored.ndim == 2 and restored.shape[0] == 1:
            restored = restored[0]
        if restored.ndim != 1:
            raise RuntimeError(f"AudioSR returned shape {restored.shape}, expected mono audio")
        if restored.size != audio.size:
            raise RuntimeError(
                f"AudioSR changed the audio length from {audio.size} to {restored.size} samples"
            )
        if not np.all(np.isfinite(restored)):
            raise RuntimeError("AudioSR returned non-finite samples")
        if self._calibration_module is not None:
            restored = _apply_audiosr_calibration(
                self._calibration_module,
                self._calibration_model,
                restored,
                audio,
            )
        return restored, AUDIOSR_SAMPLE_RATE


def upscale_and_measure(
    upscaler: AudioSRUpscaler, wav: Any, sample_rate: int
) -> tuple[Any, int, dict[str, float]]:
    """Super-resolve generated audio and measure the restored waveform and its rate."""
    restored, restored_rate = upscaler.upscale(wav, sample_rate)
    return restored, restored_rate, measure_audio(restored, restored_rate)


def evaluate_audio(
    upscaler: AudioSRUpscaler, spec: PresetSpec, wav: Any, sample_rate: int
) -> tuple[Any, int, dict[str, float], float]:
    """Super-resolve generated audio before measuring and scoring it against ``spec``."""
    restored, restored_rate, metrics = upscale_and_measure(upscaler, wav, sample_rate)
    return restored, restored_rate, metrics, score_candidate(spec, metrics)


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
            f"| low={m['e_low']:.0f}% pres={m['e_pres']:.0f}% hf={m['e_hf']:.0f}% "
            f"| art={artifact_penalty(m):.1f} hfp={m['hf_presence_db']:+.1f}dB "
            f"muf={muffle_penalty(m):.1f} | {m['dur']:.2f}s",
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
        f"rms={m['rms_db']:+5.1f}dB dur={m['dur']:.2f}s "
        f"click={m['click_rate']:.2f}/s sf={m['spectral_flatness']:.3f} "
        f"art={artifact_penalty(m):.1f} clarity={m['presence_db']:+.1f}dB "
        f"hfp={m['hf_presence_db']:+.1f}dB muf={muffle_penalty(m):.1f}"
    )


def _nonnegative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a number, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and nonnegative, got {value!r}")
    return parsed


def _audiosr_lowpass_hz(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a number, got {value!r}") from exc
    limit = AUDIOSR_SAMPLE_RATE / 2.0
    if not math.isfinite(parsed) or not 0.0 < parsed < limit:
        raise argparse.ArgumentTypeError(
            f"must be finite and between 0 and {limit:g} Hz, got {value!r}"
        )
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
    parser.add_argument("--candidates", type=int, default=20, help="Candidates per preset.")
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
        "--audiosr-model",
        choices=AUDIOSR_MODEL_NAMES,
        default=DEFAULT_AUDIOSR_MODEL,
        help="AudioSR checkpoint applied before acoustic scoring and verification.",
    )
    parser.add_argument(
        "--audiosr-device",
        default=DEFAULT_AUDIOSR_DEVICE,
        help="Device for AudioSR inference (auto, cpu, cuda, cuda:N, or mps).",
    )
    parser.add_argument(
        "--audiosr-steps",
        type=int,
        default=DEFAULT_AUDIOSR_STEPS,
        help="AudioSR DDIM steps from 1 to 1000.",
    )
    parser.add_argument(
        "--audiosr-sampler",
        choices=AUDIOSR_SAMPLERS,
        default=DEFAULT_AUDIOSR_SAMPLER,
        help="AudioSR sampler.",
    )
    parser.add_argument(
        "--audiosr-guidance-scale",
        type=_nonnegative_float,
        default=DEFAULT_AUDIOSR_GUIDANCE_SCALE,
        help="AudioSR guidance scale.",
    )
    parser.add_argument(
        "--audiosr-seed",
        type=int,
        default=DEFAULT_AUDIOSR_SEED,
        help="AudioSR sampling seed.",
    )
    parser.add_argument(
        "--audiosr-lowpass-hz",
        type=_audiosr_lowpass_hz,
        default=DEFAULT_AUDIOSR_LOWPASS_HZ,
        help="Low-pass cutoff in Hz applied before AudioSR (between 0 and 24000).",
    )
    parser.add_argument(
        "--audiosr-calibration",
        default=DEFAULT_AUDIOSR_CALIBRATION,
        help=(
            "AudioSR output calibration: 'off' (default), 'bundled', or a path "
            "to a trained calibration file."
        ),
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
    if not 1 <= args.audiosr_steps <= 1000:
        raise ValueError(f"--audiosr-steps must be between 1 and 1000, got {args.audiosr_steps}")
    if not args.audiosr_device.strip():
        raise ValueError("--audiosr-device must not be empty.")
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

    upscaler = AudioSRUpscaler(
        model_name=args.audiosr_model,
        device=args.audiosr_device,
        ddim_steps=args.audiosr_steps,
        sampler=args.audiosr_sampler,
        guidance_scale=args.audiosr_guidance_scale,
        seed=args.audiosr_seed,
        lowpass_hz=args.audiosr_lowpass_hz,
        calibration=args.audiosr_calibration,
    )
    _validate_audiosr_repo()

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
    # Candidate search alternates Irodori-TTS synthesis and AudioSR restoration on a
    # single consumer GPU. Park AudioSR between passes and offload Irodori-TTS after
    # every request so the two models never occupy VRAM at the same time.
    low_vram = cfg.low_vram or _requires_low_vram_serialization(model_device, codec_device)
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=ckpt,
            model_device=model_device,
            codec_device=codec_device,
            codec_repo=cfg.codec_repo,
            model_precision=cfg.model_precision or default_precision,
            codec_precision=cfg.codec_precision or default_precision,
            low_vram=low_vram,
            pin_memory=cfg.pin_memory,
        )
    )

    out_dir = args.output_dir.expanduser()
    refs_dir = out_dir / "refs"
    verify_dir = out_dir / "verify"
    aadd_dir = out_dir / "aadd"

    verify_dir.mkdir(parents=True, exist_ok=True)
    aadd_dir.mkdir(parents=True, exist_ok=True)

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
            upscaler.park_weights()
            res = runtime.synthesize(req, log_fn=None)
            dt = time.monotonic() - t0

            best_i, best_sc, best_m = -1, -1e9, {}
            best_wav = None
            best_rate = 0
            rejected_muffled = 0
            rejected_aadd = 0
            for i, audio in enumerate(res.audios):
                raw_wav = audio.detach().cpu().float().squeeze(0).numpy()
                pre_path = refs_dir / "tmp_pre.wav"
                sf.write(pre_path, np.clip(raw_wav, -1.0, 1.0), res.sample_rate)

                # Reject degraded raw generation before AudioSR spends time on
                # it and before restoration can mask or reshape the artifact.
                candidate_aadd_pre = diagnose_audio_aadd(pre_path)
                if candidate_aadd_pre.get("available") and len(
                    candidate_aadd_pre.get("detected", {})
                ):
                    rejected_aadd += 1
                    print(
                        f"[{name:14s}] #{i} rejected by AADD before AudioSR: "
                        f"{', '.join(candidate_aadd_pre.get('detected', {}))}",
                        flush=True,
                    )
                    continue

                wav_np, wav_rate, metrics, sc = evaluate_audio(
                    upscaler, spec, raw_wav, res.sample_rate
                )
                ref_path = refs_dir / "tmp.wav"
                rms = float(np.sqrt(np.mean(wav_np**2) + 1e-12))
                target_rms = 10 ** (-21.0 / 20.0) if spec.whisper else 10 ** (-17.5 / 20.0)
                gain = min(target_rms / rms, 0.98 / max(float(np.max(np.abs(wav_np))), 1e-6))

                sf.write(ref_path, np.clip(wav_np * gain, -1.0, 1.0), wav_rate)

                # Also check the restored candidate for artifacts introduced or
                # exposed by AudioSR.
                candidate_aadd = diagnose_audio_aadd(ref_path)

                if candidate_aadd.get("available") and len(candidate_aadd.get("detected", {})):
                    rejected_aadd += 1
                    print(
                        f"[{name:14s}] #{i} rejected by AADD after AudioSR: "
                        f"{', '.join(candidate_aadd.get('detected', {}))}",
                        flush=True,
                    )
                    continue

                # Muffled or hollow candidates are rejected outright rather than
                # merely penalized, so a high pitch/spectrum score cannot select
                # an artifact that sounds like a cheap microphone.
                if muffle_penalty(metrics) > 0.0:
                    rejected_muffled += 1
                    print(
                        f"[{name:14s}] #{i} rejected (muffled): "
                        f"clarity={metrics['presence_db']:+.1f}dB "
                        f"hfp={metrics['hf_presence_db']:+.1f}dB "
                        f"muf={muffle_penalty(metrics):.1f}",
                        flush=True,
                    )
                    continue

                if sc > best_sc:
                    best_i, best_sc, best_m = i, sc, metrics
                    best_wav = wav_np
                    best_rate = wav_rate
            if best_wav is None:
                if rejected_muffled and not rejected_aadd:
                    raise RuntimeError(
                        f"All candidates for {name!r} were rejected as muffled "
                        f"({rejected_muffled} of {len(res.audios)})"
                    )
                if rejected_aadd or rejected_muffled:
                    reasons = []
                    if rejected_aadd:
                        reasons.append(f"{rejected_aadd} by AADD")
                    if rejected_muffled:
                        reasons.append(f"{rejected_muffled} as muffled")
                    raise RuntimeError(
                        f"All candidates for {name!r} were rejected "
                        f"({', '.join(reasons)} of {len(res.audios)})"
                    )
                raise RuntimeError(f"No candidate audio was produced for {name!r}")

            rms = float(np.sqrt(np.mean(best_wav**2) + 1e-12))
            target_rms = 10 ** (-21.0 / 20.0) if spec.whisper else 10 ** (-17.5 / 20.0)
            gain = min(target_rms / rms, 0.98 / max(float(np.max(np.abs(best_wav))), 1e-6))
            ref_path = refs_dir / f"{name}.wav"
            sf.write(ref_path, np.clip(best_wav * gain, -1.0, 1.0), best_rate)

            summary[name] = {
                "picked_seed": base_seed + best_i * 100000,
                "score": best_sc,
                "ref_metrics": best_m,
            }
            print(
                f"[{name:14s}] #{best_i} sc={best_sc:+5.2f} ({dt:4.1f}s) | {_format_metrics(best_m)}",
                flush=True,
            )

    print("\n=== VERIFY ON UNSEEN SENTENCE ===", flush=True)
    verify_muffle_warnings: list[str] = []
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

        upscaler.park_weights()
        vres = runtime.synthesize(vreq, log_fn=None)
        wav_np = vres.audio.detach().cpu().float().squeeze(0).numpy()
        wav_np, wav_rate, vm = upscale_and_measure(upscaler, wav_np, vres.sample_rate)
        vp = verify_dir / f"{name}.wav"
        sf.write(vp, wav_np, wav_rate)
        verify_grid.append((name, vp, vm))
        summary.setdefault(name, {})["verify_metrics"] = vm
        print(f"[{name:14s}] VER | {_format_metrics(vm)}", flush=True)

        # Verification is diagnostic: a candidate can pass selection yet turn
        # muffled on an unseen sentence, so surface that failure loudly without
        # blocking the rest of the tuning pass.
        if muffle_penalty(vm) > 0.0:
            summary[name]["verify_warning"] = "muffled on verification"
            verify_muffle_warnings.append(name)
            print(
                "\n" + "!" * 78 + f"\nWARNING: [{name}] verification audio is muffled: "
                f"muf={muffle_penalty(vm):.1f} clarity={vm['presence_db']:+.1f}dB "
                f"hfp={vm['hf_presence_db']:+.1f}dB\n" + "!" * 78 + "\n",
                flush=True,
            )

        if args.apply and not args.audit_only:
            DEFAULT_VOICES_DIR.mkdir(parents=True, exist_ok=True)
            dest = DEFAULT_VOICES_DIR / f"{name}.wav"
            shutil.copy2(refs_dir / f"{name}.wav", dest)
            print(f"Copied {dest}", flush=True)

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not args.no_grid and verify_grid:
        grid_path = out_dir / "verify_grid.png"
        save_spectrogram_grid(verify_grid, grid_path)
        print(f"Saved spectrogram grid: {grid_path}", flush=True)
    if verify_muffle_warnings:
        print(
            "\n"
            + "!" * 78
            + "\nWARNING: verification detected muffled audio for: "
            + ", ".join(verify_muffle_warnings)
            + "\n"
            + "!" * 78
            + "\n",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
