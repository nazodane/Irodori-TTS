"""Acoustic evaluation and AudioSR restoration for Speech Dispatcher voice sources.

This module owns the measurement, scoring, artifact/muffle diagnostics, and AudioSR
pipeline used both by ``tune_voices.py`` and by the GTK server configuration editor.
Heavy optional packages (numpy, scipy, librosa, torch, soundfile, AudioSR) are imported
lazily so importing this module from the lightweight client stays fast.
"""

from __future__ import annotations

import gc
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from speech_dispatcher.aadd_diagnostics import diagnose_audio_aadd
from speech_dispatcher.config import (
    ServerConfig,
    VoiceProfile,
    apply_text_prefix,
    default_precision_for_device,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.example.json"
DEFAULT_VOICES_DIR = Path(__file__).resolve().parent / "voices"
AUDIOSR_REPO_DIR = Path(__file__).resolve().parent / "KG.versatile_audio_super_resolution"
DEFAULT_VERIFY_TEXT = "本日は晴天なり。設定が正しく反映されているか、確認しています。"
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
        name="little_boy",
        voice_caption="とても幼く高めで可愛い、元気いっぱいの小さな男の子（幼児）の声。明るく澄んだ軽い響きで、滑らかな質感。",
        style_caption="An adorable, innocent, playful little child's delivery with high youthful energy, bouncy rhythm, and crisp articulation.",
        fix_line="[cheerful, playful]わーい！こんにちは！ぼくね、おそとで遊ぶのだいすきなんだー！よろしくね！",
        text_prefix="[cheerful, playful]",
        text_suffix="",
        duration_scale=0.96,
        f0_target=335.0,
        f0_tol=24.0,
        e_low_max=22.0,
        cent_min=1650.0,
        cent_max=3000.0,
        iqr_min=4.0,
        iqr_max=8.2,
        min_periodic=0.72,
        f0_min=305.0,
        f0_max=375.0,
    ),
    PresetSpec(
        name="calm_boy",
        voice_caption="澄んでノイズのない、滑らかでクリアな中音域の少年の声。温かみのある綺麗な響きで、落ち着いた質感。",
        style_caption="A clean, polite, kind young boy's delivery with natural gentle inflection, smooth tone, and clear articulation.",
        fix_line="[gentle, reassuring]こんにちは。今日はいい天気ですね。これから、よろしくお願いしますね。",
        text_prefix="[gentle, reassuring]",
        text_suffix="",
        duration_scale=1.0,
        f0_target=232.0,
        f0_tol=20.0,
        e_low_max=38.0,
        cent_min=1350.0,
        cent_max=2400.0,
        iqr_min=2.6,
        iqr_max=6.0,
        min_periodic=0.75,
        f0_min=200.0,
        f0_max=268.0,
    ),
    PresetSpec(
        name="cool_boy",
        voice_caption="A clear, focused older boy's voice in a lower youth register with crisp light resonance and clean smooth texture.",
        style_caption="A cool, composed, slightly mature boy's delivery with restrained confidence and crisp articulation.",
        fix_line="[calm, composed]こんにちは。準備はできているよ。これから、よろしく頼む。",
        text_prefix="[calm, composed]",
        text_suffix="",
        duration_scale=0.97,
        f0_target=196.0,
        f0_tol=20.0,
        e_low_max=48.0,
        cent_min=1250.0,
        cent_max=2500.0,
        iqr_min=2.2,
        iqr_max=6.0,
        min_periodic=0.50,
        f0_min=168.0,
        f0_max=235.0,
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
        name="little_girl",
        voice_caption="A very young, tiny little girl's voice with a high, sweet, crystalline ringing timbre and pure smooth texture.",
        style_caption="An adorable, innocent, joyful little child's delivery with sweet bouncy intonation and clear cute diction.",
        fix_line="[cheerful, smiling tone]こんにちは！わあ、きょうはいいおてんきだね！よろしくね！",
        text_prefix="[cheerful, smiling tone]",
        text_suffix="",
        duration_scale=0.98,
        f0_target=388.0,
        f0_tol=30.0,
        e_low_max=30.0,
        cent_min=1750.0,
        cent_max=3200.0,
        iqr_min=3.5,
        iqr_max=8.5,
        min_periodic=0.60,
        f0_min=335.0,
    ),
    PresetSpec(
        name="calm_girl",
        voice_caption="透明感があり可愛らしく澄んだ、中高音域の少女の声。明るくクリアな響きで、滑らかで艶のある質感。",
        style_caption="優しく穏やかでありながら、微笑みと豊かな抑揚を帯びた魅力的な少女の語り口。自然で生き生きした発音で丁寧に話す。",
        fix_line="[gentle, smiling tone]こんにちは！今日はとてもいいお天気ですね。これからも、どうぞよろしくお願いしますね。",
        text_prefix="[gentle, smiling tone]",
        text_suffix="",
        duration_scale=1.0,
        f0_target=315.0,
        f0_tol=24.0,
        e_low_max=26.0,
        cent_min=1650.0,
        cent_max=2900.0,
        iqr_min=4.5,
        iqr_max=8.2,
        min_periodic=0.78,
        f0_min=280.0,
        f0_max=355.0,
    ),
    PresetSpec(
        name="energetic_girl",
        voice_caption="高めの音域で明るく張りのある、元気いっぱいな少女の声。透明感があり澄み切ったクリアで力強い響き。",
        style_caption="弾けるようなハイテンションで、思いっきり明るく元気な少女の話し方。少し速めの軽快なテンポ、大きな声とハリ、豊かな抑揚ではきはきと勢いよく話す。",
        fix_line="[cheerful and enthusiastic]おっはよー！今日は<emphasis>すっごく</emphasis>いい天気だよ！さあ、元気いっぱい、いっしょに楽しもうねっ！",
        text_prefix="[cheerful and enthusiastic]",
        text_suffix="",
        duration_scale=0.86,
        f0_target=365.0,
        f0_tol=24.0,
        e_low_max=16.0,
        cent_min=2100.0,
        cent_max=3400.0,
        iqr_min=5.5,
        iqr_max=9.5,
        min_periodic=0.80,
        f0_min=330.0,
        f0_max=410.0,
    ),
    PresetSpec(
        name="girl",
        voice_caption="A sweet, sparkling young girl's voice with crystal-clear light resonance, adorable pure timbre, and smooth glossy texture.",
        style_caption="A joyful, adorable, lively delivery with sweet bouncy intonation and crisp clear diction.",
        fix_line="[cheerful, smiling tone]こんにちは！えへへ、今日はいいお天気だね！これから、よろしくね！",
        text_prefix="[cheerful, smiling tone]",
        text_suffix="",
        duration_scale=0.95,
        f0_target=348.0,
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
    upscaler: AudioSRUpscaler, spec: PresetSpec | None, wav: Any, sample_rate: int
) -> tuple[Any, int, dict[str, float], float | None]:
    """Super-resolve audio before measuring it and scoring it against ``spec`` when given."""
    restored, restored_rate, metrics = upscale_and_measure(upscaler, wav, sample_rate)
    score = None if spec is None else score_candidate(spec, metrics)
    return restored, restored_rate, metrics, score


def request_runtime_kwargs(cfg: ServerConfig) -> dict[str, Any]:
    """Return the inference runtime options shared by tuning and profile evaluation."""
    return {
        "t_schedule_mode": cfg.t_schedule_mode,
        "num_steps": cfg.num_steps,
        "cfg_guidance_mode": cfg.cfg_guidance_mode,
        "rf_cuda_graph": cfg.rf_cuda_graph,
        "mf_cuda_graph": cfg.mf_cuda_graph,
        "trim_tail": cfg.trim_tail,
    }


@dataclass
class VoiceEvaluation:
    """Measured quality of one reference source or synthesized voice profile."""

    mode: str
    metrics: dict[str, float]
    sample_rate: int
    score: float | None
    artifact: float
    muffle: float
    aadd_before: dict[str, Any]
    aadd_after: dict[str, Any]
    output_wav: Path | None = None
    warnings: list[str] = field(default_factory=list)


def aadd_has_degradation(report: dict[str, Any]) -> bool:
    """Whether an AADD report is available and detected at least one degradation class."""
    return bool(report.get("available") and report.get("detected"))


def _aadd_detected_text(report: dict[str, Any]) -> str:
    return ", ".join(str(name) for name in report.get("detected", {}))


def _read_mono_wav(path: Path) -> tuple[Any, int]:
    import numpy as np
    import soundfile as sf

    wav, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if wav.ndim != 1:
        raise ValueError(f"Expected mono or stereo audio in {path}, got shape {wav.shape}")
    if wav.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if not np.all(np.isfinite(wav)):
        raise ValueError(f"Audio file contains non-finite samples: {path}")
    return wav, int(sample_rate)


def _write_mono_wav(path: Path, wav: Any, sample_rate: int) -> None:
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0), sample_rate)


def _evaluation_warnings(
    *,
    metrics: dict[str, float],
    artifact: float,
    muffle: float,
    aadd_before: dict[str, Any],
    aadd_after: dict[str, Any],
) -> list[str]:
    warnings: list[str] = []
    for stage, report in (("AudioSR適用前", aadd_before), ("AudioSR適用後", aadd_after)):
        if not report.get("available"):
            detail = report.get("error", "不明なエラー")
            warnings.append(
                f"AADD（{stage}）を利用できません: {detail}（この段階の劣化検出は未実施）"
            )
        elif aadd_has_degradation(report):
            warnings.append(
                f"AADD（{stage}）が音声劣化を検出しました: "
                f"{_aadd_detected_text(report)}（AADDの劣化クラス）"
            )
    if muffle > 0.0:
        warnings.append(
            f"こもり判定: こもり減点={muffle:.1f}（0が最良）、"
            f"明瞭度={metrics['presence_db']:+.1f} dB（-20 dB未満で減点）、"
            f"高域の明瞭度={metrics['hf_presence_db']:+.1f} dB（-16 dB未満で減点）"
        )
    if artifact > 0.0:
        warnings.append(
            f"アーティファクト検出: アーティファクト減点={artifact:.1f}（0が最良）、"
            f"クリック・ポップ音={metrics['click_rate']:.2f} 回/秒、"
            f"スペクトル平坦度={metrics['spectral_flatness']:.4f}（0.04超で減点）、"
            f"高域の集中度={metrics['hf_concentration']:.3f}（0.88超で減点）、"
            f"高域の時間安定度={metrics['hf_stability']:.3f}（0.88超で減点）"
        )
    return warnings


def _evaluate_waveform_with_diagnostics(
    wav: Any,
    sample_rate: int,
    *,
    mode: str,
    source_path: Path | None,
    upscaler: AudioSRUpscaler,
    spec: PresetSpec | None,
    output_wav: Path | None,
    aadd_detector: Any,
) -> VoiceEvaluation:
    pre_path = source_path
    temporary: tempfile.TemporaryDirectory[str] | None = None
    try:
        if pre_path is None:
            temporary = tempfile.TemporaryDirectory(prefix="irodori-eval-")
            pre_path = Path(temporary.name) / "raw.wav"
            _write_mono_wav(pre_path, wav, sample_rate)
        aadd_before = diagnose_audio_aadd(pre_path, detector=aadd_detector)

        restored, restored_rate, metrics, score = evaluate_audio(upscaler, spec, wav, sample_rate)
        artifact = artifact_penalty(metrics)
        muffle = muffle_penalty(metrics)

        if output_wav is not None:
            destination = Path(output_wav).expanduser()
            _write_mono_wav(destination, restored, restored_rate)
            after_path = destination
        elif temporary is not None:
            after_path = Path(temporary.name) / "restored.wav"
            _write_mono_wav(after_path, restored, restored_rate)
        else:
            assert source_path is not None
            temporary = tempfile.TemporaryDirectory(prefix="irodori-eval-")
            after_path = Path(temporary.name) / "restored.wav"
            _write_mono_wav(after_path, restored, restored_rate)
        aadd_after = diagnose_audio_aadd(after_path, detector=aadd_detector)
        return VoiceEvaluation(
            mode=mode,
            metrics=metrics,
            sample_rate=restored_rate,
            score=score,
            artifact=artifact,
            muffle=muffle,
            aadd_before=aadd_before,
            aadd_after=aadd_after,
            output_wav=None if output_wav is None else Path(output_wav).expanduser(),
            warnings=_evaluation_warnings(
                metrics=metrics,
                artifact=artifact,
                muffle=muffle,
                aadd_before=aadd_before,
                aadd_after=aadd_after,
            ),
        )
    finally:
        if temporary is not None:
            temporary.cleanup()


def evaluate_reference_audio(
    source_path: Path | str,
    *,
    upscaler: AudioSRUpscaler,
    spec: PresetSpec | None = None,
    output_wav: Path | str | None = None,
    aadd_detector: Any = None,
) -> VoiceEvaluation:
    """Score and diagnose an existing reference WAV after AudioSR restoration."""
    path = Path(source_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"参照音源が見つかりません: {path}")
    wav, sample_rate = _read_mono_wav(path)
    return _evaluate_waveform_with_diagnostics(
        wav,
        sample_rate,
        mode="reference",
        source_path=path,
        upscaler=upscaler,
        spec=spec,
        output_wav=None if output_wav is None else Path(output_wav),
        aadd_detector=aadd_detector,
    )


def synthesize_profile_audio(
    cfg: ServerConfig,
    profile: VoiceProfile,
    *,
    text: str = DEFAULT_VERIFY_TEXT,
    seed: int = 777,
) -> tuple[Any, int]:
    """Synthesize one short sample with the configured voice profile and server settings."""
    if not text.strip():
        raise ValueError("評価用テキストが空です。")
    import numpy as np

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
        checkpoint = str(ckpt_file)
    else:
        assert cfg.hf_checkpoint is not None
        checkpoint = str(download_hf_checkpoint(cfg.hf_checkpoint))
    model_device = cfg.model_device or default_runtime_device()
    codec_device = cfg.codec_device or model_device
    default_precision = default_precision_for_device(model_device)
    low_vram = cfg.low_vram or _requires_low_vram_serialization(model_device, codec_device)
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=checkpoint,
            model_device=model_device,
            codec_device=codec_device,
            codec_repo=cfg.codec_repo,
            model_precision=cfg.model_precision or default_precision,
            codec_precision=cfg.codec_precision or default_precision,
            low_vram=low_vram,
            pin_memory=cfg.pin_memory,
        )
    )
    request = SamplingRequest(
        text=apply_text_prefix(text, profile.text_prefix, profile.text_suffix),
        voice_caption=profile.voice_caption,
        style_caption=profile.style_caption,
        ref_wav=profile.ref_wav,
        duration_scale=profile.duration_scale,
        seed=seed if profile.seed is None else profile.seed,
        cfg_scale_text=cfg.cfg_scale_text,
        cfg_scale_speaker=cfg.cfg_scale_speaker,
        cfg_scale_voice=cfg.cfg_scale_voice,
        cfg_scale_style=cfg.cfg_scale_style,
        cfg_scale_tag=5.5,
        **request_runtime_kwargs(cfg),
    )
    try:
        result = runtime.synthesize(request, log_fn=None)
        wav = result.audio.detach().cpu().float().squeeze(0).numpy()
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim != 1 or wav.size == 0:
            raise RuntimeError(f"Synthesis returned an invalid audio shape: {wav.shape}")
        if not np.all(np.isfinite(wav)):
            raise RuntimeError("Synthesis returned non-finite samples")
        return wav, int(result.sample_rate)
    finally:
        del runtime
        gc.collect()


def evaluate_styled_voice(
    cfg: ServerConfig,
    name: str,
    *,
    text: str = DEFAULT_VERIFY_TEXT,
    upscaler: AudioSRUpscaler,
    spec: PresetSpec | None = None,
    output_wav: Path | str | None = None,
    aadd_detector: Any = None,
) -> VoiceEvaluation:
    """Synthesize with the profile (including style caption) and evaluate the restored audio."""
    if name not in cfg.voices:
        raise ValueError(f"Unknown voice profile: {name!r}")
    profile = cfg.voices[name]
    wav, sample_rate = synthesize_profile_audio(cfg, profile, text=text)
    return _evaluate_waveform_with_diagnostics(
        wav,
        sample_rate,
        mode="styled",
        source_path=None,
        upscaler=upscaler,
        spec=spec,
        output_wav=None if output_wav is None else Path(output_wav),
        aadd_detector=aadd_detector,
    )


def preset_spec_for_voice(name: str) -> PresetSpec | None:
    """Return the tuning preset matching a voice profile name, or None for custom voices."""
    return next((spec for spec in PRESET_SPECS if spec.name == name), None)


def evaluate_voice_profile(
    cfg: ServerConfig,
    name: str,
    mode: str,
    *,
    text: str = DEFAULT_VERIFY_TEXT,
    upscaler: AudioSRUpscaler | None = None,
    output_wav: Path | str | None = None,
    aadd_detector: Any = None,
) -> VoiceEvaluation:
    """Evaluate a reference WAV or style-applied synthesis for one server voice profile."""
    if mode not in {"reference", "styled"}:
        raise ValueError(f"Unknown evaluation mode: {mode!r}")
    if name not in cfg.voices:
        raise ValueError(f"Unknown voice profile: {name!r}")
    profile = cfg.voices[name]
    evaluator = AudioSRUpscaler() if upscaler is None else upscaler
    spec = preset_spec_for_voice(name)
    if mode == "reference":
        if not profile.ref_wav:
            raise ValueError(f"音源 {name!r} には参照音源 (ref_wav) が設定されていません。")
        _validate_audiosr_repo()
        return evaluate_reference_audio(
            profile.ref_wav,
            upscaler=evaluator,
            spec=spec,
            output_wav=output_wav,
            aadd_detector=aadd_detector,
        )
    _validate_audiosr_repo()
    return evaluate_styled_voice(
        cfg,
        name,
        text=text,
        upscaler=evaluator,
        spec=spec,
        output_wav=output_wav,
        aadd_detector=aadd_detector,
    )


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


def format_metrics(m: dict[str, float]) -> str:
    return (
        f"F0={m['yin_f0']:5.1f}/{m['cep_f0']:5.1f} iqr={m['iqr_st']:4.2f}st "
        f"p={m['periodic']:4.1f}% c={m['cent']:4.0f} "
        f"low={m['e_low']:4.1f}% pres={m['e_pres']:4.1f}% hf={m['e_hf']:4.1f}% "
        f"rms={m['rms_db']:+5.1f}dB dur={m['dur']:.2f}s "
        f"click={m['click_rate']:.2f}/s sf={m['spectral_flatness']:.3f} "
        f"art={artifact_penalty(m):.1f} clarity={m['presence_db']:+.1f}dB "
        f"hfp={m['hf_presence_db']:+.1f}dB muf={muffle_penalty(m):.1f}"
    )
