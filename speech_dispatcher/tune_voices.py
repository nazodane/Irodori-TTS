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
from speech_dispatcher.voice_evaluation import (  # noqa: E402
    AUDIOSR_MODEL_NAMES,
    AUDIOSR_SAMPLE_RATE,
    AUDIOSR_SAMPLERS,
    DEFAULT_AUDIOSR_CALIBRATION,
    DEFAULT_AUDIOSR_DEVICE,
    DEFAULT_AUDIOSR_GUIDANCE_SCALE,
    DEFAULT_AUDIOSR_LOWPASS_HZ,
    DEFAULT_AUDIOSR_MODEL,
    DEFAULT_AUDIOSR_SAMPLER,
    DEFAULT_AUDIOSR_SEED,
    DEFAULT_AUDIOSR_STEPS,
    DEFAULT_VERIFY_TEXT,
    PRESET_SPECS,
    AudioSRUpscaler,
    _requires_low_vram_serialization,
    _validate_audiosr_repo,
    evaluate_audio,
    format_metrics,
    muffle_penalty,
    request_runtime_kwargs,
    save_spectrogram_grid,
    upscale_and_measure,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.example.json"
DEFAULT_VOICES_DIR = Path(__file__).resolve().parent / "voices"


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
    parser.add_argument("--candidates", type=int, default=30, help="Candidates per preset.")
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
    return request_runtime_kwargs(cfg)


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
                f"[{name:14s}] #{best_i} sc={best_sc:+5.2f} ({dt:4.1f}s) | {format_metrics(best_m)}",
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
        print(f"[{name:14s}] VER | {format_metrics(vm)}", flush=True)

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
