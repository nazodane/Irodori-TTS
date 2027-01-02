"""Unit and protocol tests for the Speech Dispatcher integration."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from speech_dispatcher import client, long_text, sd_irodori, server, voice_evaluation
from speech_dispatcher.config import (
    ServerConfig,
    VoiceProfile,
    apply_text_prefix,
    default_precision_for_device,
    default_socket_path,
    rate_to_duration_scale,
    volume_to_gain,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigAndMappingTests(unittest.TestCase):
    def test_rate_to_duration_scale(self) -> None:
        self.assertAlmostEqual(rate_to_duration_scale(0), 1.0)
        self.assertAlmostEqual(rate_to_duration_scale(100), 0.85)
        self.assertAlmostEqual(rate_to_duration_scale(-100), 2.0)
        self.assertAlmostEqual(rate_to_duration_scale(200), 0.85)
        self.assertAlmostEqual(rate_to_duration_scale(100, base_scale=0.4), 0.85)
        self.assertAlmostEqual(rate_to_duration_scale(-100, base_scale=2.0), 3.0)

    def test_volume_to_gain(self) -> None:
        self.assertAlmostEqual(volume_to_gain(100), 1.0)
        self.assertAlmostEqual(volume_to_gain(0), 0.5)
        self.assertAlmostEqual(volume_to_gain(-100), 0.0)
        self.assertAlmostEqual(volume_to_gain(150), 1.0)
        self.assertAlmostEqual(volume_to_gain(-150), 0.0)

    def test_apply_text_prefix(self) -> None:
        self.assertEqual(
            apply_text_prefix("こんにちは。", "[calm, clear]"),
            "[calm, clear]こんにちは。",
        )
        self.assertEqual(
            apply_text_prefix("[cheerful]こんにちは。", "[calm, clear]"),
            "[cheerful]こんにちは。",
        )
        self.assertEqual(
            apply_text_prefix("<soft>おやすみ。</soft>", "[calm, clear]"),
            "<soft>おやすみ。</soft>",
        )
        self.assertEqual(
            apply_text_prefix("おやすみ。", "<whisper>[gentle, breathy]", "</whisper>"),
            "<whisper>[gentle, breathy]おやすみ。</whisper>",
        )
        self.assertEqual(
            apply_text_prefix(
                "<soft>おやすみ。</soft>", "<whisper>[gentle, breathy]", "</whisper>"
            ),
            "<soft>おやすみ。</soft>",
        )
        self.assertEqual(apply_text_prefix("   ", "[calm, clear]"), "")

    def test_output_module_text_helpers_strip_wrapper_and_resume_markers(self) -> None:
        self.assertEqual(
            sd_irodori.strip_speak_wrapper("<speak>こんにちは。</speak>"),
            "こんにちは。",
        )
        self.assertEqual(
            sd_irodori.strip_speak_wrapper("<speak><whisper>内側</whisper></speak>"),
            "<whisper>内側</whisper>",
        )
        self.assertEqual(sd_irodori.strip_speak_wrapper("そのまま"), "そのまま")
        self.assertEqual(
            sd_irodori.strip_resume_markers(" speak 一時停止  speak "),
            "一時停止",
        )
        self.assertEqual(
            sd_irodori.strip_resume_markers("通常のテキスト"),
            "通常のテキスト",
        )

    def test_output_module_config_rejects_invalid_directives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / "irodori.conf"
            conf.write_text(
                'PlayCommand "play -q -"\n'
                'AddVoice "ja" "FEMALE1" "default"\n'
                'DefaultVoice "default"\n'
                'UnknownDirective "x"\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown directive"):
                sd_irodori.ModuleConfig.load(conf)
            conf.write_text('AddVoice "ja" "FEMALE1" "default"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing PlayCommand"):
                sd_irodori.ModuleConfig.load(conf)

    def test_voice_profile_rejects_both_voice_caption_and_ref_wav(self) -> None:
        with self.assertRaises(ValueError):
            VoiceProfile(voice_caption="a woman", ref_wav="ref.wav")

    def test_server_config_rejects_unknown_keys(self) -> None:
        with self.assertRaises(ValueError):
            ServerConfig.from_dict({"unknown_option": True})
        with self.assertRaises(ValueError):
            ServerConfig.from_dict({"voices": {"default": {"typo_key": "x"}}})

    def test_server_config_rejects_invalid_checkpoint_combination(self) -> None:
        with self.assertRaises(ValueError):
            ServerConfig.from_dict({"checkpoint": "a.pt", "hf_checkpoint": "org/model"})
        with self.assertRaises(ValueError):
            ServerConfig.from_dict({"checkpoint": None, "hf_checkpoint": None})

    def test_server_config_validates_guidance_and_scales(self) -> None:
        with self.assertRaisesRegex(ValueError, "cfg_guidance_mode"):
            ServerConfig.from_dict({"cfg_guidance_mode": "bogus"})
        with self.assertRaisesRegex(ValueError, "cfg_scale_text"):
            ServerConfig.from_dict({"cfg_scale_text": -1.0})
        with self.assertRaisesRegex(ValueError, "cfg_scale_style"):
            ServerConfig.from_dict({"cfg_scale_style": float("inf")})
        config = ServerConfig.from_dict({"cfg_guidance_mode": " Alternating "})
        self.assertEqual(config.cfg_guidance_mode, " Alternating ")
        self.assertEqual(default_precision_for_device("cuda:0"), "fp16")
        self.assertEqual(default_precision_for_device("cpu"), "fp32")
        self.assertEqual(default_precision_for_device("mps"), "fp32")

    def test_default_socket_path_is_shared_with_client(self) -> None:
        self.assertIs(client.default_socket_path, default_socket_path)

    def test_daemon_service_active_parses_systemctl_state(self) -> None:
        for state, expected in (
            ("active", True),
            ("activating", True),
            ("reloading", True),
            ("inactive", False),
            ("failed", False),
        ):
            with self.subTest(state=state):
                with patch("speech_dispatcher.client.subprocess.run") as run:
                    run.return_value = SimpleNamespace(
                        returncode=0, stdout=f"ActiveState={state}\n"
                    )
                    self.assertEqual(client._daemon_service_active(), expected)
                command = run.call_args.args[0]
                self.assertEqual(
                    command,
                    [
                        "systemctl",
                        "--user",
                        "show",
                        "--property=ActiveState",
                        "--no-pager",
                        "--",
                        "irodori-tts-spd.service",
                    ],
                )
        with patch(
            "speech_dispatcher.client.subprocess.run",
            side_effect=subprocess.TimeoutExpired("systemctl", 1),
        ):
            self.assertFalse(client._daemon_service_active())
        with patch("speech_dispatcher.client.subprocess.run") as run:
            run.return_value = SimpleNamespace(returncode=1, stdout="")
            self.assertFalse(client._daemon_service_active())

    def test_client_cli_rejects_invalid_numbers(self) -> None:
        parser = client.build_parser()
        for args in (
            ["--rate", "nan"],
            ["--volume", "inf"],
            ["--pitch", "loud"],
            ["--timeout", "0"],
            ["--timeout", "nan"],
            ["--connect-wait", "-1"],
            ["--connect-wait", "nan"],
            ["--connect-wait", "inf"],
        ):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(args)

    def test_read_header_handles_leftover_and_rejects_bad_json(self) -> None:
        left, right = socket.socketpair()
        try:
            right.sendall(b'{"ok": true}\nBODY')
            header, leftover = client._read_header(left)
            self.assertEqual(header, {"ok": True})
            self.assertEqual(leftover, b"BODY")
            right.sendall(b"not json\n")
            with self.assertRaisesRegex(RuntimeError, "Invalid server response header"):
                client._read_header(left)
        finally:
            left.close()
            right.close()

    def test_example_config_loads_and_resolves_voices(self) -> None:
        example_path = REPO_ROOT / "speech_dispatcher" / "config.example.json"
        cfg = ServerConfig.load(example_path)
        name, profile = cfg.resolve_voice("calm_female")
        self.assertEqual(name, "calm_female")
        self.assertIsNotNone(profile.ref_wav)
        for vname, vprofile in cfg.voices.items():
            self.assertIsNotNone(vprofile.ref_wav, vname)
            assert vprofile.ref_wav is not None
            self.assertTrue(Path(vprofile.ref_wav).is_absolute(), vname)
            self.assertTrue(Path(vprofile.ref_wav).exists(), vprofile.ref_wav)
        fallback_name, _ = cfg.resolve_voice("nonexistent")
        self.assertEqual(fallback_name, "default")

    def test_tune_voices_specs_match_example_config_and_score(self) -> None:
        from speech_dispatcher import tune_voices

        cfg = ServerConfig.load(REPO_ROOT / "speech_dispatcher" / "config.example.json")
        spec_names = {spec.name for spec in tune_voices.PRESET_SPECS}
        self.assertEqual(spec_names, set(cfg.voices.keys()))
        for spec in tune_voices.PRESET_SPECS:
            profile = cfg.voices[spec.name]
            self.assertEqual(profile.style_caption, spec.style_caption, spec.name)
            self.assertEqual(profile.text_prefix, spec.text_prefix, spec.name)
            self.assertEqual(profile.text_suffix, spec.text_suffix, spec.name)
            self.assertAlmostEqual(profile.duration_scale, spec.duration_scale, msg=spec.name)

        whisper_spec = next(s for s in tune_voices.PRESET_SPECS if s.name == "whisper_female")
        good_whisper = {
            "dur": 6.0,
            "yin_f0": 350.0,
            "cep_f0": 350.0,
            "iqr_st": 5.0,
            "periodic": 2.0,
            "cent": 2800.0,
            "roll": 5000.0,
            "e_low": 0.5,
            "e_mid": 20.0,
            "e_pres": 55.0,
            "e_hf": 18.0,
            "e_air": 2.0,
            "rms_db": -20.0,
            "click_rate": 0.0,
            "spectral_flatness": 0.02,
            "hf_concentration": 0.55,
            "hf_stability": 0.78,
            "presence_db": -10.0,
            "hf_presence_db": -8.0,
        }
        bad_boomy = {
            **good_whisper,
            "periodic": 45.0,
            "cent": 600.0,
            "e_low": 90.0,
            "e_pres": 1.0,
            "e_hf": 0.5,
        }
        self.assertGreater(
            voice_evaluation.score_candidate(whisper_spec, good_whisper),
            voice_evaluation.score_candidate(whisper_spec, bad_boomy),
        )

        male_spec = next(s for s in tune_voices.PRESET_SPECS if s.name == "deep_male")
        good_male = {
            "dur": 5.8,
            "yin_f0": 100.0,
            "cep_f0": 98.0,
            "iqr_st": 3.8,
            "periodic": 25.0,
            "cent": 1500.0,
            "roll": 2800.0,
            "e_low": 55.0,
            "e_mid": 25.0,
            "e_pres": 18.0,
            "e_hf": 2.0,
            "e_air": 0.2,
            "rms_db": -17.0,
            "click_rate": 0.0,
            "spectral_flatness": 0.001,
            "hf_concentration": 0.65,
            "hf_stability": 0.76,
            "presence_db": -8.0,
            "hf_presence_db": -8.0,
        }
        high_male = {**good_male, "yin_f0": 185.0, "cep_f0": 185.0}
        self.assertGreater(
            voice_evaluation.score_candidate(male_spec, good_male),
            voice_evaluation.score_candidate(male_spec, high_male),
        )
        self.assertEqual(voice_evaluation.artifact_penalty(good_male), 0.0)
        self.assertEqual(voice_evaluation.muffle_penalty(good_male), 0.0)
        for artifact in (
            {"click_rate": 0.5},
            {"spectral_flatness": 0.12},
            {"hf_concentration": 0.97},
            {"hf_stability": 0.96},
        ):
            bad = {**good_male, **artifact}
            self.assertGreater(voice_evaluation.artifact_penalty(bad), 0.0)
            self.assertLess(
                voice_evaluation.score_candidate(male_spec, bad),
                voice_evaluation.score_candidate(male_spec, good_male),
            )
        muffled = {**good_male, "presence_db": -30.0}
        self.assertGreater(voice_evaluation.muffle_penalty(muffled), 0.0)
        self.assertLess(
            voice_evaluation.score_candidate(male_spec, muffled),
            voice_evaluation.score_candidate(male_spec, good_male),
        )
        hollow = {**good_male, "hf_presence_db": -24.0}
        self.assertGreater(voice_evaluation.muffle_penalty(hollow), 0.0)
        self.assertLess(
            voice_evaluation.score_candidate(male_spec, hollow),
            voice_evaluation.score_candidate(male_spec, good_male),
        )

    def test_girl_reference_voice_matches_preset_parameters(self) -> None:
        import soundfile as sf

        from speech_dispatcher import tune_voices

        spec = next(s for s in tune_voices.PRESET_SPECS if s.name == "girl")
        wav, sr = sf.read(REPO_ROOT / "speech_dispatcher" / "voices" / "girl.wav", dtype="float32")
        metrics = voice_evaluation.measure_audio(wav, sr)
        self.assertAlmostEqual(spec.f0_target, 348.0)
        self.assertLessEqual(abs(metrics["cep_f0"] - spec.f0_target), spec.f0_tol)
        self.assertGreaterEqual(metrics["cent"], spec.cent_min)
        self.assertLessEqual(metrics["cent"], spec.cent_max)
        self.assertLessEqual(metrics["e_low"], spec.e_low_max)
        self.assertEqual(voice_evaluation.muffle_penalty(metrics), 0.0)
        self.assertEqual(voice_evaluation.artifact_penalty(metrics), 0.0)

    def test_evaluate_reference_audio_restores_then_runs_aadd_and_reports(self) -> None:
        import numpy as np
        import soundfile as sf

        metrics = {
            "dur": 5.8,
            "yin_f0": 100.0,
            "cep_f0": 98.0,
            "iqr_st": 3.8,
            "periodic": 25.0,
            "cent": 1500.0,
            "roll": 2800.0,
            "e_low": 55.0,
            "e_mid": 25.0,
            "e_pres": 18.0,
            "e_hf": 2.0,
            "e_air": 0.2,
            "rms_db": -17.0,
            "click_rate": 0.0,
            "spectral_flatness": 0.001,
            "hf_concentration": 0.65,
            "hf_stability": 0.76,
            "presence_db": -8.0,
            "hf_presence_db": -8.0,
        }
        events: list[tuple[Any, ...]] = []

        def fake_aadd(path: Path, *, detector: Any = None) -> dict[str, Any]:
            events.append(("aadd", Path(path).name, Path(path).is_file()))
            if len(events) == 1:
                return {"available": True, "detected": {"noise": 0.9}}
            return {"available": True, "detected": {}}

        def fake_evaluate(upscaler: Any, spec: Any, wav: Any, sample_rate: int) -> Any:
            events.append(("evaluate", sample_rate, spec))
            return np.full_like(wav, 0.25), 48000, metrics, 7.5

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "ref.wav"
            output = Path(tmp) / "restored.wav"
            sf.write(source, np.zeros(4800, dtype=np.float32), 24000)
            with (
                patch.object(voice_evaluation, "diagnose_audio_aadd", side_effect=fake_aadd),
                patch.object(voice_evaluation, "evaluate_audio", side_effect=fake_evaluate),
            ):
                result = voice_evaluation.evaluate_reference_audio(
                    source, upscaler=object(), spec=None, output_wav=output
                )
            self.assertEqual(
                events,
                [
                    ("aadd", "ref.wav", True),
                    ("evaluate", 24000, None),
                    ("aadd", "restored.wav", True),
                ],
            )
            self.assertTrue(output.is_file())
            restored, sample_rate = sf.read(output, dtype="float32")
            self.assertEqual(sample_rate, 48000)
            np.testing.assert_allclose(restored, np.full_like(restored, 0.25), atol=1e-4)
        self.assertEqual(result.mode, "reference")
        self.assertEqual(result.score, 7.5)
        self.assertEqual(result.artifact, 0.0)
        self.assertEqual(result.muffle, 0.0)
        self.assertEqual(result.output_wav, output)
        self.assertTrue(any("AADD（AudioSR適用前）" in item for item in result.warnings))
        self.assertFalse(any("AADD（AudioSR適用後）" in item for item in result.warnings))

    def test_evaluate_styled_voice_synthesizes_and_checks_both_aadd_stages(self) -> None:
        import numpy as np

        metrics = {
            "dur": 5.8,
            "yin_f0": 100.0,
            "cep_f0": 98.0,
            "iqr_st": 3.8,
            "periodic": 25.0,
            "cent": 1500.0,
            "roll": 2800.0,
            "e_low": 55.0,
            "e_mid": 25.0,
            "e_pres": 18.0,
            "e_hf": 2.0,
            "e_air": 0.2,
            "rms_db": -17.0,
            "click_rate": 0.0,
            "spectral_flatness": 0.001,
            "hf_concentration": 0.65,
            "hf_stability": 0.76,
            "presence_db": -8.0,
            "hf_presence_db": -8.0,
        }
        cfg = ServerConfig.from_dict(
            {
                "voices": {
                    "girl": {
                        "style_caption": "明るく話す",
                        "text_prefix": "[cheerful]",
                    }
                }
            }
        )
        events: list[tuple[Any, ...]] = []

        def fake_aadd(path: Path, *, detector: Any = None) -> dict[str, Any]:
            events.append(("aadd", Path(path).name, Path(path).is_file()))
            return {"available": True, "detected": {"hiss": 0.5} if len(events) == 1 else {}}

        def fake_evaluate(upscaler: Any, spec: Any, wav: Any, sample_rate: int) -> Any:
            events.append(("evaluate", sample_rate, float(wav[0])))
            return np.full_like(wav, 0.1), 48000, metrics, -1.25

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "styled.wav"
            with (
                patch.object(
                    voice_evaluation,
                    "synthesize_profile_audio",
                    return_value=(np.array([0.4], dtype=np.float32), 24000),
                ) as synth,
                patch.object(voice_evaluation, "diagnose_audio_aadd", side_effect=fake_aadd),
                patch.object(voice_evaluation, "evaluate_audio", side_effect=fake_evaluate),
            ):
                result = voice_evaluation.evaluate_styled_voice(
                    cfg, "girl", upscaler=object(), output_wav=output
                )
            synth.assert_called_once_with(
                cfg, cfg.voices["girl"], text=voice_evaluation.DEFAULT_VERIFY_TEXT
            )
            self.assertEqual([event[0] for event in events], ["aadd", "evaluate", "aadd"])
            self.assertEqual(events[0][2], True)
            self.assertEqual(events[1][0:2], ("evaluate", 24000))
            self.assertAlmostEqual(events[1][2], 0.4, places=5)
            self.assertEqual(events[2][1], "styled.wav")
            self.assertEqual(events[2][2], True)
            self.assertTrue(output.is_file())
        self.assertEqual(result.mode, "styled")
        self.assertEqual(result.score, -1.25)
        self.assertTrue(any("hiss" in item for item in result.warnings))

    def test_synthesize_profile_audio_applies_profile_and_runtime_settings(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeRuntime:
            def synthesize(self, request: Any, log_fn: Any = None) -> Any:
                captured["request"] = request
                return SimpleNamespace(
                    audio=torch.full((1, 8), 0.5, dtype=torch.float32),
                    sample_rate=24000,
                )

        class _FakeInferenceRuntime:
            @classmethod
            def from_key(cls, key: Any) -> _FakeRuntime:
                captured["key"] = key
                return _FakeRuntime()

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "model.pt"
            checkpoint_path.write_bytes(b"fake checkpoint")
            cfg = ServerConfig.from_dict(
                {
                    "checkpoint": str(checkpoint_path),
                    "t_schedule_mode": "sway",
                    "num_steps": 12,
                    "cfg_guidance_mode": "alternating",
                    "cfg_scale_text": 2.5,
                    "cfg_scale_speaker": 4.5,
                    "cfg_scale_voice": 3.5,
                    "cfg_scale_style": 6.5,
                    "rf_cuda_graph": False,
                    "mf_cuda_graph": False,
                    "trim_tail": False,
                    "model_device": "cpu",
                    "voices": {
                        "girl": {
                            "ref_wav": "voices/girl.wav",
                            "style_caption": "明るく話す",
                            "text_prefix": "[cheerful]",
                            "text_suffix": "",
                            "duration_scale": 0.95,
                            "seed": 42,
                        }
                    },
                },
                base_dir=Path(tmp),
            )
            fake_module = SimpleNamespace(
                InferenceRuntime=_FakeInferenceRuntime,
                RuntimeKey=lambda **kwargs: SimpleNamespace(**kwargs),
                SamplingRequest=lambda **kwargs: SimpleNamespace(**kwargs),
                default_runtime_device=lambda: "cpu",
                download_hf_checkpoint=lambda repo: "/tmp/fake-checkpoint.pt",
            )
            with (
                patch.dict(sys.modules, {"irodori_tts.inference_runtime": fake_module}),
                patch.object(
                    voice_evaluation, "_requires_low_vram_serialization", return_value=False
                ),
            ):
                wav, sample_rate = voice_evaluation.synthesize_profile_audio(
                    cfg, cfg.voices["girl"], text="本文です。", seed=99
                )
        self.assertEqual(sample_rate, 24000)
        self.assertAlmostEqual(float(wav[0]), 0.5)
        key = captured["key"]
        self.assertEqual(key.checkpoint, str(checkpoint_path.resolve()))
        self.assertEqual(key.model_device, "cpu")
        self.assertEqual(key.model_precision, "fp32")
        request = captured["request"]
        self.assertEqual(request.text, "[cheerful]本文です。")
        self.assertEqual(request.style_caption, "明るく話す")
        self.assertEqual(request.ref_wav, str((Path(tmp) / "voices" / "girl.wav").resolve()))
        self.assertEqual(request.duration_scale, 0.95)
        self.assertEqual(request.seed, 42)
        self.assertEqual(request.cfg_scale_text, 2.5)
        self.assertEqual(request.cfg_scale_speaker, 4.5)
        self.assertEqual(request.cfg_scale_voice, 3.5)
        self.assertEqual(request.cfg_scale_style, 6.5)
        self.assertEqual(request.cfg_scale_tag, 5.5)
        self.assertEqual(request.t_schedule_mode, "sway")
        self.assertEqual(request.num_steps, 12)
        self.assertEqual(request.cfg_guidance_mode, "alternating")
        self.assertFalse(request.rf_cuda_graph)
        self.assertFalse(request.mf_cuda_graph)
        self.assertFalse(request.trim_tail)

    def test_evaluate_voice_profile_validates_mode_and_reference_source(self) -> None:
        cfg = ServerConfig.from_dict({"voices": {"default": {}}})
        with self.assertRaisesRegex(ValueError, "Unknown evaluation mode"):
            voice_evaluation.evaluate_voice_profile(cfg, "default", "other", upscaler=object())
        with self.assertRaisesRegex(ValueError, "ref_wav"):
            voice_evaluation.evaluate_voice_profile(cfg, "default", "reference", upscaler=object())
        with self.assertRaisesRegex(ValueError, "Unknown voice profile"):
            voice_evaluation.evaluate_voice_profile(cfg, "missing", "styled", upscaler=object())

    def test_tune_voices_measure_audio_detects_clicks_and_metallic_artifacts(self) -> None:
        import numpy as np

        sr = 48000
        t = np.arange(sr * 2) / sr
        f0 = 150.0 + 20.0 * np.sin(2 * np.pi * 1.3 * t)
        phase = 2 * np.pi * np.cumsum(f0) / sr
        clean = np.zeros_like(t)
        for k in range(1, 25):
            amp = 0.08 / (k**0.6) * (0.5 + 0.5 * np.sin(2 * np.pi * (0.7 + 0.1 * k) * t + k))
            clean += amp * np.sin(k * phase)
        clean = (clean * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * t) ** 2)).astype(np.float32)

        clean_metrics = voice_evaluation.measure_audio(clean, sr)
        self.assertEqual(clean_metrics["click_rate"], 0.0)
        self.assertEqual(voice_evaluation.artifact_penalty(clean_metrics), 0.0)
        self.assertEqual(voice_evaluation.muffle_penalty(clean_metrics), 0.0)

        from scipy import signal

        dull = signal.sosfiltfilt(
            signal.butter(4, 2000.0, btype="low", fs=sr, output="sos"), clean
        ).astype(np.float32)
        dull_metrics = voice_evaluation.measure_audio(dull, sr)
        self.assertLess(dull_metrics["presence_db"], clean_metrics["presence_db"] - 6.0)
        self.assertLess(dull_metrics["hf_presence_db"], clean_metrics["hf_presence_db"] - 6.0)
        self.assertGreater(voice_evaluation.muffle_penalty(dull_metrics), 0.0)

        clicky = clean.copy()
        clicky[sr] += 0.2
        click_metrics = voice_evaluation.measure_audio(clicky, sr)
        self.assertGreater(click_metrics["click_rate"], 0.0)
        self.assertGreater(voice_evaluation.artifact_penalty(click_metrics), 0.0)

        rng = np.random.default_rng(1)
        noisy = clean + 0.03 * rng.normal(size=len(clean)).astype(np.float32)
        noise_metrics = voice_evaluation.measure_audio(noisy, sr)
        self.assertGreater(noise_metrics["spectral_flatness"], clean_metrics["spectral_flatness"])
        self.assertGreater(voice_evaluation.artifact_penalty(noise_metrics), 0.0)

        metallic = (
            clean
            + 0.06 * np.sin(2 * np.pi * 3100 * t).astype(np.float32)
            + 0.05 * np.sin(2 * np.pi * 4700 * t).astype(np.float32)
        )
        metallic_metrics = voice_evaluation.measure_audio(metallic, sr)
        self.assertGreater(metallic_metrics["hf_concentration"], 0.88)
        self.assertGreater(metallic_metrics["hf_stability"], 0.88)
        self.assertGreater(voice_evaluation.artifact_penalty(metallic_metrics), 0.0)

    def test_tune_voices_rejects_invalid_cli_before_loading_model(self) -> None:
        from speech_dispatcher import tune_voices

        with self.assertRaisesRegex(ValueError, "--apply"):
            tune_voices.main(["--audit-only", "--apply"])
        with self.assertRaisesRegex(ValueError, "Unknown voice profile"):
            tune_voices.main(["--audit-only", "--voices", "missing"])
        with self.assertRaisesRegex(ValueError, "Unknown preset spec"):
            tune_voices.main(["--voices", "missing"])
        with self.assertRaisesRegex(ValueError, "positive"):
            tune_voices.main(["--candidates", "0"])
        with self.assertRaisesRegex(ValueError, "--verify-text"):
            tune_voices.main(["--verify-text", "   "])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            tune_voices.main(["--cfg-scale-text", "nan"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            tune_voices.main(["--cfg-scale-voice", "-1"])

    def test_tune_voices_list_presets(self) -> None:
        from speech_dispatcher import tune_voices

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = tune_voices.main(["--list-presets"])
        self.assertEqual(rc, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), len(tune_voices.PRESET_SPECS))
        for spec, line in zip(tune_voices.PRESET_SPECS, lines, strict=True):
            self.assertTrue(line.startswith(f"{spec.name}: "), line)
        with self.assertRaisesRegex(ValueError, "--list-presets"):
            tune_voices.main(["--list-presets", "--voices", "default"])
        with self.assertRaisesRegex(ValueError, "--list-presets"):
            tune_voices.main(["--list-presets", "--apply"])

    def test_tune_voices_select_voice_names(self) -> None:
        from speech_dispatcher import tune_voices

        cfg = ServerConfig.from_dict({"voices": {"default": {}, "custom": {}}})
        parser = tune_voices.build_parser()
        self.assertEqual(tune_voices.select_voice_names(parser.parse_args([]), cfg), ["default"])
        self.assertEqual(
            tune_voices.select_voice_names(parser.parse_args(["--audit-only"]), cfg),
            ["default", "custom"],
        )
        self.assertEqual(
            tune_voices.select_voice_names(
                parser.parse_args(["--voices", "default", "default"]), cfg
            ),
            ["default"],
        )
        empty_cfg = ServerConfig.from_dict({"voices": {"custom": {}}})
        with self.assertRaisesRegex(ValueError, "No voice presets selected"):
            tune_voices.select_voice_names(parser.parse_args([]), empty_cfg)

    def test_tune_voices_runtime_kwargs_reflect_config(self) -> None:
        from speech_dispatcher import tune_voices

        cfg = ServerConfig.from_dict(
            {
                "t_schedule_mode": "sway",
                "num_steps": 12,
                "cfg_guidance_mode": "alternating",
                "rf_cuda_graph": False,
                "mf_cuda_graph": False,
                "trim_tail": False,
            }
        )
        self.assertEqual(
            tune_voices._request_runtime_kwargs(cfg),
            {
                "t_schedule_mode": "sway",
                "num_steps": 12,
                "cfg_guidance_mode": "alternating",
                "rf_cuda_graph": False,
                "mf_cuda_graph": False,
                "trim_tail": False,
            },
        )

    def test_tune_voices_audiosr_cli_defaults_and_validation(self) -> None:
        from speech_dispatcher import tune_voices

        parser = tune_voices.build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.audiosr_model, "speech")
        self.assertEqual(args.audiosr_device, "auto")
        self.assertEqual(args.audiosr_steps, 50)
        self.assertEqual(args.audiosr_sampler, "ddim")
        self.assertEqual(args.audiosr_guidance_scale, 3.5)
        self.assertEqual(args.audiosr_seed, 42)
        self.assertEqual(args.audiosr_lowpass_hz, 12000.0)
        self.assertEqual(args.audiosr_calibration, "off")
        with self.assertRaisesRegex(ValueError, "between 1 and 1000"):
            tune_voices.main(["--audiosr-steps", "0"])
        with self.assertRaisesRegex(ValueError, "--audiosr-device"):
            tune_voices.main(["--audiosr-device", "  "])
        for bad in (
            ["--audiosr-model", "other"],
            ["--audiosr-sampler", "euler"],
            ["--audiosr-guidance-scale", "-1"],
            ["--audiosr-guidance-scale", "nan"],
            ["--audiosr-lowpass-hz", "0"],
            ["--audiosr-lowpass-hz", "24000"],
            ["--audiosr-lowpass-hz", "nan"],
        ):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(bad)
        with self.assertRaisesRegex(ValueError, "ddim_steps"):
            tune_voices.AudioSRUpscaler(ddim_steps=0)
        with self.assertRaisesRegex(ValueError, "guidance_scale"):
            tune_voices.AudioSRUpscaler(guidance_scale=float("inf"))
        with self.assertRaisesRegex(ValueError, "seed"):
            tune_voices.AudioSRUpscaler(seed=True)  # type: ignore[arg-type]
        for bad_lowpass in (0.0, 24000.0, float("nan"), True):
            with self.subTest(lowpass_hz=bad_lowpass):
                with self.assertRaisesRegex(ValueError, "lowpass_hz"):
                    tune_voices.AudioSRUpscaler(lowpass_hz=bad_lowpass)  # type: ignore[arg-type]
        for bad_calibration in ("", "  "):
            with self.subTest(calibration=bad_calibration):
                with self.assertRaisesRegex(ValueError, "calibration"):
                    tune_voices.AudioSRUpscaler(calibration=bad_calibration)
        with self.assertRaisesRegex(FileNotFoundError, "calibration file not found"):
            tune_voices.AudioSRUpscaler(calibration="/nonexistent/calibration.pt")
        self.assertTrue(voice_evaluation._requires_low_vram_serialization("cuda", "cpu"))
        self.assertTrue(voice_evaluation._requires_low_vram_serialization("cpu", "cuda:1"))
        self.assertFalse(voice_evaluation._requires_low_vram_serialization("cpu", "cpu"))
        self.assertFalse(voice_evaluation._requires_low_vram_serialization("mps", "cpu"))

    def test_tune_voices_validates_local_audiosr_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "AudioSR repository not found"):
                voice_evaluation._validate_audiosr_repo(root)
            package = root / "audiosr"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            self.assertEqual(voice_evaluation._validate_audiosr_repo(root), root.resolve())

    def test_audiosr_upscaler_loads_once_and_processes_48k_audio(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        events: list[tuple[Any, ...]] = []

        class _FakeModel:
            def cpu(self) -> _FakeModel:
                return self

            def to(self, device: Any) -> _FakeModel:
                return self

        model = _FakeModel()

        def fake_build_model(*, model_name: str, device: str) -> object:
            events.append(("build", model_name, device))
            return model

        def fake_super_resolution_batch(
            actual_model: Any,
            waveforms: list[Any],
            *,
            seed: int,
            ddim_steps: int,
            guidance_scale: float,
            sampler: str,
        ) -> list[Any]:
            events.append(
                (
                    "batch",
                    actual_model,
                    seed,
                    ddim_steps,
                    guidance_scale,
                    sampler,
                    [wav.copy() for wav in waveforms],
                )
            )
            return [wav + 0.5 for wav in waveforms]

        upscaler = tune_voices.AudioSRUpscaler(
            model_name="speech",
            device="cpu",
            ddim_steps=20,
            sampler="dpmpp2m",
            guidance_scale=2.5,
            seed=7,
            calibration="off",
        )
        with patch.object(
            voice_evaluation,
            "_load_audiosr_components",
            return_value=(fake_build_model, fake_super_resolution_batch),
        ):
            out1, rate1 = upscaler.upscale(np.full(256, 0.1, dtype=np.float32), 48000)
            out2, rate2 = upscaler.upscale(np.full(128, 0.3, dtype=np.float32), 48000)
        self.assertEqual(rate1, 48000)
        self.assertEqual(rate2, 48000)
        np.testing.assert_allclose(out1, np.full(256, 0.6), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out2, np.full(128, 0.8), rtol=1e-6, atol=1e-6)
        self.assertEqual(out1.dtype, np.float32)
        self.assertEqual(events[0], ("build", "speech", "cpu"))
        self.assertEqual(events[1][0], "batch")
        self.assertIs(events[1][1], model)
        self.assertEqual(events[1][2:6], (7, 20, 2.5, "dpmpp2m"))
        self.assertEqual(len(events), 3)

    def test_audiosr_upscaler_lowpasses_before_super_resolution(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        sr = 48000
        t = np.arange(sr // 10) / sr
        waveform = (np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 16000 * t)).astype(np.float32)
        captured: dict[str, Any] = {}

        def fake_super_resolution_batch(
            model: Any, waveforms: list[Any], **kwargs: Any
        ) -> list[Any]:
            captured["input"] = waveforms[0].copy()
            return [waveforms[0]]

        upscaler = tune_voices.AudioSRUpscaler(calibration="off")

        class _FakeModel:
            def cpu(self) -> _FakeModel:
                return self

            def to(self, device: Any) -> _FakeModel:
                return self

        with patch.object(
            voice_evaluation,
            "_load_audiosr_components",
            return_value=(lambda **kwargs: _FakeModel(), fake_super_resolution_batch),
        ):
            restored, rate = upscaler.upscale(waveform, sr)

        self.assertEqual(rate, 48000)
        self.assertEqual(len(captured["input"]), len(waveform))
        self.assertEqual(len(restored), len(waveform))

        def tone_amplitude(samples: Any, frequency: float) -> float:
            time = np.arange(len(samples)) / sr
            projection = np.mean(samples * np.exp(-2j * np.pi * frequency * time))
            return float(abs(projection) * 2.0)

        original_low = tone_amplitude(waveform[200:-200], 1000.0)
        original_high = tone_amplitude(waveform[200:-200], 16000.0)
        filtered = captured["input"][200:-200]
        filtered_low = tone_amplitude(filtered, 1000.0)
        filtered_high = tone_amplitude(filtered, 16000.0)
        self.assertGreater(filtered_low, original_low * 0.9)
        self.assertLess(filtered_high, original_high * 0.01)

    def test_audiosr_upscaler_applies_calibration_to_lowpassed_source(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        sr = 48000
        t = np.arange(sr // 10) / sr
        waveform = (np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 16000 * t)).astype(np.float32)
        captured: dict[str, Any] = {}

        class _FakeModel:
            def cpu(self) -> _FakeModel:
                return self

            def to(self, device: Any) -> _FakeModel:
                return self

        def fake_super_resolution_batch(
            model: Any, waveforms: list[Any], **kwargs: Any
        ) -> list[Any]:
            captured["input"] = waveforms[0].copy()
            return [np.full_like(waveforms[0], 0.4)]

        fake_calibration_module = SimpleNamespace(
            apply_calibration=lambda restored, source, model: restored * 0.5
        )
        calibration_model = object()
        with (
            patch.object(
                voice_evaluation,
                "_load_audiosr_components",
                return_value=(lambda **kwargs: _FakeModel(), fake_super_resolution_batch),
            ),
            patch.object(
                voice_evaluation,
                "_load_audiosr_calibration",
                return_value=(fake_calibration_module, calibration_model),
            ) as load_calibration,
        ):
            restored, rate = tune_voices.AudioSRUpscaler(calibration="bundled").upscale(
                waveform, sr
            )

        load_calibration.assert_called_once_with("bundled")
        self.assertEqual(rate, 48000)
        np.testing.assert_allclose(restored, np.full_like(waveform, 0.2), atol=1e-6)
        # The source handed to calibration is the low-passed waveform AudioSR saw.
        self.assertLess(
            float(np.max(np.abs(captured["input"] - waveform))),
            float(np.max(np.abs(waveform))),
        )
        with self.assertRaisesRegex(RuntimeError, "Calibration source shape"):
            voice_evaluation._apply_audiosr_calibration(
                fake_calibration_module,
                calibration_model,
                np.zeros(10, dtype=np.float32),
                np.zeros(5, dtype=np.float32),
            )

    def test_audiosr_upscaler_calibration_fails_loudly_on_bad_output(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        class _FakeModel:
            def cpu(self) -> _FakeModel:
                return self

            def to(self, device: Any) -> _FakeModel:
                return self

        def fake_super_resolution_batch(
            model: Any, waveforms: list[Any], **kwargs: Any
        ) -> list[Any]:
            return [np.full_like(waveforms[0], 0.4)]

        bad_modules = (
            SimpleNamespace(apply_calibration=lambda r, s, m: r[:-1]),  # shape error
            SimpleNamespace(
                apply_calibration=lambda r, s, m: r * float("nan"),
            ),  # non-finite
        )
        for module in bad_modules:
            with (
                patch.object(
                    voice_evaluation,
                    "_load_audiosr_components",
                    return_value=(lambda **kwargs: _FakeModel(), fake_super_resolution_batch),
                ),
                patch.object(
                    voice_evaluation, "_load_audiosr_calibration", return_value=(module, object())
                ),
                self.assertRaisesRegex(RuntimeError, "calibration"),
            ):
                tune_voices.AudioSRUpscaler(calibration="bundled").upscale(
                    np.full(480, 0.1, dtype=np.float32), 48000
                )

    def test_audiosr_bundled_calibration_tempering_overshoot(self) -> None:
        import numpy as np

        sr = 48000
        t = np.arange(sr) / sr
        source = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
        restored = (source + 0.2 * np.sin(2 * np.pi * 14000 * t)).astype(np.float32)
        module, model = voice_evaluation._load_audiosr_calibration("bundled")
        calibrated = voice_evaluation._apply_audiosr_calibration(module, model, restored, source)
        freqs = np.fft.rfftfreq(sr, d=1 / sr)
        before = np.abs(np.fft.rfft(restored))
        after = np.abs(np.fft.rfft(calibrated))
        high = (freqs >= 12000) & (freqs < 16000)
        low = (freqs >= 900) & (freqs < 1100)
        self.assertTrue(np.all(np.isfinite(calibrated)))
        self.assertLess(float(np.sum(after[high] ** 2)), 0.5 * float(np.sum(before[high] ** 2)))
        ratio = float(np.sum(after[low] ** 2)) / float(np.sum(before[low] ** 2))
        self.assertGreater(ratio, 0.8)
        self.assertLess(ratio, 1.2)

    def test_audiosr_upscaler_resamples_non_48k_input(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        captured: dict[str, int] = {}

        def fake_super_resolution_batch(
            model: Any, waveforms: list[Any], **kwargs: Any
        ) -> list[Any]:
            captured["length"] = len(waveforms[0])
            return [waveforms[0]]

        upscaler = tune_voices.AudioSRUpscaler(calibration="off")

        class _FakeModel:
            def cpu(self) -> _FakeModel:
                return self

            def to(self, device: Any) -> _FakeModel:
                return self

        with patch.object(
            voice_evaluation,
            "_load_audiosr_components",
            return_value=(lambda **kwargs: _FakeModel(), fake_super_resolution_batch),
        ):
            restored, rate = upscaler.upscale(np.zeros(2400, dtype=np.float32), 24000)
        self.assertEqual(rate, 48000)
        self.assertEqual(captured["length"], 4800)
        self.assertEqual(len(restored), 4800)

    def test_audiosr_upscaler_fails_loudly_on_bad_input_or_result(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        upscaler = tune_voices.AudioSRUpscaler(calibration="off")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            upscaler.upscale(np.zeros(4, dtype=np.float32), 0)
        with self.assertRaisesRegex(ValueError, "mono"):
            upscaler.upscale(np.zeros((2, 4), dtype=np.float32), 48000)
        with self.assertRaisesRegex(ValueError, "at least one"):
            upscaler.upscale(np.zeros(0, dtype=np.float32), 48000)
        with self.assertRaisesRegex(ValueError, "finite"):
            upscaler.upscale(np.array([0.0, np.nan], dtype=np.float32), 48000)

        bad_results = (
            ([np.zeros(3, dtype=np.float32)], "changed the audio length"),
            ([np.array([0.0, np.nan], dtype=np.float32)], "non-finite"),
            ([], "unexpected result container"),
        )

        class _FakeModel:
            def cpu(self) -> _FakeModel:
                return self

            def to(self, device: Any) -> _FakeModel:
                return self

        def make_loader(results: list[Any]) -> Any:
            def load() -> tuple[Any, Any]:
                return (
                    lambda **kwargs: _FakeModel(),
                    lambda *args, **kwargs: results,
                )

            return load

        for results, pattern in bad_results:
            upscaler = tune_voices.AudioSRUpscaler(calibration="off")
            with (
                patch.object(
                    voice_evaluation,
                    "_load_audiosr_components",
                    side_effect=make_loader(results),
                ),
                self.assertRaisesRegex(RuntimeError, pattern),
            ):
                upscaler.upscale(np.zeros(2, dtype=np.float32), 48000)

        with (
            patch.object(
                voice_evaluation,
                "_load_audiosr_components",
                return_value=(lambda **kwargs: object(), lambda *args, **kwargs: []),
            ),
            self.assertRaisesRegex(RuntimeError, "non-movable model"),
        ):
            tune_voices.AudioSRUpscaler(calibration="off").upscale(
                np.zeros(2, dtype=np.float32), 48000
            )

    def test_audiosr_upscaler_parks_and_wakes_gpu_weights(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        events: list[tuple[Any, ...]] = []

        class _FakeModel:
            def cpu(self) -> _FakeModel:
                events.append(("cpu",))
                return self

            def to(self, device: Any) -> _FakeModel:
                events.append(("to", str(device)))
                return self

        def fake_super_resolution_batch(
            model: Any, waveforms: list[Any], **kwargs: Any
        ) -> list[Any]:
            events.append(("batch",))
            return waveforms

        upscaler = tune_voices.AudioSRUpscaler(device="cuda:0", calibration="off")
        with (
            patch.object(
                voice_evaluation,
                "_load_audiosr_components",
                return_value=(lambda **kwargs: _FakeModel(), fake_super_resolution_batch),
            ),
            patch.object(
                voice_evaluation,
                "_release_device_cache",
                side_effect=lambda device: events.append(("release", str(device))),
            ),
        ):
            upscaler.park_weights()
            self.assertEqual(events, [])
            upscaler.upscale(np.array([0.1], dtype=np.float32), 48000)
            upscaler.park_weights()
            upscaler.park_weights()
            upscaler.upscale(np.array([0.2], dtype=np.float32), 48000)
        self.assertEqual(
            events,
            [
                ("batch",),
                ("cpu",),
                ("release", "cuda:0"),
                ("to", "cuda:0"),
                ("batch",),
            ],
        )

    def test_tune_voices_super_resolves_before_measuring_and_scoring(self) -> None:
        import numpy as np

        from speech_dispatcher import tune_voices

        events: list[tuple[Any, ...]] = []

        class _FakeUpscaler:
            def upscale(self, wav: Any, sample_rate: int) -> tuple[Any, int]:
                events.append(("upscale", sample_rate, float(wav[0])))
                return np.array([wav[0] + 1.0], dtype=np.float32), 48000

        def fake_measure_audio(wav: Any, sr: int) -> dict[str, float]:
            events.append(("measure", sr, float(wav[0])))
            return {"duration": 1.0}

        def fake_score_candidate(spec: Any, metrics: dict[str, float]) -> float:
            events.append(("score", metrics["duration"]))
            return 2.5

        spec = tune_voices.PRESET_SPECS[0]
        with (
            patch.object(voice_evaluation, "measure_audio", side_effect=fake_measure_audio),
            patch.object(voice_evaluation, "score_candidate", side_effect=fake_score_candidate),
        ):
            wav, sr, metrics, score = voice_evaluation.evaluate_audio(
                _FakeUpscaler(), spec, np.array([1.0], dtype=np.float32), 24000
            )
        self.assertEqual([event[0] for event in events], ["upscale", "measure", "score"])
        self.assertEqual(events[0], ("upscale", 24000, 1.0))
        self.assertEqual(events[1], ("measure", 48000, 2.0))
        self.assertEqual(events[2], ("score", 1.0))
        self.assertEqual(sr, 48000)
        self.assertEqual(float(wav[0]), 2.0)
        self.assertEqual(metrics, {"duration": 1.0})
        self.assertEqual(score, 2.5)

    def test_tune_voices_super_resolves_before_saving_ref_and_verify_wavs(self) -> None:
        import numpy as np
        import soundfile as sf

        from speech_dispatcher import tune_voices

        events: list[tuple[Any, ...]] = []

        class _FakeUpscaler:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def park_weights(self) -> None:
                events.append(("park",))

            def upscale(self, wav: Any, sample_rate: int) -> tuple[Any, int]:
                events.append(("upscale", sample_rate, round(float(wav[0]), 2)))
                return np.full_like(wav, -0.5, dtype=np.float32), 48000

        class _FakeRuntime:
            def __init__(self) -> None:
                self.calls = 0

            def synthesize(self, req: Any, log_fn: Any = None) -> Any:
                events.append(("synth",))
                self.calls += 1
                if self.calls == 1:
                    audios = [
                        torch.full((1, 32), 0.1, dtype=torch.float32),
                        torch.full((1, 32), 0.2, dtype=torch.float32),
                    ]
                    return SimpleNamespace(audios=audios, sample_rate=24000)
                audio = torch.full((1, 32), 0.3, dtype=torch.float32)
                return SimpleNamespace(audio=audio, sample_rate=24000)

        runtime = _FakeRuntime()

        class _FakeInferenceRuntime:
            @classmethod
            def from_key(cls, key: Any) -> _FakeRuntime:
                return runtime

        def fake_measure(wav: Any, sr: int) -> dict[str, float]:
            events.append(("measure", sr, round(float(wav[0]), 2)))
            return {
                "dur": 1.0,
                "yin_f0": 100.0,
                "cep_f0": 100.0,
                "iqr_st": 1.0,
                "periodic": 50.0,
                "cent": 1000.0,
                "e_low": 20.0,
                "e_pres": 20.0,
                "e_hf": 10.0,
                "e_air": 1.0,
                "rms_db": -20.0,
                "click_rate": 0.0,
                "spectral_flatness": 0.001,
                "hf_concentration": 0.65,
                "hf_stability": 0.76,
                "presence_db": -8.0,
                "hf_presence_db": -8.0,
            }

        def fake_score(spec: Any, metrics: dict[str, Any]) -> float:
            events.append(("score", metrics["dur"]))
            return 1.0

        cfg = ServerConfig.from_dict({"voices": {"default": {}}})
        runtime_keys: list[dict[str, Any]] = []

        def fake_runtime_key(**kwargs: Any) -> dict[str, Any]:
            runtime_keys.append(kwargs)
            return kwargs

        fake_runtime_module = SimpleNamespace(
            InferenceRuntime=_FakeInferenceRuntime,
            RuntimeKey=fake_runtime_key,
            SamplingRequest=lambda **kwargs: SimpleNamespace(**kwargs),
            default_runtime_device=lambda: "cuda",
            download_hf_checkpoint=lambda repo: "/tmp/fake-checkpoint.pt",
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "out"
            with (
                patch.dict(sys.modules, {"irodori_tts.inference_runtime": fake_runtime_module}),
                patch.object(tune_voices.ServerConfig, "load", return_value=cfg),
                patch.object(tune_voices, "_validate_audiosr_repo", return_value=Path(tmp)),
                patch.object(tune_voices, "AudioSRUpscaler", _FakeUpscaler),
                patch.object(voice_evaluation, "measure_audio", side_effect=fake_measure),
                patch.object(voice_evaluation, "score_candidate", side_effect=fake_score),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = tune_voices.main(
                        [
                            "--voices",
                            "default",
                            "--candidates",
                            "2",
                            "--output-dir",
                            str(output_dir),
                            "--no-grid",
                        ]
                    )
            self.assertEqual(rc, 0)
            self.assertIs(runtime_keys[0]["low_vram"], True)
            self.assertEqual(
                events,
                [
                    ("park",),
                    ("synth",),
                    ("upscale", 24000, 0.1),
                    ("measure", 48000, -0.5),
                    ("score", 1.0),
                    ("upscale", 24000, 0.2),
                    ("measure", 48000, -0.5),
                    ("score", 1.0),
                    ("park",),
                    ("synth",),
                    ("upscale", 24000, 0.3),
                    ("measure", 48000, -0.5),
                ],
            )
            for wav_path in (
                output_dir / "refs" / "default.wav",
                output_dir / "verify" / "default.wav",
            ):
                data, sr = sf.read(wav_path, dtype="float32")
                self.assertEqual(sr, 48000)
                self.assertEqual(len(data), 32)
                self.assertLess(float(np.max(data)), 0.0)
            summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["default"]["picked_seed"], 12000)
            self.assertEqual(summary["default"]["verify_metrics"]["dur"], 1.0)

    def test_tune_voices_rejects_muffled_candidates_regardless_of_score(self) -> None:
        import numpy as np
        import soundfile as sf

        from speech_dispatcher import tune_voices

        class _FakeUpscaler:
            def __init__(self, **kwargs: Any) -> None:
                pass

            def park_weights(self) -> None:
                pass

            def upscale(self, wav: Any, sample_rate: int) -> tuple[Any, int]:
                return np.asarray(wav, dtype=np.float32), 48000

        class _FakeRuntime:
            def __init__(self) -> None:
                self.calls = 0

            def synthesize(self, req: Any, log_fn: Any = None) -> Any:
                self.calls += 1
                if self.calls == 1:
                    audios = [
                        torch.full((1, 32), 0.1, dtype=torch.float32),
                        torch.full((1, 32), 0.9, dtype=torch.float32),
                    ]
                    return SimpleNamespace(audios=audios, sample_rate=24000)
                audio = torch.full((1, 32), 0.3, dtype=torch.float32)
                return SimpleNamespace(audio=audio, sample_rate=24000)

        runtime = _FakeRuntime()

        class _FakeInferenceRuntime:
            @classmethod
            def from_key(cls, key: Any) -> _FakeRuntime:
                return runtime

        good_metrics = {
            "dur": 5.0,
            "yin_f0": 200.0,
            "cep_f0": 200.0,
            "iqr_st": 3.0,
            "periodic": 60.0,
            "cent": 2000.0,
            "e_low": 20.0,
            "e_pres": 20.0,
            "e_hf": 10.0,
            "e_air": 1.0,
            "rms_db": -20.0,
            "click_rate": 0.0,
            "spectral_flatness": 0.001,
            "hf_concentration": 0.65,
            "hf_stability": 0.76,
            "presence_db": -8.0,
            "hf_presence_db": -8.0,
        }
        muffled_metrics = {**good_metrics, "presence_db": -30.0, "hf_presence_db": -30.0}

        def fake_measure(wav: Any, sr: int) -> dict[str, float]:
            return muffled_metrics if float(wav[0]) > 0.5 else good_metrics

        def fake_score(spec: Any, metrics: dict[str, Any]) -> float:
            # Give the muffled candidate a far higher acoustic score to prove
            # rejection does not depend on score ranking.
            return 100.0 if metrics["presence_db"] < -20.0 else 1.0

        cfg = ServerConfig.from_dict({"voices": {"default": {}}})
        fake_runtime_module = SimpleNamespace(
            InferenceRuntime=_FakeInferenceRuntime,
            RuntimeKey=lambda **kwargs: kwargs,
            SamplingRequest=lambda **kwargs: SimpleNamespace(**kwargs),
            default_runtime_device=lambda: "cuda",
            download_hf_checkpoint=lambda repo: "/tmp/fake-checkpoint.pt",
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "out"
            with (
                patch.dict(sys.modules, {"irodori_tts.inference_runtime": fake_runtime_module}),
                patch.object(tune_voices.ServerConfig, "load", return_value=cfg),
                patch.object(tune_voices, "_validate_audiosr_repo", return_value=Path(tmp)),
                patch.object(tune_voices, "AudioSRUpscaler", _FakeUpscaler),
                patch.object(voice_evaluation, "measure_audio", side_effect=fake_measure),
                patch.object(voice_evaluation, "score_candidate", side_effect=fake_score),
                patch.object(
                    tune_voices,
                    "diagnose_audio_aadd",
                    return_value={"available": False},
                ),
            ):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    rc = tune_voices.main(
                        [
                            "--voices",
                            "default",
                            "--candidates",
                            "2",
                            "--output-dir",
                            str(output_dir),
                            "--no-grid",
                        ]
                    )
            self.assertEqual(rc, 0)
            summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
            # The second (muffled) candidate had the higher score but was rejected.
            self.assertEqual(summary["default"]["picked_seed"], 12000)
            self.assertIn("rejected (muffled)", out.getvalue())
            data, sr = sf.read(output_dir / "refs" / "default.wav", dtype="float32")
            self.assertEqual(sr, 48000)
            self.assertTrue(np.all(np.isfinite(data)))
            self.assertGreater(float(np.max(np.abs(data))), 0.0)

            # If every candidate is muffled, fail loudly instead of picking one.
            runtime.calls = 0

            class _AllMuffledUpscaler(_FakeUpscaler):
                def upscale(self, wav: Any, sample_rate: int) -> tuple[Any, int]:
                    return np.asarray(wav, dtype=np.float32) * 0.0 + 0.9, 48000

            with (
                patch.dict(sys.modules, {"irodori_tts.inference_runtime": fake_runtime_module}),
                patch.object(tune_voices.ServerConfig, "load", return_value=cfg),
                patch.object(tune_voices, "_validate_audiosr_repo", return_value=Path(tmp)),
                patch.object(tune_voices, "AudioSRUpscaler", _AllMuffledUpscaler),
                patch.object(voice_evaluation, "measure_audio", side_effect=fake_measure),
                patch.object(voice_evaluation, "score_candidate", side_effect=fake_score),
                patch.object(
                    tune_voices,
                    "diagnose_audio_aadd",
                    return_value={"available": False},
                ),
            ):
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaisesRegex(RuntimeError, "rejected as muffled"),
                ):
                    tune_voices.main(
                        [
                            "--voices",
                            "default",
                            "--candidates",
                            "2",
                            "--output-dir",
                            str(Path(tmp) / "out2"),
                            "--no-grid",
                        ]
                    )

            # A clear reference whose verification turns muffled emits a loud
            # warning but does not reject the run or block --apply.
            runtime.calls = 0

            def fake_measure_verify_muffled(wav: Any, sr: int) -> dict[str, float]:
                return muffled_metrics if abs(float(wav[0]) - 0.3) < 1e-3 else good_metrics

            voices_dir = Path(tmp) / "voices"
            out3 = Path(tmp) / "out3"
            with (
                patch.dict(sys.modules, {"irodori_tts.inference_runtime": fake_runtime_module}),
                patch.object(tune_voices.ServerConfig, "load", return_value=cfg),
                patch.object(tune_voices, "_validate_audiosr_repo", return_value=Path(tmp)),
                patch.object(tune_voices, "AudioSRUpscaler", _FakeUpscaler),
                patch.object(
                    voice_evaluation, "measure_audio", side_effect=fake_measure_verify_muffled
                ),
                patch.object(voice_evaluation, "score_candidate", return_value=1.0),
                patch.object(tune_voices, "DEFAULT_VOICES_DIR", voices_dir),
                patch.object(
                    tune_voices,
                    "diagnose_audio_aadd",
                    return_value={"available": False},
                ),
            ):
                with contextlib.redirect_stdout(io.StringIO()) as out3_text:
                    rc3 = tune_voices.main(
                        [
                            "--voices",
                            "default",
                            "--candidates",
                            "2",
                            "--output-dir",
                            str(out3),
                            "--no-grid",
                            "--apply",
                        ]
                    )
            self.assertEqual(rc3, 0)
            self.assertIn("WARNING: [default] verification audio is muffled", out3_text.getvalue())
            self.assertIn(
                "WARNING: verification detected muffled audio for: default", out3_text.getvalue()
            )
            self.assertTrue((voices_dir / "default.wav").exists())
            summary3 = json.loads((out3 / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary3["default"]["verify_warning"], "muffled on verification")

            # AADD rejection happens before AudioSR too, so a degraded raw
            # candidate is skipped without upscaling it.
            runtime.calls = 0
            upscaled_values: list[float] = []

            class _RecordingUpscaler(_FakeUpscaler):
                def upscale(self, wav: Any, sample_rate: int) -> tuple[Any, int]:
                    upscaled_values.append(round(float(wav[0]), 2))
                    return super().upscale(wav, sample_rate)

            out4 = Path(tmp) / "out4"
            aadd_results = [
                {"available": True, "detected": {"noise": 1}},
                {"available": False},
                {"available": False},
            ]
            with (
                patch.dict(sys.modules, {"irodori_tts.inference_runtime": fake_runtime_module}),
                patch.object(tune_voices.ServerConfig, "load", return_value=cfg),
                patch.object(tune_voices, "_validate_audiosr_repo", return_value=Path(tmp)),
                patch.object(tune_voices, "AudioSRUpscaler", _RecordingUpscaler),
                patch.object(voice_evaluation, "measure_audio", return_value=good_metrics),
                patch.object(voice_evaluation, "score_candidate", return_value=1.0),
                patch.object(
                    tune_voices,
                    "diagnose_audio_aadd",
                    side_effect=aadd_results,
                ),
            ):
                with contextlib.redirect_stdout(io.StringIO()) as out4_text:
                    rc4 = tune_voices.main(
                        [
                            "--voices",
                            "default",
                            "--candidates",
                            "2",
                            "--output-dir",
                            str(out4),
                            "--no-grid",
                        ]
                    )
            self.assertEqual(rc4, 0)
            self.assertIn("rejected by AADD before AudioSR", out4_text.getvalue())
            self.assertNotIn(0.1, upscaled_values)
            self.assertEqual(upscaled_values, [0.9, 0.3])
            summary4 = json.loads((out4 / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary4["default"]["picked_seed"], 112000)

    def test_server_cli_overrides_and_check_config(self) -> None:
        from speech_dispatcher import server as spd_server

        parser = spd_server.build_parser()
        args = parser.parse_args(
            [
                "--config",
                str(REPO_ROOT / "speech_dispatcher" / "config.example.json"),
                "--codec-repo",
                "custom/codec",
                "--cfg-guidance-mode",
                "alternating",
                "--cfg-scale-text",
                "1.5",
                "--cfg-scale-speaker",
                "0",
                "--cfg-scale-voice",
                "2.5",
                "--cfg-scale-style",
                "3.5",
                "--no-pin-memory",
                "--no-rf-cuda-graph",
                "--no-mf-cuda-graph",
                "--no-trim-tail",
                "--warmup-text",
                "",
            ]
        )
        cfg = spd_server._load_config_with_overrides(args)
        self.assertEqual(cfg.codec_repo, "custom/codec")
        self.assertEqual(cfg.cfg_guidance_mode, "alternating")
        self.assertEqual(
            (cfg.cfg_scale_text, cfg.cfg_scale_speaker, cfg.cfg_scale_voice, cfg.cfg_scale_style),
            (1.5, 0.0, 2.5, 3.5),
        )
        self.assertFalse(cfg.pin_memory)
        self.assertFalse(cfg.rf_cuda_graph)
        self.assertFalse(cfg.mf_cuda_graph)
        self.assertFalse(cfg.trim_tail)
        self.assertEqual(cfg.warmup_text, "")
        for bad_args in (
            ["--cfg-scale-text", "-1"],
            ["--cfg-scale-voice", "nan"],
            ["--cfg-guidance-mode", "bogus"],
        ):
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    parser.parse_args(bad_args)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = spd_server.main(
                [
                    "--config",
                    str(REPO_ROOT / "speech_dispatcher" / "config.example.json"),
                    "--check-config",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("Configuration OK", out.getvalue())
        self.assertIn("Voices:", out.getvalue())

    def test_server_validate_runtime_files_rejects_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ServerConfig.from_dict(
                {"hf_checkpoint": "org/model", "voices": {"default": {"ref_wav": "missing.wav"}}},
                base_dir=Path(tmp),
            )
            with self.assertRaisesRegex(FileNotFoundError, "Reference WAV for voice 'default'"):
                server.validate_runtime_files(cfg)
            cfg_missing_ckpt = ServerConfig.from_dict(
                {"checkpoint": str(Path(tmp) / "missing.pt"), "voices": {"default": {}}}
            )
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint file not found"):
                server.validate_runtime_files(cfg_missing_ckpt)

    def test_output_module_conf_voices_match_example_config(self) -> None:
        import re

        cfg = ServerConfig.load(REPO_ROOT / "speech_dispatcher" / "config.example.json")
        conf_text = (REPO_ROOT / "speech_dispatcher" / "irodori.conf").read_text(encoding="utf-8")
        conf_voices = set(
            re.findall(r'^AddVoice\s+"[^"]+"\s+"[^"]+"\s+"([^"]+)"', conf_text, flags=re.MULTILINE)
        )
        self.assertEqual(conf_voices, set(cfg.voices.keys()))
        self.assertIn('PlayCommand "play -q -"', conf_text)
        self.assertNotIn("$DATA", conf_text)
        for name, profile in cfg.voices.items():
            if profile.text_prefix.startswith("<whisper>"):
                self.assertTrue(profile.text_suffix.endswith("</whisper>"), name)
            if profile.text_prefix.startswith("<soft>"):
                self.assertTrue(profile.text_suffix.endswith("</soft>"), name)

    def test_cuda_allocator_default_preserves_override(self) -> None:
        with patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": ""}):
            server._configure_cuda_allocator()
            self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        with patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}):
            server._configure_cuda_allocator()
            self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], "max_split_size_mb:128")

    def test_release_cuda_cache_skips_non_cuda_runtime(self) -> None:
        cpu_runtime = SimpleNamespace(
            model_device=SimpleNamespace(type="cpu"),
            codec_device=SimpleNamespace(type="cpu"),
        )
        cuda_runtime = SimpleNamespace(
            model_device=SimpleNamespace(type="cuda"),
            codec_device=SimpleNamespace(type="cuda"),
        )
        with patch.object(torch.cuda, "empty_cache") as empty_cache:
            server._release_cuda_cache(cpu_runtime)
            empty_cache.assert_not_called()
            server._release_cuda_cache(cuda_runtime)
            empty_cache.assert_called_once_with()

    def test_encode_pcm16_wav_bytes_applies_gain_and_clips(self) -> None:
        audio = torch.tensor([[0.0, 0.5, -0.5, 2.0]], dtype=torch.float32)
        wav_bytes = server.encode_pcm16_wav_bytes(audio, 48000, gain=0.5)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 48000)
            self.assertEqual(wf.getnframes(), 4)
            samples = struct.unpack("<4h", wf.readframes(4))
        self.assertEqual(samples[0], 0)
        self.assertAlmostEqual(samples[1], round(0.25 * 32767), delta=1)
        self.assertAlmostEqual(samples[2], round(-0.25 * 32767), delta=1)
        self.assertEqual(samples[3], 32767)


class LongTextSplittingTests(unittest.TestCase):
    def test_segments_paragraphs_and_sentence_delimiters(self) -> None:
        text = "一文目。二文目？三文目！\n\nFourth. Fifth? 3.14 stays! End. NoSplit.Word"
        chunks = long_text.segment_text(text)
        self.assertEqual(
            [chunk.text for chunk in chunks],
            [
                "一文目。",
                "二文目？",
                "三文目！",
                "Fourth.",
                "Fifth?",
                "3.14 stays!",
                "End.",
                "NoSplit.Word",
            ],
        )
        self.assertEqual(
            [chunk.paragraph for chunk in chunks],
            [0, 0, 0, 1, 1, 1, 1, 1],
        )

        punctuation = long_text.segment_text("A.B!C? D")
        self.assertEqual(
            [chunk.text for chunk in punctuation],
            ["A.B!C?", "D"],
        )

    def test_segmentation_never_splits_inside_tags(self) -> None:
        text = (
            "[笑い]こんにちは。[whisper。]秘密。\n"
            "<whisper>秘密。本当？</whisper>次の文。\n"
            "<soft>「秘密。」</soft>続き。"
        )
        chunks = long_text.segment_text(text)
        self.assertEqual(
            [(chunk.text, chunk.paragraph) for chunk in chunks],
            [
                ("[笑い]こんにちは。", 0),
                ("[whisper。]秘密。", 0),
                ("<whisper>秘密。本当？</whisper>", 1),
                ("次の文。", 1),
                ("<soft>「秘密。」</soft>", 2),
                ("続き。", 2),
            ],
        )
        newline_in_tag = long_text.segment_text("前 [途中\n改行] 後")
        self.assertEqual(
            [(chunk.text, chunk.paragraph) for chunk in newline_in_tag],
            [("前 [途中\n改行] 後", 0)],
        )

    def test_overlong_sentence_splits_at_comma_then_whitespace(self) -> None:
        self.assertEqual(
            long_text.split_sentence_once("a、b、c、d、e"),
            ("a、b、c、", "d、e"),
        )
        self.assertEqual(
            long_text.split_sentence_once("one two three four"),
            ("one two", "three four"),
        )
        self.assertEqual(
            long_text.split_sentence_once("あ[笑い。]い、う"),
            ("あ[笑い。]い、", "う"),
        )
        with self.assertRaisesRegex(ValueError, "no unprotected comma or whitespace"):
            long_text.split_sentence_once("あいうえおかきくけこ")
        with self.assertRaisesRegex(ValueError, "no unprotected comma or whitespace"):
            long_text.split_sentence_once("<whisper>one two three</whisper>")

    def test_split_to_fit_repeats_center_splits(self) -> None:
        chunks = long_text.split_text_for_synthesis(
            "あいうえお、かきくけこ、さしすせそ。",
            too_long=lambda text: len(text) > 10,
        )
        self.assertEqual(
            [(chunk.text, chunk.paragraph) for chunk in chunks],
            [
                ("あいうえお、", 0),
                ("かきくけこ、", 0),
                ("さしすせそ。", 0),
            ],
        )

    def test_iter_sentence_to_fit_predicts_the_right_half_lazily(self) -> None:
        calls: list[str] = []

        def too_long(text: str) -> bool:
            calls.append(text)
            return len(text) > 6

        stream = long_text.iter_sentence_to_fit("aaa、bbb、ccc", too_long=too_long)
        self.assertEqual(next(stream), "aaa、")
        self.assertEqual(calls, ["aaa、bbb、ccc", "aaa、bbb、", "aaa、"])
        self.assertEqual(next(stream), "bbb、")
        self.assertNotIn("ccc", calls)
        self.assertEqual(list(stream), ["ccc"])
        self.assertEqual(calls[-1], "ccc")


class _FakeLongTextTokenizer:
    def encode(self, text: str) -> torch.Tensor:
        return torch.ones((len(text),), dtype=torch.long)


class _FakeLongTextRuntime:
    def __init__(
        self,
        *,
        max_text_len: int = 1000,
        max_clip_frames: int = 100,
        seconds_per_char: float = 0.01,
        sample_rate: int = 100,
        audio_samples: int = 5,
    ) -> None:
        self.defaults = SimpleNamespace(
            max_text_len=max_text_len,
            max_clip_frames=max_clip_frames,
        )
        self.codec = SimpleNamespace(
            decode_hop_length=1,
            decode_sample_rate=sample_rate,
            sample_rate=sample_rate,
        )
        self.tokenizer = _FakeLongTextTokenizer()
        self.seconds_per_char = seconds_per_char
        self.audio_samples = audio_samples
        self.predict_calls: list[str] = []
        self.requests: list[object] = []

    def predict_seconds(self, req: Any) -> float:
        text = str(req.text)
        self.predict_calls.append(text)
        return len(text) * self.seconds_per_char

    def synthesize(self, req: Any):
        self.requests.append(req)
        index = len(self.requests)
        audio = torch.full((1, self.audio_samples), 0.1 * index, dtype=torch.float32)
        return SimpleNamespace(
            audio=audio,
            sample_rate=self.codec.sample_rate,
            used_seed=req.seed,
        )


def _make_long_text_engine(
    runtime: _FakeLongTextRuntime,
    config: ServerConfig | None = None,
) -> server.SynthesisEngine:
    if config is None:
        config = ServerConfig.from_dict(
            {
                "voices": {
                    "default": {},
                    "calm_female": {
                        "voice_caption": "落ち着いた女性",
                        "style_caption": "steady narration",
                        "duration_scale": 1.1,
                    },
                }
            }
        )
    engine = server.SynthesisEngine.__new__(server.SynthesisEngine)
    engine.config = config
    engine._lock = threading.Lock()
    engine.runtime = runtime  # type: ignore[assignment]
    engine.sample_rate = runtime.codec.sample_rate
    return engine


class LongTextSynthesisTests(unittest.TestCase):
    def test_join_audio_chunks_inserts_sentence_and_paragraph_pauses(self) -> None:
        audios = [
            torch.tensor([[1.0, 1.0]]),
            torch.tensor([[2.0, 2.0]]),
            torch.tensor([[3.0, 3.0]]),
        ]
        joined = server._join_audio_chunks(audios, [0, 0, 1], sample_rate=10)
        self.assertEqual(joined.shape, (1, 16))
        values = joined[0].tolist()
        self.assertEqual(values[:2], [1.0, 1.0])
        self.assertEqual(values[2:5], [0.0, 0.0, 0.0])
        self.assertEqual(values[5:7], [2.0, 2.0])
        self.assertEqual(values[7:14], [0.0] * 7)
        self.assertEqual(values[14:16], [3.0, 3.0])

    def test_splits_sentences_reuses_seed_style_and_speed_and_concatenates(self) -> None:
        runtime = _FakeLongTextRuntime()
        engine = _make_long_text_engine(runtime)
        with patch("speech_dispatcher.server.secrets.randbits", return_value=1234):
            wav_bytes, sample_rate, duration = engine.synthesize(
                text="一。二。\n三。",
                voice="calm_female",
                rate=25,
                volume=100,
            )

        self.assertEqual(sample_rate, 100)
        self.assertAlmostEqual(duration, (5 * 3 + 30 + 70) / 100.0)
        self.assertEqual(len(runtime.requests), 3)
        self.assertEqual([req.text for req in runtime.requests], ["一。", "二。", "三。"])
        expected_scale = rate_to_duration_scale(25, base_scale=1.1)
        for req in runtime.requests:
            self.assertEqual(req.voice_caption, "落ち着いた女性")
            self.assertEqual(req.style_caption, "steady narration")
            self.assertEqual(req.seed, 1234)
            self.assertAlmostEqual(req.duration_scale, expected_scale)
            self.assertFalse(req.split_long_text)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 100)
            self.assertEqual(wf.getnframes(), 115)

    def test_overlong_sentence_splits_by_token_limit_with_reused_seed(self) -> None:
        runtime = _FakeLongTextRuntime(max_text_len=10, seconds_per_char=0.001)
        engine = _make_long_text_engine(runtime)
        wav_bytes, _sample_rate, duration = engine.synthesize(
            text="あいうえお、かきくけこ。",
            voice="default",
            volume=100,
        )
        self.assertEqual(
            [req.text for req in runtime.requests],
            ["あいうえお、", "かきくけこ。"],
        )
        self.assertEqual(runtime.requests[0].seed, runtime.requests[1].seed)
        self.assertIsNotNone(runtime.requests[0].seed)
        self.assertAlmostEqual(duration, (5 * 2 + 30) / 100.0)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnframes(), 40)

    def test_overlong_sentence_splits_by_audio_limit_at_whitespace(self) -> None:
        runtime = _FakeLongTextRuntime(seconds_per_char=0.15)
        engine = _make_long_text_engine(runtime)
        _wav_bytes, _sample_rate, duration = engine.synthesize(
            text="abc def",
            voice="default",
            volume=100,
        )
        self.assertEqual([req.text for req in runtime.requests], ["abc", "def"])
        self.assertAlmostEqual(duration, (5 * 2 + 30) / 100.0)

    def test_split_requires_registered_voice_but_single_sentence_keeps_fallback(self) -> None:
        runtime = _FakeLongTextRuntime()
        engine = _make_long_text_engine(runtime)
        for voice in (None, "none", "unknown"):
            with self.subTest(voice=voice):
                with self.assertRaisesRegex(ValueError, "invalid_argument"):
                    engine.synthesize(text="一。二。", voice=voice, volume=100)
        self.assertEqual(runtime.requests, [])

        engine.synthesize(text="一文だけ。", voice=None, volume=100)
        self.assertEqual([req.text for req in runtime.requests], ["一文だけ。"])

    def test_releases_cuda_cache_after_each_prediction_and_chunk(self) -> None:
        runtime = _FakeLongTextRuntime(seconds_per_char=0.001)
        runtime.model_device = SimpleNamespace(type="cuda")
        runtime.codec_device = SimpleNamespace(type="cuda")
        engine = _make_long_text_engine(runtime)
        with patch.object(torch.cuda, "empty_cache") as empty_cache:
            engine.synthesize(text="一。二。", voice="default", volume=100)
        self.assertEqual(empty_cache.call_count, 4)

    def test_releases_cuda_cache_when_synthesis_fails(self) -> None:
        runtime = _FakeLongTextRuntime(seconds_per_char=0.001)
        runtime.model_device = SimpleNamespace(type="cuda")
        runtime.codec_device = SimpleNamespace(type="cuda")

        def fail(_req: Any):
            raise RuntimeError("CUDA out of memory")

        runtime.synthesize = fail  # type: ignore[method-assign]
        engine = _make_long_text_engine(runtime)
        with (
            patch.object(torch.cuda, "empty_cache") as empty_cache,
            self.assertRaisesRegex(RuntimeError, "CUDA out of memory"),
        ):
            engine.synthesize(text="一文だけ。", voice="default", volume=100)
        # One release for the limit prediction and one even though synthesis failed.
        self.assertEqual(empty_cache.call_count, 2)

    def test_stream_chunks_match_joined_audio_pauses(self) -> None:
        runtime = _FakeLongTextRuntime()
        engine = _make_long_text_engine(runtime)
        with patch("speech_dispatcher.server.secrets.randbits", return_value=1234):
            chunks = list(
                engine.iter_pcm_chunks(
                    text="一。二。\n三。",
                    voice="calm_female",
                    rate=25,
                    volume=100,
                )
            )
        self.assertEqual(
            [(len(c.pcm), c.sample_rate, c.channels, c.paragraph) for c in chunks],
            [(10, 100, 1, 0), (70, 100, 1, 0), (150, 100, 1, 1)],
        )
        self.assertEqual([c.pause_seconds for c in chunks], [0.0, 0.3, 0.7])
        self.assertEqual([c.duration for c in chunks], [0.05, 0.05, 0.05])
        self.assertEqual([req.text for req in runtime.requests], ["一。", "二。", "三。"])
        expected_scale = rate_to_duration_scale(25, base_scale=1.1)
        for req in runtime.requests:
            self.assertEqual(req.voice_caption, "落ち着いた女性")
            self.assertEqual(req.style_caption, "steady narration")
            self.assertEqual(req.seed, 1234)
            self.assertAlmostEqual(req.duration_scale, expected_scale)
            self.assertFalse(req.split_long_text)

    def test_stream_plans_and_synthesizes_one_sentence_at_a_time(self) -> None:
        runtime = _FakeLongTextRuntime(seconds_per_char=0.001)
        engine = _make_long_text_engine(runtime)
        stream = engine.iter_pcm_chunks(text="一。二。", voice="default", volume=100)
        try:
            first = next(stream)
            self.assertEqual(first.paragraph, 0)
            self.assertEqual(runtime.predict_calls, ["一。"])
            self.assertEqual([req.text for req in runtime.requests], ["一。"])
            second = next(stream)
            self.assertEqual(second.pause_seconds, 0.3)
            self.assertEqual(runtime.predict_calls, ["一。", "二。"])
            self.assertEqual([req.text for req in runtime.requests], ["一。", "二。"])
            with self.assertRaises(StopIteration):
                next(stream)
        finally:
            stream.close()

    def test_stream_rejects_unregistered_voice_split_before_audio(self) -> None:
        runtime = _FakeLongTextRuntime()
        engine = _make_long_text_engine(runtime)
        with self.assertRaisesRegex(ValueError, "invalid_argument"):
            list(engine.iter_pcm_chunks(text="一。二。", voice=None, volume=100))
        self.assertEqual(runtime.requests, [])


class ReaderAppHelperTests(unittest.TestCase):
    def test_voice_normalization_and_labels(self) -> None:
        from speech_dispatcher import app as reader_app

        self.assertEqual(
            reader_app.normalize_voice(("calm_female", "ja", "FEMALE2")),
            ("calm_female", "ja", "FEMALE2"),
        )
        self.assertEqual(
            reader_app.normalize_voice("boy\ten\tCHILD_MALE"),
            ("boy", "en", "CHILD_MALE"),
        )
        self.assertEqual(reader_app.normalize_voice(("plain", "", "")), ("plain", None, None))
        self.assertEqual(
            reader_app.format_voice_label(("calm_female", "ja", "FEMALE2")),
            "calm_female (ja / FEMALE2)",
        )
        self.assertEqual(reader_app.format_voice_label(("plain", None, None)), "plain")

    def test_sidebar_toggle_visibility_and_icon(self) -> None:
        from speech_dispatcher import app as reader_app

        self.assertEqual(
            reader_app.sidebar_toggle_icon(True),
            ("sidebar-hide-symbolic", "サイドバーを非表示"),
        )
        self.assertEqual(
            reader_app.sidebar_toggle_icon(False),
            ("sidebar-show-symbolic", "サイドバーを表示"),
        )

        class _Widget:
            def __init__(self) -> None:
                self.visible = True

            def set_visible(self, visible: bool) -> None:
                self.visible = visible

        class _Button:
            def __init__(self) -> None:
                self.icon_name = ""
                self.tooltip = ""

            def set_icon_name(self, name: str) -> None:
                self.icon_name = name

            def set_tooltip_text(self, text: str) -> None:
                self.tooltip = text

        owner = SimpleNamespace(
            _sidebar_visible=True,
            sidebar_separator=_Widget(),
            service_panel=_Widget(),
            sidebar_toggle_button=_Button(),
        )
        owner._set_sidebar_visible = lambda visible: reader_app.ReaderWindow._set_sidebar_visible(
            owner, visible
        )
        reader_app.ReaderWindow.on_sidebar_toggle(owner, None)
        self.assertFalse(owner._sidebar_visible)
        self.assertFalse(owner.sidebar_separator.visible)
        self.assertFalse(owner.service_panel.visible)
        self.assertEqual(owner.sidebar_toggle_button.icon_name, "sidebar-show-symbolic")
        self.assertEqual(owner.sidebar_toggle_button.tooltip, "サイドバーを表示")

        reader_app.ReaderWindow.on_sidebar_toggle(owner, None)
        self.assertTrue(owner._sidebar_visible)
        self.assertTrue(owner.sidebar_separator.visible)
        self.assertTrue(owner.service_panel.visible)
        self.assertEqual(owner.sidebar_toggle_button.icon_name, "sidebar-hide-symbolic")
        self.assertEqual(owner.sidebar_toggle_button.tooltip, "サイドバーを非表示")

    def test_dedupe_voices_keeps_discovery_order(self) -> None:
        from speech_dispatcher import app as reader_app

        voices = reader_app.dedupe_voices(
            [
                ("default", "ja", "FEMALE1"),
                ("", "ja", "FEMALE1"),
                ("default", "ja", "FEMALE1"),
                ("news_male", "ja", "MALE1"),
                "default\tja\tFEMALE1",
            ]
        )
        self.assertEqual(
            voices,
            [("default", "ja", "FEMALE1"), ("news_male", "ja", "MALE1")],
        )

    def test_language_labels_and_ssip_clamping(self) -> None:
        from speech_dispatcher import app as reader_app

        self.assertEqual(reader_app.language_label("ja"), "日本語 (ja)")
        self.assertEqual(reader_app.language_label("en"), "English (en)")
        self.assertEqual(reader_app.language_label("xx"), "xx")
        self.assertEqual(reader_app.clamp_ssip_value(-150), -100)
        self.assertEqual(reader_app.clamp_ssip_value(0), 0)
        self.assertEqual(reader_app.clamp_ssip_value(150), 100)
        self.assertEqual(reader_app.parse_ssip_int(" 42 ", 0), 42)
        self.assertEqual(reader_app.parse_ssip_int(150, 0), 100)
        self.assertEqual(reader_app.parse_ssip_int("bad", 7), 7)
        self.assertEqual(reader_app.parse_ssip_int(None, 7), 7)
        self.assertEqual(reader_app.punctuation_index("all"), 1)
        self.assertEqual(reader_app.punctuation_index("none"), 4)
        self.assertEqual(reader_app.punctuation_index("unknown"), 0)

    def test_tag_catalog_bundles_source_tags_with_japanese(self) -> None:
        from speech_dispatcher import app as reader_app

        catalog = reader_app.load_tag_catalog()
        self.assertEqual(len(catalog), 17425)
        self.assertEqual({entry.tier for entry in catalog}, {1, 2, 3})
        with (REPO_ROOT / "docs" / "tags.csv").open(encoding="utf-8", newline="") as handle:
            source_rows = list(__import__("csv").DictReader(handle))
        self.assertEqual([entry.tag for entry in catalog], [row["tag"] for row in source_rows])
        self.assertTrue(all(entry.japanese for entry in catalog))
        self.assertFalse(
            any(re.search(r"[A-Za-z]", entry.japanese) for entry in catalog),
            "every bundled tag must have a Japanese gloss",
        )

    def test_tag_catalog_loader_rejects_malformed_files(self) -> None:
        from speech_dispatcher import app as reader_app

        cases = {
            "bad header": "name,tier,ja\na,1,あ\n",
            "empty japanese": "tag,tier,ja\na,1,\n",
            "bad tier": "tag,tier,ja\na,4,あ\n",
            "duplicate tag": "tag,tier,ja\na,1,あ\na,2,い\n",
            "wrong columns": "tag,tier,ja\na,1\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, content in cases.items():
                with self.subTest(name=name):
                    path = Path(tmp) / f"{name.replace(' ', '_')}.csv"
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        reader_app.load_tag_catalog(path)
            with self.assertRaises(FileNotFoundError):
                reader_app.load_tag_catalog(Path(tmp) / "missing.csv")

    def test_tag_completion_context_detection(self) -> None:
        from speech_dispatcher import app as reader_app

        context = reader_app.extract_tag_completion_context("[cheerful, smi", 14)
        self.assertIsNotNone(context)
        assert context is not None
        self.assertEqual(context.kind, "bracket")
        self.assertEqual(context.query, "smi")
        self.assertEqual((context.replace_start, context.replace_end), (11, 14))
        self.assertFalse(context.has_closing)

        context = reader_app.extract_tag_completion_context("[cheerful, smi]", 14)
        assert context is not None
        self.assertEqual(context.kind, "bracket")
        self.assertEqual(context.query, "smi")
        self.assertTrue(context.has_closing)

        context = reader_app.extract_tag_completion_context("[", 1)
        assert context is not None
        self.assertEqual((context.kind, context.query), ("bracket", ""))

        context = reader_app.extract_tag_completion_context("<sof", 4)
        assert context is not None
        self.assertEqual((context.kind, context.query), ("scoped_open", "sof"))

        context = reader_app.extract_tag_completion_context("</sof", 5)
        assert context is not None
        self.assertEqual((context.kind, context.query), ("scoped_close", "sof"))

        self.assertIsNone(reader_app.extract_tag_completion_context("[cheerful]", 10))
        self.assertIsNone(reader_app.extract_tag_completion_context("<soft>本文", 8))
        self.assertIsNone(reader_app.extract_tag_completion_context("こんにちは", 5))
        with self.assertRaises(ValueError):
            reader_app.extract_tag_completion_context("abc", 4)

    def test_tag_catalog_search_supports_english_and_japanese(self) -> None:
        from speech_dispatcher import app as reader_app

        catalog = (
            reader_app.TagEntry("cheerful", 1, "明るい"),
            reader_app.TagEntry("cheerful smile", 3, "明るい微笑み"),
            reader_app.TagEntry("smiling tone", 1, "微笑みの声色"),
            reader_app.TagEntry("breathy", 1, "息混じりの"),
        )
        self.assertEqual(
            [entry.tag for entry in reader_app.search_tag_catalog(catalog, "cheer")],
            ["cheerful", "cheerful smile"],
        )
        self.assertEqual(
            [entry.tag for entry in reader_app.search_tag_catalog(catalog, "明る")],
            ["cheerful", "cheerful smile"],
        )
        self.assertEqual(
            [entry.tag for entry in reader_app.search_tag_catalog(catalog, "息")],
            ["breathy"],
        )
        self.assertEqual(
            [entry.tag for entry in reader_app.search_tag_catalog(catalog, "smile")],
            ["cheerful smile"],
        )
        self.assertEqual(len(reader_app.search_tag_catalog(catalog, "", limit=2)), 2)
        with self.assertRaises(ValueError):
            reader_app.search_tag_catalog(catalog, "x", limit=0)

        self.assertEqual(
            [suggestion.name for suggestion in reader_app.search_scoped_tags("so")],
            ["soft"],
        )
        self.assertEqual(len(reader_app.search_scoped_tags("")), 7)
        self.assertEqual(reader_app.search_scoped_tags("unknown"), [])

    def test_tag_catalog_search_orders_tiers_and_maps_font_styles(self) -> None:
        from speech_dispatcher import app as reader_app

        catalog = (
            reader_app.TagEntry("cheerful", 1, "明るい"),
            reader_app.TagEntry("cheery", 2, "陽気な"),
            reader_app.TagEntry("cheer", 3, "応援"),
        )
        results = reader_app.search_tag_catalog(catalog, "cheer")
        self.assertEqual([entry.tag for entry in results], ["cheerful", "cheery", "cheer"])
        self.assertEqual([entry.tier for entry in results], [1, 2, 3])
        self.assertEqual(reader_app.tag_tier_font_style(1), (True, False))
        self.assertEqual(reader_app.tag_tier_font_style(2), (False, False))
        self.assertEqual(reader_app.tag_tier_font_style(3), (False, True))
        self.assertEqual(reader_app.tag_tier_font_style(None), (False, False))

    def test_apply_tag_completion_closes_brackets_and_scopes(self) -> None:
        from speech_dispatcher import app as reader_app

        text = "[cheerful, smi"
        context = reader_app.extract_tag_completion_context(text, len(text))
        assert context is not None
        result = reader_app.apply_tag_completion(text, len(text), "smiling tone", context)
        self.assertEqual(result.text, "[cheerful, smiling tone]")
        self.assertEqual(result.cursor, result.text.index("]"))

        text = "[cheerful, smi]"
        context = reader_app.extract_tag_completion_context(text, len(text) - 1)
        assert context is not None
        result = reader_app.apply_tag_completion(text, len(text) - 1, "smiling tone", context)
        self.assertEqual(result.text, "[cheerful, smiling tone]")
        self.assertEqual(result.cursor, result.text.index("]"))

        text = "<sof"
        context = reader_app.extract_tag_completion_context(text, len(text))
        assert context is not None
        result = reader_app.apply_tag_completion(text, len(text), "soft", context)
        self.assertEqual(result.text, "<soft></soft>")
        self.assertEqual(result.cursor, len("<soft>"))

        text = "<softext"
        context = reader_app.extract_tag_completion_context(text, 4)
        assert context is not None
        result = reader_app.apply_tag_completion(text, 4, "soft", context)
        self.assertEqual(result.text, "<soft>text</soft>")
        self.assertEqual(result.cursor, len("<soft>"))

        text = "<softext</soft>"
        context = reader_app.extract_tag_completion_context(text, 4)
        assert context is not None
        result = reader_app.apply_tag_completion(text, 4, "soft", context)
        self.assertEqual(result.text, "<soft>text</soft>")
        self.assertEqual(result.cursor, len("<soft>"))

        text = "</sof"
        context = reader_app.extract_tag_completion_context(text, len(text))
        assert context is not None
        result = reader_app.apply_tag_completion(text, len(text), "soft", context)
        self.assertEqual(result.text, "</soft>")
        self.assertEqual(result.cursor, len("</soft>"))

        with self.assertRaises(ValueError):
            reader_app.apply_tag_completion("</sof", 5, "bogus", context)
        bracket_context = reader_app.TagCompletionContext("bracket", "", 0, 0)
        with self.assertRaises(ValueError):
            reader_app.apply_tag_completion("[", 1, " ", bracket_context)

    def test_list_example_texts_filters_and_sorts_txt_files(self) -> None:
        from speech_dispatcher import app as reader_app

        repo_examples = reader_app.list_example_texts()
        self.assertEqual(
            [path.name for path in repo_examples],
            [
                "tts_context_test.txt",
                "tts_emotion_test.txt",
                "tts_general_test.txt",
                "tts_multispeaker_test.txt",
                "tts_story_test.txt",
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "b.txt").write_text("B", encoding="utf-8")
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "notes.md").write_text("ignored", encoding="utf-8")
            (base / "folder.txt").mkdir()
            self.assertEqual(
                [path.name for path in reader_app.list_example_texts(base)],
                ["a.txt", "b.txt"],
            )
            empty = base / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "No .txt example files"):
                reader_app.list_example_texts(empty)
            with self.assertRaisesRegex(FileNotFoundError, "Examples directory not found"):
                reader_app.list_example_texts(base / "missing")

    def test_example_dropdown_loads_selected_text(self) -> None:
        from speech_dispatcher import app as reader_app

        class _Buffer:
            def __init__(self) -> None:
                self.text = ""
                self.cursor = None

            def set_text(self, text: str) -> None:
                self.text = text

            def get_start_iter(self) -> str:
                return "start"

            def place_cursor(self, cursor: str) -> None:
                self.cursor = cursor

        class _TextView:
            def __init__(self) -> None:
                self.buffer = _Buffer()

            def get_buffer(self) -> _Buffer:
                return self.buffer

        class _Dropdown:
            def __init__(self, selected: int) -> None:
                self.selected = selected

            def get_selected(self) -> int:
                return self.selected

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_text("一行目。\n二行目。\n", encoding="utf-8")
            statuses: list[str] = []
            text_view = _TextView()
            owner = SimpleNamespace(
                example_paths=[path],
                text_view=text_view,
                _selected_index=lambda dropdown: int(dropdown.get_selected()),
                _set_status=statuses.append,
            )
            reader_app.ReaderWindow.on_example_changed(owner, _Dropdown(0), None)
            self.assertEqual(text_view.buffer.text, "")
            self.assertEqual(statuses, [])

            reader_app.ReaderWindow.on_example_changed(owner, _Dropdown(1), None)
            self.assertEqual(text_view.buffer.text, "一行目。\n二行目。\n")
            self.assertEqual(text_view.buffer.cursor, "start")
            self.assertEqual(statuses, ["例文を読み込みました: sample.txt"])

            stderr = io.StringIO()
            owner.example_paths = [Path(tmp) / "missing.txt"]
            with contextlib.redirect_stderr(stderr):
                reader_app.ReaderWindow.on_example_changed(owner, _Dropdown(1), None)
            self.assertEqual(text_view.buffer.text, "一行目。\n二行目。\n")
            self.assertIn("例文の読み込みに失敗しました (missing.txt)", statuses[-1])
            self.assertIn("missing.txt", stderr.getvalue())

    def test_reader_cli_parser_defaults_and_ranges(self) -> None:
        from speech_dispatcher import app as reader_app

        parser = reader_app.build_parser()
        args = parser.parse_args([])
        self.assertIsNone(args.server_config)
        self.assertIsNone(args.address)
        self.assertIsNone(args.autospawn)
        self.assertEqual(args.client_name, reader_app.DEFAULT_CLIENT_NAME)
        self.assertIsNone(args.rate)
        self.assertIsNone(args.volume)
        parsed = parser.parse_args(
            [
                "--module",
                "irodori",
                "--language",
                "ja",
                "--voice",
                "calm_female",
                "--rate",
                "-25",
                "--pitch",
                "10",
                "--volume",
                "80",
                "--no-autospawn",
            ]
        )
        self.assertEqual(
            (parsed.module, parsed.language, parsed.voice),
            ("irodori", "ja", "calm_female"),
        )
        self.assertEqual((parsed.rate, parsed.pitch, parsed.volume), (-25, 10, 80))
        self.assertFalse(parsed.autospawn)
        self.assertIsNone(parsed.punctuation)
        self.assertIsNone(parsed.spelling)
        self.assertIsNone(parsed.ssml)
        parsed = parser.parse_args(["--punctuation", "some", "--spelling", "--ssml"])
        self.assertEqual(parsed.punctuation, "some")
        self.assertTrue(parsed.spelling)
        self.assertTrue(parsed.ssml)
        parsed = parser.parse_args(["--no-spelling", "--no-ssml"])
        self.assertFalse(parsed.spelling)
        self.assertFalse(parsed.ssml)
        for bad_args in (
            ["--volume", "101"],
            ["--rate", "fast"],
            ["--punctuation", "bogus"],
            ["--state-file", "a.json", "--no-state"],
        ):
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    parser.parse_args(bad_args)
        parsed = parser.parse_args(["--server-config", "server.json"])
        self.assertEqual(parsed.server_config, Path("server.json"))
        parsed = parser.parse_args(["--state-file", "reader.json"])
        self.assertEqual(parsed.state_file, Path("reader.json"))
        self.assertFalse(parsed.no_state)
        parsed = parser.parse_args(["--no-state"])
        self.assertTrue(parsed.no_state)

    def test_reader_state_validation_and_roundtrip(self) -> None:
        from speech_dispatcher import app as reader_app

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state" / "reader.json"
            self.assertEqual(reader_app.load_reader_state(path), {})
            state = {
                "module": "irodori",
                "language": "ja",
                "voice": "calm_female",
                "rate": -20,
                "pitch": 15,
                "volume": 100,
                "punctuation": "some",
                "spelling": True,
                "ssml": False,
            }
            reader_app.save_reader_state(path, state)
            self.assertEqual(reader_app.load_reader_state(path), state)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), state)
            with self.assertRaisesRegex(ValueError, "Unknown key"):
                reader_app.validate_reader_state({"unexpected": 1})
            with self.assertRaisesRegex(ValueError, "rate"):
                reader_app.validate_reader_state({"rate": True})
            with self.assertRaisesRegex(ValueError, "volume"):
                reader_app.validate_reader_state({"volume": 101})
            with self.assertRaisesRegex(ValueError, "punctuation"):
                reader_app.validate_reader_state({"punctuation": "bogus"})
            with self.assertRaisesRegex(ValueError, "spelling"):
                reader_app.validate_reader_state({"spelling": 1})
            with self.assertRaisesRegex(ValueError, "module"):
                reader_app.validate_reader_state({"module": ""})
            path.write_text("not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid reader state file"):
                reader_app.load_reader_state(path)

    def test_setup_install_state_button_labels_and_sensitivities(self) -> None:
        from speech_dispatcher import app as reader_app

        self.assertEqual(
            reader_app.setup_install_button_state(reader_app.SETUP_INSTALL_STATE_CURRENT),
            ("インストール済", False, True),
        )
        self.assertEqual(
            reader_app.setup_install_button_state(reader_app.SETUP_INSTALL_STATE_UPDATE),
            ("アップデート", True, True),
        )
        self.assertEqual(
            reader_app.setup_install_button_state(reader_app.SETUP_INSTALL_STATE_NOT_INSTALLED),
            ("インストール", True, False),
        )
        self.assertEqual(
            reader_app.setup_action_label("install", reader_app.SETUP_INSTALL_STATE_UPDATE),
            "アップデート",
        )
        self.assertEqual(
            reader_app.setup_action_label("install", reader_app.SETUP_INSTALL_STATE_CURRENT),
            "インストール",
        )
        with self.assertRaisesRegex(ValueError, "Unknown setup install state"):
            reader_app.setup_install_button_state("bogus")

    def test_detect_setup_install_state_matches_actual_installer(self) -> None:
        from speech_dispatcher import app as reader_app

        script = REPO_ROOT / "speech_dispatcher" / "install.sh"
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            xdg = Path(tmp) / "xdg"
            env = os.environ.copy()
            env["HOME"] = str(home)
            env["XDG_CONFIG_HOME"] = str(xdg)
            env["PYTHON_BIN"] = sys.executable
            with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(xdg)}):
                self.assertEqual(
                    reader_app.detect_setup_install_state(
                        script_path=script, python_bin=sys.executable
                    ),
                    reader_app.SETUP_INSTALL_STATE_NOT_INSTALLED,
                )
                subprocess.run(
                    ["bash", str(script), "--systemd"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(
                    reader_app.detect_setup_install_state(
                        script_path=script, python_bin=sys.executable
                    ),
                    reader_app.SETUP_INSTALL_STATE_CURRENT,
                )
                conf = xdg / "speech-dispatcher" / "modules" / "irodori.conf"
                conf.write_text(conf.read_text(encoding="utf-8") + "# old\n", encoding="utf-8")
                self.assertEqual(
                    reader_app.detect_setup_install_state(
                        script_path=script, python_bin=sys.executable
                    ),
                    reader_app.SETUP_INSTALL_STATE_UPDATE,
                )
                # Restoring irodori.conf while removing AddModule must still request update.
                conf.write_text(
                    (REPO_ROOT / "speech_dispatcher" / "irodori.conf").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                speechd_conf = xdg / "speech-dispatcher" / "speechd.conf"
                speechd_conf.write_text("# empty\n", encoding="utf-8")
                self.assertEqual(
                    reader_app.detect_setup_install_state(
                        script_path=script, python_bin=sys.executable
                    ),
                    reader_app.SETUP_INSTALL_STATE_UPDATE,
                )
                subprocess.run(
                    ["bash", str(script), "--uninstall"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(
                    reader_app.detect_setup_install_state(
                        script_path=script, python_bin=sys.executable
                    ),
                    reader_app.SETUP_INSTALL_STATE_NOT_INSTALLED,
                )

    def test_setup_install_state_done_updates_buttons_and_ignores_stale_checks(self) -> None:
        from speech_dispatcher import app as reader_app

        class _Button:
            def __init__(self) -> None:
                self.label = ""
                self.sensitive = True

            def set_label(self, label: str) -> None:
                self.label = label

            def set_sensitive(self, sensitive: bool) -> None:
                self.sensitive = sensitive

        buttons = {name: _Button() for name in ("install", "reset", "uninstall")}
        owner = SimpleNamespace(
            _closing=False,
            _setup_busy=False,
            _setup_install_state=None,
            _setup_state_check_generation=2,
            _setup_widgets={"buttons": buttons},
        )
        owner._apply_setup_install_state = lambda: (
            reader_app.ReaderWindow._apply_setup_install_state(owner)
        )

        reader_app.ReaderWindow._setup_state_done(owner, 1, "current", None)
        self.assertIsNone(owner._setup_install_state)

        reader_app.ReaderWindow._setup_state_done(
            owner, 2, reader_app.SETUP_INSTALL_STATE_CURRENT, None
        )
        self.assertEqual(buttons["install"].label, "インストール済")
        self.assertFalse(buttons["install"].sensitive)
        self.assertTrue(buttons["reset"].sensitive)
        self.assertTrue(buttons["uninstall"].sensitive)

        reader_app.ReaderWindow._setup_state_done(
            owner, 2, reader_app.SETUP_INSTALL_STATE_UPDATE, None
        )
        self.assertEqual(buttons["install"].label, "アップデート")
        self.assertTrue(buttons["install"].sensitive)
        self.assertTrue(buttons["uninstall"].sensitive)

        reader_app.ReaderWindow._setup_state_done(
            owner, 2, reader_app.SETUP_INSTALL_STATE_NOT_INSTALLED, None
        )
        self.assertEqual(buttons["install"].label, "インストール")
        self.assertTrue(buttons["install"].sensitive)
        self.assertFalse(buttons["uninstall"].sensitive)

        with (
            patch.object(
                reader_app, "detect_setup_install_state", return_value="current"
            ) as detect,
            patch.object(
                reader_app, "detect_default_module_enabled", return_value=True
            ) as detect_default,
        ):
            idle_calls: list[tuple[Any, ...]] = []
            fake_glib = SimpleNamespace(
                idle_add=lambda callback, *args: idle_calls.append((callback, *args))
            )
            worker_owner = SimpleNamespace(_closing=False, _setup_state_done=lambda *_args: None)
            with patch.object(reader_app, "GLib", fake_glib):
                reader_app.ReaderWindow._setup_state_worker(worker_owner, 5)
        detect.assert_called_once_with()
        detect_default.assert_called_once_with()
        self.assertEqual(len(idle_calls), 1)
        self.assertIs(idle_calls[0][0], worker_owner._setup_state_done)
        self.assertEqual(idle_calls[0][1:], (5, "current", None, True))

    def test_speechd_config_and_default_module_toggle(self) -> None:
        from speech_dispatcher import app as reader_app
        from speech_dispatcher import speechd_config

        sample = (
            '#AddModule "irodori" "old" "old.conf"\n'
            'AddModule "espeak-ng" "sd_espeak-ng" "espeak-ng.conf"\n'
            "DefaultModule espeak-ng\n"
        )
        added = speechd_config.ensure_add_module(sample, "/abs/sd_irodori", "/abs/irodori.conf")
        self.assertIn('#AddModule "irodori" "old" "old.conf"\n', added)
        self.assertIn('AddModule "irodori" "/abs/sd_irodori" "/abs/irodori.conf"\n', added)
        self.assertTrue(
            speechd_config.has_exact_add_module(added, "/abs/sd_irodori", "/abs/irodori.conf")
        )
        self.assertFalse(speechd_config.is_default_module(added))

        enabled = speechd_config.set_default_module(added, True)
        self.assertTrue(speechd_config.is_default_module(enabled))
        self.assertNotIn("DefaultModule espeak-ng", enabled)
        self.assertIn("DefaultModule irodori\n", enabled)

        disabled = speechd_config.set_default_module(enabled, False)
        self.assertFalse(speechd_config.is_default_module(disabled))
        self.assertIn("# DefaultModule irodori\n", disabled)
        self.assertIn('AddModule "irodori" "/abs/sd_irodori" "/abs/irodori.conf"\n', disabled)
        re_enabled = speechd_config.set_default_module(disabled, True)
        self.assertTrue(speechd_config.is_default_module(re_enabled))
        self.assertEqual(re_enabled, enabled)

        with_lang = enabled + 'LanguageDefaultModule "ja" "irodori"\n'
        removed = speechd_config.remove_module_entries(with_lang)
        self.assertNotIn('AddModule "irodori" "/abs/sd_irodori" "/abs/irodori.conf"\n', removed)
        self.assertNotIn("DefaultModule irodori", removed)
        self.assertNotIn('LanguageDefaultModule "ja" "irodori"', removed)
        self.assertIn('AddModule "espeak-ng"', removed)
        self.assertIn('#AddModule "irodori" "old" "old.conf"\n', removed)

        self.assertEqual(reader_app.default_module_button_label(False), "標準モジュールにする")
        self.assertEqual(reader_app.default_module_button_label(True), "オプションモジュールにする")

        with tempfile.TemporaryDirectory() as tmp:
            xdg = Path(tmp) / "xdg"
            conf_path = xdg / "speech-dispatcher" / "speechd.conf"
            conf_path.parent.mkdir(parents=True, exist_ok=True)
            conf_path.write_text(added, encoding="utf-8")
            commands: list[list[str]] = []

            def fake_runner(cmd: list[str], **_kwargs: Any):
                commands.append(cmd)
                if "show" in cmd:
                    return SimpleNamespace(
                        returncode=0,
                        stdout="LoadState=loaded\nActiveState=active\nSubState=running\nUnitFileState=enabled\n",
                        stderr="",
                    )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg)}):
                restarted = reader_app.apply_default_module_setting(True, runner=fake_runner)
                self.assertTrue(restarted)
                self.assertTrue(reader_app.detect_default_module_enabled())
                restarted_off = reader_app.apply_default_module_setting(False, runner=fake_runner)
                self.assertTrue(restarted_off)
                self.assertFalse(reader_app.detect_default_module_enabled())
            self.assertIn(["systemctl", "--user", "restart", "speech-dispatcher.service"], commands)

    def test_screen_reader_gsettings_and_settings_launcher(self) -> None:
        from speech_dispatcher import app as reader_app

        calls: list[tuple[list[str], dict[str, Any]]] = []

        get_outputs = iter(["true\n", "false\n"])

        def runner(command: list[str], **kwargs: Any):
            calls.append((command, kwargs))
            output = next(get_outputs) if command[1] == "get" else ""
            return SimpleNamespace(returncode=0, stdout=output, stderr="")

        self.assertTrue(reader_app.query_screen_reader_enabled(runner=runner))
        self.assertFalse(reader_app.query_screen_reader_enabled(runner=runner))
        reader_app.set_screen_reader_enabled(True, runner=runner)
        reader_app.set_screen_reader_enabled(False, runner=runner)
        self.assertEqual(
            [command for command, _kwargs in calls],
            [
                [
                    "gsettings",
                    "get",
                    "org.gnome.desktop.a11y.applications",
                    "screen-reader-enabled",
                ],
                [
                    "gsettings",
                    "get",
                    "org.gnome.desktop.a11y.applications",
                    "screen-reader-enabled",
                ],
                [
                    "gsettings",
                    "set",
                    "org.gnome.desktop.a11y.applications",
                    "screen-reader-enabled",
                    "true",
                ],
                [
                    "gsettings",
                    "set",
                    "org.gnome.desktop.a11y.applications",
                    "screen-reader-enabled",
                    "false",
                ],
            ],
        )
        self.assertEqual(calls[0][1]["env"]["LC_ALL"], "C")
        with self.assertRaisesRegex(ValueError, "bool"):
            reader_app.set_screen_reader_enabled(1, runner=runner)  # type: ignore[arg-type]

        def bad_output_runner(command: list[str], **kwargs: Any):
            del command, kwargs
            return SimpleNamespace(returncode=0, stdout="maybe\n", stderr="")

        with self.assertRaisesRegex(RuntimeError, "解析できません"):
            reader_app.query_screen_reader_enabled(runner=bad_output_runner)

        launches: list[tuple[list[str], dict[str, Any]]] = []

        def fake_popen(command: list[str], **kwargs: Any):
            launches.append((command, kwargs))
            return SimpleNamespace()

        reader_app.open_screen_reader_settings(popen=fake_popen)
        self.assertEqual(launches[0][0], ["orca", "--setup"])
        self.assertTrue(launches[0][1]["start_new_session"])

        def missing_popen(command: list[str], **kwargs: Any):
            del command, kwargs
            raise FileNotFoundError("orca")

        with self.assertRaisesRegex(RuntimeError, "orca が見つかりません"):
            reader_app.open_screen_reader_settings(popen=missing_popen)

    def test_screen_reader_ui_state_and_async_worker(self) -> None:
        from speech_dispatcher import app as reader_app

        class _Widget:
            def __init__(self) -> None:
                self.text = ""
                self.sensitive = True
                self.tooltip = ""

            def set_text(self, text: str) -> None:
                self.text = text

            def set_sensitive(self, sensitive: bool) -> None:
                self.sensitive = sensitive

            def set_tooltip_text(self, text: str) -> None:
                self.tooltip = text

        class _Switch(_Widget):
            def __init__(self) -> None:
                super().__init__()
                self.active = False

            def set_active(self, active: bool) -> None:
                self.active = active

            def get_active(self) -> bool:
                return self.active

        widgets = {
            "switch": _Switch(),
            "status": _Widget(),
            "configure": _Widget(),
        }
        statuses: list[str] = []
        owner = SimpleNamespace(
            _closing=False,
            _screen_reader_busy=True,
            _screen_reader_syncing=False,
            _screen_reader_enabled=None,
            _screen_reader_widgets=widgets,
            _set_status=statuses.append,
        )
        owner._sync_screen_reader_switch = lambda enabled: (
            reader_app.ReaderWindow._sync_screen_reader_switch(owner, enabled)
        )
        owner._apply_screen_reader_state = lambda enabled: (
            reader_app.ReaderWindow._apply_screen_reader_state(owner, enabled)
        )

        reader_app.ReaderWindow._screen_reader_query_done(owner, False, None)
        self.assertFalse(owner._screen_reader_busy)
        self.assertFalse(owner._screen_reader_enabled)
        self.assertFalse(widgets["switch"].active)
        self.assertTrue(widgets["switch"].sensitive)
        self.assertFalse(widgets["configure"].sensitive)
        self.assertEqual(widgets["status"].text, "無効")

        reader_app.ReaderWindow._screen_reader_query_done(owner, True, None)
        self.assertTrue(owner._screen_reader_enabled)
        self.assertTrue(widgets["switch"].active)
        self.assertTrue(widgets["configure"].sensitive)
        self.assertEqual(widgets["status"].text, "有効")

        reader_app.ReaderWindow._screen_reader_set_done(owner, False, True, None)
        self.assertFalse(owner._screen_reader_enabled)
        self.assertFalse(widgets["switch"].active)
        self.assertFalse(widgets["configure"].sensitive)
        self.assertEqual(widgets["status"].text, "無効")
        self.assertIn("無効にしました", statuses[-1])

        reader_app.ReaderWindow._screen_reader_set_done(owner, True, False, "denied")
        self.assertFalse(owner._screen_reader_enabled)
        self.assertEqual(widgets["status"].text, "設定エラー: denied")
        self.assertIn("失敗しました", statuses[-1])

        with patch.object(reader_app, "query_screen_reader_enabled", return_value=True) as query:
            idle_calls: list[tuple[Any, ...]] = []
            fake_glib = SimpleNamespace(
                idle_add=lambda callback, *args: idle_calls.append((callback, *args))
            )
            worker_owner = SimpleNamespace(
                _closing=False, _screen_reader_query_done=lambda *_args: None
            )
            with patch.object(reader_app, "GLib", fake_glib):
                reader_app.ReaderWindow._screen_reader_query_worker(worker_owner)
        query.assert_called_once_with()
        self.assertEqual(len(idle_calls), 1)
        self.assertIs(idle_calls[0][0], worker_owner._screen_reader_query_done)
        self.assertEqual(idle_calls[0][1:], (True, None))

    def test_firefox_test_page_launcher_and_button_handler(self) -> None:
        from speech_dispatcher import app as reader_app

        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "firefox-tts-test.html"
            page.write_text("<!DOCTYPE html>", encoding="utf-8")
            launches: list[tuple[list[str], dict[str, Any]]] = []

            def fake_popen(command: list[str], **kwargs: Any):
                launches.append((command, kwargs))
                return SimpleNamespace()

            reader_app.open_firefox_test_page(page_path=page, popen=fake_popen)
            self.assertEqual(launches[0][0], ["firefox", page.resolve().as_uri()])
            self.assertTrue(launches[0][1]["start_new_session"])

            def missing_popen(command: list[str], **kwargs: Any):
                del command, kwargs
                raise FileNotFoundError("firefox")

            with self.assertRaisesRegex(RuntimeError, "firefox が見つかりません"):
                reader_app.open_firefox_test_page(page_path=page, popen=missing_popen)
            with self.assertRaisesRegex(FileNotFoundError, "テストページが見つかりません"):
                reader_app.open_firefox_test_page(
                    page_path=Path(tmp) / "missing.html", popen=fake_popen
                )

        statuses: list[str] = []
        owner = SimpleNamespace(_closing=False, _set_status=statuses.append)
        with patch.object(reader_app, "open_firefox_test_page") as opener:
            reader_app.ReaderWindow.on_open_firefox_test_page(owner, None)
        opener.assert_called_once_with()
        self.assertIn("開きました", statuses[-1])

        with patch.object(
            reader_app,
            "open_firefox_test_page",
            side_effect=RuntimeError("firefox が見つかりません"),
        ):
            reader_app.ReaderWindow.on_open_firefox_test_page(owner, None)
        self.assertIn("開けませんでした: firefox が見つかりません", statuses[-1])

    def test_service_status_query_parses_and_formats_state(self) -> None:
        from speech_dispatcher import app as reader_app

        calls: list[tuple[list[str], dict[str, Any]]] = []

        def runner(command: list[str], **kwargs: Any):
            calls.append((command, kwargs))
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "LoadState=loaded\n"
                    "ActiveState=active\n"
                    "SubState=running\n"
                    "UnitFileState=enabled\n"
                ),
                stderr="",
            )

        status = reader_app.query_service_status("speech-dispatcher.service", runner=runner)
        self.assertEqual(status.unit, "speech-dispatcher.service")
        self.assertEqual(
            (status.load_state, status.active_state, status.sub_state, status.unit_file_state),
            ("loaded", "active", "running", "enabled"),
        )
        self.assertEqual(
            reader_app.describe_service_status(status),
            "稼働中 (active/running)・自動起動: 有効",
        )
        command, kwargs = calls[0]
        self.assertEqual(
            command,
            [
                "systemctl",
                "--user",
                "show",
                "--property=LoadState,ActiveState,SubState,UnitFileState",
                "--no-pager",
                "--",
                "speech-dispatcher.service",
            ],
        )
        self.assertEqual(kwargs["env"]["LC_ALL"], "C")

        missing = reader_app.ServiceStatus(
            "irodori-tts-spd.service", "not-found", "inactive", "dead", ""
        )
        self.assertEqual(
            reader_app.describe_service_status(missing),
            "未インストール (ユニットが見つかりません)",
        )
        failed = reader_app.ServiceStatus(
            "speech-dispatcher.service", "loaded", "failed", "failed", "static"
        )
        self.assertEqual(
            reader_app.describe_service_status(failed),
            "失敗 (failed)・自動起動: 固定",
        )

    def test_service_actions_build_systemctl_commands(self) -> None:
        from speech_dispatcher import app as reader_app

        commands: list[list[str]] = []

        def runner(command: list[str], **kwargs: Any):
            del kwargs
            commands.append(command)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        reader_app.run_service_action("start", reader_app.SPEECH_DISPATCHER_SERVICE, runner=runner)
        reader_app.run_service_action("stop", reader_app.SPEECH_DISPATCHER_SERVICE, runner=runner)
        reader_app.run_service_action(
            "force_stop", reader_app.SPEECH_DISPATCHER_SERVICE, runner=runner
        )
        reader_app.run_service_action("force_stop", reader_app.IRODORI_SERVICE, runner=runner)
        reader_app.run_service_action("restart", reader_app.IRODORI_SERVICE, runner=runner)
        reader_app.run_service_action("enable", reader_app.IRODORI_SERVICE, runner=runner)
        reader_app.run_service_action("disable", reader_app.IRODORI_SERVICE, runner=runner)
        self.assertEqual(
            commands,
            [
                ["systemctl", "--user", "start", "speech-dispatcher.service"],
                [
                    "systemctl",
                    "--user",
                    "stop",
                    "speech-dispatcher.service",
                    "speech-dispatcher.socket",
                ],
                ["systemctl", "--user", "stop", "speech-dispatcher.socket"],
                [
                    "systemctl",
                    "--user",
                    "kill",
                    "--kill-who=all",
                    "--signal=SIGKILL",
                    "speech-dispatcher.service",
                ],
                [
                    "systemctl",
                    "--user",
                    "kill",
                    "--kill-who=all",
                    "--signal=SIGKILL",
                    "irodori-tts-spd.service",
                ],
                ["systemctl", "--user", "restart", "irodori-tts-spd.service"],
                ["systemctl", "--user", "enable", "irodori-tts-spd.service"],
                ["systemctl", "--user", "disable", "irodori-tts-spd.service"],
            ],
        )
        with self.assertRaisesRegex(ValueError, "Unknown service action"):
            reader_app.run_service_action("bogus", reader_app.IRODORI_SERVICE, runner=runner)

    def test_service_action_reports_systemctl_errors(self) -> None:
        from speech_dispatcher import app as reader_app

        def failing_runner(command: list[str], **kwargs: Any):
            del command, kwargs
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="Failed to connect to bus: No medium found",
            )

        with self.assertRaisesRegex(RuntimeError, "Failed to connect to bus"):
            reader_app.run_service_action(
                "start", reader_app.IRODORI_SERVICE, runner=failing_runner
            )

        def missing_runner(command: list[str], **kwargs: Any):
            del command, kwargs
            raise FileNotFoundError("systemctl")

        with self.assertRaisesRegex(RuntimeError, "systemctl が見つかりません"):
            reader_app.query_service_status("speech-dispatcher.service", runner=missing_runner)

    def test_setup_action_runs_installer_and_reloads_systemd(self) -> None:
        from speech_dispatcher import app as reader_app

        script = REPO_ROOT / "speech_dispatcher" / "install.sh"
        commands: list[list[str]] = []
        envs: list[dict[str, str]] = []

        def runner(command: list[str], **kwargs: Any):
            commands.append(command)
            envs.append(kwargs["env"])
            return SimpleNamespace(returncode=0, stdout="done\n", stderr="")

        for action, expected in (
            ("install", ["bash", str(script), "--systemd"]),
            ("reset", ["bash", str(script), "--systemd", "--reset"]),
            ("uninstall", ["bash", str(script), "--uninstall"]),
        ):
            with self.subTest(action=action):
                output = reader_app.run_setup_action(
                    action,
                    runner=runner,
                    script_path=script,
                    python_bin="/opt/test-python",
                )
                self.assertEqual(output, "done")
                self.assertEqual(commands[-2], expected)
                self.assertEqual(commands[-1], ["systemctl", "--user", "daemon-reload"])
                self.assertEqual(envs[-2]["PYTHON_BIN"], "/opt/test-python")
                self.assertEqual(envs[-2]["LC_ALL"], "C")

        with self.assertRaisesRegex(ValueError, "Unknown setup action"):
            reader_app.run_setup_action("bogus", runner=runner, script_path=script)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "インストールスクリプト"):
                reader_app.run_setup_action(
                    "install", runner=runner, script_path=Path(tmp) / "missing.sh"
                )

        def fail_reload(command: list[str], **kwargs: Any):
            if command[0] == "systemctl":
                return SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr="Failed to reload daemon",
                )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with self.assertRaisesRegex(RuntimeError, "Failed to reload daemon"):
            reader_app.run_setup_action("install", runner=fail_reload, script_path=script)

    def test_setup_task_done_updates_status_and_refreshes_services(self) -> None:
        from speech_dispatcher import app as reader_app

        class _Label:
            def __init__(self) -> None:
                self.text = ""
                self.visible = False
                self.tooltip: str | None = None

            def set_text(self, text: str) -> None:
                self.text = text

            def set_visible(self, visible: bool) -> None:
                self.visible = visible

            def set_tooltip_text(self, text: str | None) -> None:
                self.tooltip = text

        statuses: list[str] = []
        refreshed: list[str] = []
        setup_status = _Label()
        owner = SimpleNamespace(
            _closing=False,
            _setup_busy=True,
            _setup_widgets={"status": setup_status, "buttons": {}},
            _set_setup_buttons_sensitive=lambda enabled: refreshed.append(f"buttons={enabled}"),
            _set_setup_status=lambda text: (
                setup_status.set_text(text),
                setup_status.set_visible(bool(text)),
            ),
            _set_status=statuses.append,
            refresh_services=lambda: refreshed.append("refresh"),
        )
        result = reader_app.ReaderWindow._setup_task_done(
            owner, "reset", "Restored defaults\n", None
        )
        self.assertFalse(result)
        self.assertFalse(owner._setup_busy)
        self.assertEqual(refreshed, ["buttons=True", "refresh"])
        self.assertIn("標準設定へ戻しました", setup_status.text)
        self.assertEqual(statuses, [setup_status.text])
        self.assertEqual(setup_status.tooltip, "Restored defaults")

        statuses.clear()
        refreshed.clear()
        owner._setup_busy = True
        result = reader_app.ReaderWindow._setup_task_done(
            owner, "install", None, "permission denied"
        )
        self.assertFalse(result)
        self.assertEqual(refreshed, ["buttons=True"])
        self.assertIn("インストールに失敗しました: permission denied", statuses[0])

    def test_service_logs_query_uses_journalctl_and_reports_errors(self) -> None:
        from speech_dispatcher import app as reader_app

        calls: list[tuple[list[str], dict[str, Any]]] = []

        def runner(command: list[str], **kwargs: Any):
            calls.append((command, kwargs))
            return SimpleNamespace(
                returncode=0,
                stdout="2026-12-28T14:00:00+0900 host app[1]: started\n"
                "2026-12-28T14:00:01+0900 host app[1]: ready\n",
                stderr="",
            )

        logs = reader_app.query_service_logs("speech-dispatcher.service", lines=50, runner=runner)
        self.assertEqual(
            logs,
            "2026-12-28T14:00:00+0900 host app[1]: started\n"
            "2026-12-28T14:00:01+0900 host app[1]: ready",
        )
        command, kwargs = calls[0]
        self.assertEqual(
            command,
            [
                "journalctl",
                "--user",
                "--unit",
                "speech-dispatcher.service",
                "--lines",
                "50",
                "--no-pager",
                "--output=short-iso",
                "--reverse",
            ],
        )
        self.assertEqual(kwargs["env"]["LC_ALL"], "C")
        self.assertEqual(kwargs["env"]["SYSTEMD_COLORS"], "0")
        with self.assertRaisesRegex(ValueError, "lines"):
            reader_app.query_service_logs("irodori-tts-spd.service", lines=0, runner=runner)

        def failing_runner(command: list[str], **kwargs: Any):
            del command, kwargs
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="No journal files were found.",
            )

        with self.assertRaisesRegex(RuntimeError, "No journal files were found"):
            reader_app.query_service_logs("irodori-tts-spd.service", runner=failing_runner)

    def test_dispatcher_session_queries_server_without_gtk(self) -> None:
        from speech_dispatcher import app as reader_app

        created: list[Any] = []

        class _FakeClient:
            def __init__(self, name: str, *, address: Any, autospawn: Any) -> None:
                self.name = name
                self.address = address
                self.autospawn = autospawn
                self.calls: list[tuple[Any, ...]] = []
                self.closed = False
                created.append(self)

            def list_output_modules(self) -> list[str]:
                return ["espeak-ng", "irodori"]

            def get_output_module(self) -> str:
                return "irodori"

            def set_output_module(self, module: str) -> None:
                self.calls.append(("set_output_module", module))

            def get_rate(self) -> str:
                return "25"

            def get_pitch(self) -> str:
                return "-150"

            def get_volume(self) -> str:
                return "80"

            def get_punctuation(self) -> str:
                return "all"

            def list_synthesis_voices(
                self, language: str | None = None
            ) -> list[tuple[str, str, str]]:
                self.calls.append(("list_synthesis_voices", language))
                return [
                    ("default", "ja", "FEMALE1"),
                    ("default", "ja", "FEMALE1"),
                    ("calm_female", "ja", "FEMALE2"),
                    ("news_male", "en", "MALE1"),
                ]

            def get_language(self) -> str:
                return "ja"

            def set_language(self, language: str) -> None:
                self.calls.append(("set_language", language))

            def close(self) -> None:
                self.closed = True

        session = reader_app.connect_dispatcher_session(
            speechd_module=SimpleNamespace(SSIPClient=_FakeClient),
            client_name="reader",
            address="unix:/tmp/speechd.sock",
            autospawn=False,
            preferred_module="irodori",
            preferred_language="ja",
            pending_voice="calm_female",
            load_rate=True,
            load_pitch=True,
            load_volume=True,
            load_punctuation=True,
        )
        client = created[0]
        self.assertEqual(
            (client.name, client.address, client.autospawn),
            (
                "reader",
                "unix:/tmp/speechd.sock",
                False,
            ),
        )
        self.assertEqual(session.modules, ["espeak-ng", "irodori"])
        self.assertEqual(session.selected_module, "irodori")
        self.assertEqual(session.warnings, [])
        self.assertEqual(
            (
                session.initial_rate,
                session.initial_pitch,
                session.initial_volume,
                session.initial_punctuation,
            ),
            (25, -100, 80, 1),
        )
        self.assertEqual(session.languages, ["ja", "en"])
        self.assertEqual(session.target_language, "ja")
        self.assertEqual(
            session.voices,
            [
                ("default", "ja", "FEMALE1"),
                ("calm_female", "ja", "FEMALE2"),
                ("news_male", "en", "MALE1"),
            ],
        )
        self.assertEqual(session.selected_voice_index, 2)
        self.assertIn(("set_output_module", "irodori"), client.calls)
        self.assertIn(("set_language", "ja"), client.calls)
        self.assertIn(("list_synthesis_voices", "ja"), client.calls)
        self.assertFalse(client.closed)

        fallback = reader_app.connect_dispatcher_session(
            speechd_module=SimpleNamespace(SSIPClient=_FakeClient),
            client_name="reader",
            address=None,
            autospawn=None,
            preferred_module="missing",
            preferred_language="fr",
            pending_voice=None,
            load_rate=False,
            load_pitch=False,
            load_volume=False,
            load_punctuation=False,
        )
        self.assertEqual(fallback.selected_module, "irodori")
        self.assertEqual(
            fallback.warnings,
            ["指定された出力モジュール 'missing' が見つかりません。"],
        )
        self.assertEqual(fallback.languages, ["fr", "ja", "en"])
        self.assertEqual(fallback.target_language, "fr")
        self.assertIsNone(fallback.initial_rate)
        self.assertIsNone(fallback.initial_punctuation)

    def test_dispatcher_session_closes_client_on_failure(self) -> None:
        from speech_dispatcher import app as reader_app

        clients: list[Any] = []

        class _FailingClient:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.closed = False
                clients.append(self)

            def list_output_modules(self) -> list[str]:
                raise RuntimeError("server unavailable")

            def close(self) -> None:
                self.closed = True

        with self.assertRaisesRegex(RuntimeError, "server unavailable"):
            reader_app.connect_dispatcher_session(
                speechd_module=SimpleNamespace(SSIPClient=_FailingClient),
                client_name="reader",
                address=None,
                autospawn=False,
                preferred_module=None,
                preferred_language=None,
                pending_voice=None,
                load_rate=False,
                load_pitch=False,
                load_volume=False,
                load_punctuation=False,
            )
        self.assertTrue(clients[0].closed)

    def test_connect_worker_retries_and_posts_result_to_main_loop(self) -> None:
        from speech_dispatcher import app as reader_app

        attempts: list[dict[str, Any]] = []
        session = reader_app.DispatcherSession(
            client=SimpleNamespace(close=lambda: None),
            modules=["irodori"],
            selected_module="irodori",
            warnings=[],
            initial_rate=None,
            initial_pitch=None,
            initial_volume=None,
            initial_punctuation=None,
            languages=["ja"],
            target_language="ja",
            voices=[],
            selected_voice_index=0,
        )

        def fake_connect(**kwargs: Any) -> Any:
            attempts.append(kwargs)
            if len(attempts) < 3:
                raise RuntimeError("not ready")
            return session

        idle_calls: list[tuple[Any, ...]] = []
        owner = SimpleNamespace(
            _closing=False,
            _connect_generation=7,
            _connect_done=lambda *args: True,
        )
        fake_glib = SimpleNamespace(
            idle_add=lambda callback, *args: idle_calls.append((callback, *args))
        )
        request = {"autospawn": False, "client_name": "reader"}
        with (
            patch.object(reader_app, "connect_dispatcher_session", side_effect=fake_connect),
            patch.object(reader_app, "GLib", fake_glib),
        ):
            reader_app.ReaderWindow._connect_worker(owner, 7, request, 1.0)
        self.assertEqual(len(attempts), 3)
        self.assertTrue(all(attempt == request for attempt in attempts))
        self.assertEqual(len(idle_calls), 1)
        self.assertEqual(idle_calls[0][1:], (7, session, None))

    def test_connect_worker_stops_retrying_when_cancelled(self) -> None:
        from speech_dispatcher import app as reader_app

        attempts = 0
        owner = SimpleNamespace(
            _closing=False,
            _connect_generation=3,
            _connect_done=lambda *args: True,
        )

        def fake_connect(**_kwargs: Any) -> Any:
            nonlocal attempts
            attempts += 1
            owner._connect_generation = 4
            raise RuntimeError("not ready")

        idle_calls: list[tuple[Any, ...]] = []
        fake_glib = SimpleNamespace(
            idle_add=lambda callback, *args: idle_calls.append((callback, *args))
        )
        with (
            patch.object(reader_app, "connect_dispatcher_session", side_effect=fake_connect),
            patch.object(reader_app, "GLib", fake_glib),
        ):
            reader_app.ReaderWindow._connect_worker(owner, 3, {}, 5.0)
        self.assertEqual(attempts, 1)
        self.assertEqual(idle_calls, [])

    def test_service_start_reconnects_in_background_without_autospawn(self) -> None:
        from speech_dispatcher import app as reader_app

        class _Widget:
            def __init__(self) -> None:
                self.sensitive = True
                self.text = ""
                self.tooltip = ""

            def set_sensitive(self, value: bool) -> None:
                self.sensitive = value

            def set_text(self, value: str) -> None:
                self.text = value

            def set_tooltip_text(self, value: str) -> None:
                self.tooltip = value

            def get_visible(self) -> bool:
                return False

        unit = reader_app.SPEECH_DISPATCHER_SERVICE.unit
        widgets = {
            name: _Widget()
            for name in ("refresh", "log_button", "start", "stop", "restart", "log_box", "status")
        }
        reconnect_calls: list[dict[str, Any]] = []
        statuses: list[str] = []
        owner = SimpleNamespace(
            _closing=False,
            _service_busy={unit},
            _service_widgets={unit: widgets},
            _service_status={},
            _set_status=statuses.append,
            connect_dispatcher=lambda **kwargs: reconnect_calls.append(kwargs),
        )
        status = reader_app.ServiceStatus(unit, "loaded", "active", "running", "enabled")
        result = reader_app.ReaderWindow._service_task_done(
            owner, reader_app.SPEECH_DISPATCHER_SERVICE, "start", status, None, None
        )
        self.assertFalse(result)
        self.assertEqual(owner._service_busy, set())
        self.assertEqual(
            reconnect_calls,
            [{"force": True, "autospawn": False, "retry_seconds": 5.0}],
        )
        self.assertEqual(statuses, [])

    def test_server_config_save_and_restart_button_flow(self) -> None:
        from speech_dispatcher import app as reader_app

        save_requests: list[bool] = []
        save_ok = [True]
        statuses: list[tuple[str, bool]] = []
        tasks: list[tuple[Any, str]] = []

        def save_config() -> bool:
            save_requests.append(True)
            return save_ok[0]

        def set_status(text: str, *, error: bool = False) -> None:
            statuses.append((text, error))

        owner = SimpleNamespace(
            _server_config_eval_busy=False,
            _service_busy=set(),
            _server_config_restart_pending=False,
            _save_server_config=save_config,
            _set_server_config_status=set_status,
            _start_service_task=lambda service, action: tasks.append((service, action)),
        )
        owner._service_busy.add(reader_app.IRODORI_SERVICE.unit)
        reader_app.ReaderWindow.on_server_config_save_and_restart(owner, None)
        self.assertEqual(save_requests, [])
        self.assertEqual(tasks, [])
        self.assertEqual(statuses[-1][1], True)
        self.assertIn("操作中", statuses[-1][0])

        owner._service_busy.clear()
        statuses.clear()
        save_ok[0] = False
        reader_app.ReaderWindow.on_server_config_save_and_restart(owner, None)
        self.assertEqual(save_requests, [True])
        self.assertEqual(tasks, [])
        self.assertEqual(statuses, [])

        save_ok[0] = True
        reader_app.ReaderWindow.on_server_config_save_and_restart(owner, None)
        self.assertEqual(save_requests, [True, True])
        self.assertEqual(tasks, [(reader_app.IRODORI_SERVICE, "restart")])
        self.assertTrue(owner._server_config_restart_pending)
        self.assertEqual(statuses[-1][1], False)
        self.assertIn("再起動しています", statuses[-1][0])

    def test_service_task_done_reports_server_config_save_and_restart(self) -> None:
        from speech_dispatcher import app as reader_app

        class _Widget:
            def __init__(self) -> None:
                self.text = ""
                self.tooltip = ""

            def set_sensitive(self, _value: bool) -> None:
                pass

            def set_text(self, value: str) -> None:
                self.text = value

            def set_tooltip_text(self, value: str) -> None:
                self.tooltip = value

            def get_visible(self) -> bool:
                return False

        unit = reader_app.IRODORI_SERVICE.unit
        for action_error in (None, "restart failed"):
            with self.subTest(action_error=action_error):
                widgets = {
                    name: _Widget()
                    for name in (
                        "refresh",
                        "log_button",
                        "start",
                        "stop",
                        "restart",
                        "enable",
                        "disable",
                        "log_box",
                        "status",
                    )
                }
                config_statuses: list[tuple[str, bool]] = []
                owner = SimpleNamespace(
                    _closing=False,
                    _service_busy={unit},
                    _service_widgets={unit: widgets},
                    _service_status={},
                    _server_config_restart_pending=True,
                    _set_status=lambda *_args, **_kwargs: None,
                    _set_server_config_status=(
                        lambda text, error=False, target=config_statuses: target.append(
                            (text, error)
                        )
                    ),
                )
                status = reader_app.ServiceStatus(unit, "loaded", "active", "running", "enabled")
                result = reader_app.ReaderWindow._service_task_done(
                    owner,
                    reader_app.IRODORI_SERVICE,
                    "restart",
                    status,
                    action_error,
                    None,
                )
                self.assertFalse(result)
                self.assertFalse(owner._server_config_restart_pending)
                self.assertEqual(len(config_statuses), 1)
                message, is_error = config_statuses[0]
                if action_error is None:
                    self.assertFalse(is_error)
                    self.assertEqual(message, "保存して Irodori-TTS デーモンを再起動しました。")
                else:
                    self.assertTrue(is_error)
                    self.assertIn("再起動に失敗しました", message)
                    self.assertIn(action_error, message)

    def test_server_config_editor_roundtrip_and_validation(self) -> None:
        from speech_dispatcher import app as reader_app

        example = json.loads(
            (REPO_ROOT / "speech_dispatcher" / "config.example.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            reader_app.save_server_config_data(path, example)
            self.assertEqual(reader_app.load_server_config_data(path), example)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), example)

            before = path.read_text(encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown key"):
                reader_app.save_server_config_data(path, {**example, "unexpected": 1})
            self.assertEqual(path.read_text(encoding="utf-8"), before)

            with self.assertRaisesRegex(FileNotFoundError, "見つかりません"):
                reader_app.load_server_config_data(Path(tmp) / "missing.json")
            path.write_text("not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON"):
                reader_app.load_server_config_data(path)

    def test_server_config_editor_form_helpers(self) -> None:
        from speech_dispatcher import app as reader_app

        example = json.loads(
            (REPO_ROOT / "speech_dispatcher" / "config.example.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            values = reader_app.server_config_form_values(example, path)
            voices = reader_app.server_config_voice_data(example)
            self.assertEqual(values["checkpoint_mode"], "hf")
            self.assertEqual(values["checkpoint"], example["hf_checkpoint"])
            self.assertEqual(voices["girl"]["ref_wav"], "voices/girl.wav")

            voice = reader_app.build_voice_profile_data(
                "girl",
                ref_wav="",
                voice_caption="A clear voice.",
                style_caption="A lively delivery.",
                text_prefix="[cheerful]",
                text_suffix="",
                duration_scale="0.95",
                seed="42",
            )
            self.assertEqual(voice["voice_caption"], "A clear voice.")
            self.assertNotIn("ref_wav", voice)
            self.assertEqual(voice["seed"], 42)
            with self.assertRaisesRegex(ValueError, "cannot set both"):
                reader_app.build_voice_profile_data(
                    "girl",
                    ref_wav="voices/girl.wav",
                    voice_caption="A clear voice.",
                    style_caption="",
                    text_prefix="",
                    text_suffix="",
                    duration_scale="1.0",
                    seed="",
                )
            with self.assertRaisesRegex(ValueError, "duration_scale"):
                reader_app.build_voice_profile_data(
                    "girl",
                    ref_wav="voices/girl.wav",
                    voice_caption="",
                    style_caption="",
                    text_prefix="",
                    text_suffix="",
                    duration_scale="0",
                    seed="",
                )
            with self.assertRaisesRegex(ValueError, "整数"):
                reader_app.build_voice_profile_data(
                    "girl",
                    ref_wav="voices/girl.wav",
                    voice_caption="",
                    style_caption="",
                    text_prefix="",
                    text_suffix="",
                    duration_scale="1.0",
                    seed="abc",
                )

            values.update(
                {
                    "checkpoint_mode": "local",
                    "checkpoint": "/tmp/model.pt",
                    "cfg_scale_text": "3.5",
                    "num_steps": "",
                }
            )
            merged = reader_app.build_server_config_data(example, values, voices)
            self.assertIsNone(merged["hf_checkpoint"])
            self.assertEqual(merged["checkpoint"], "/tmp/model.pt")
            self.assertEqual(merged["cfg_scale_text"], 3.5)
            self.assertIsNone(merged["num_steps"])
            self.assertIn("girl", merged["voices"])
            reader_app.save_server_config_data(path, merged)
            loaded = ServerConfig.load(path)
            self.assertEqual(loaded.checkpoint, "/tmp/model.pt")
            self.assertEqual(loaded.cfg_scale_text, 3.5)

            values["cfg_scale_text"] = "bad"
            with self.assertRaisesRegex(ValueError, "cfg_scale_text"):
                reader_app.build_server_config_data(example, values, voices)

    def test_voice_evaluation_output_path_and_result_formatting(self) -> None:
        from speech_dispatcher import app as reader_app

        with patch.dict(os.environ, {"XDG_CACHE_HOME": "/tmp/cache-test"}):
            self.assertEqual(
                reader_app.default_voice_evaluation_output_path("a/b c", "reference"),
                Path("/tmp/cache-test/irodori-tts-spd/voice-evaluations/a_b_c-reference.wav"),
            )
        with self.assertRaisesRegex(ValueError, "evaluation mode"):
            reader_app.default_voice_evaluation_output_path("girl", "other")
        with self.assertRaisesRegex(ValueError, "voice name"):
            reader_app.default_voice_evaluation_output_path("..", "styled")

        metrics = {
            "dur": 5.8,
            "yin_f0": 100.0,
            "cep_f0": 98.0,
            "iqr_st": 3.8,
            "periodic": 25.0,
            "cent": 1500.0,
            "roll": 2800.0,
            "e_low": 55.0,
            "e_mid": 25.0,
            "e_pres": 18.0,
            "e_hf": 2.0,
            "e_air": 0.2,
            "rms_db": -17.0,
            "click_rate": 0.0,
            "spectral_flatness": 0.001,
            "hf_concentration": 0.65,
            "hf_stability": 0.76,
            "presence_db": -8.0,
            "hf_presence_db": -8.0,
        }
        result = voice_evaluation.VoiceEvaluation(
            mode="styled",
            metrics=metrics,
            sample_rate=48000,
            score=5.2,
            artifact=0.0,
            muffle=0.0,
            aadd_before={"available": True, "detected": {}},
            aadd_after={"available": False, "error": "missing"},
            output_wav=Path("/tmp/out.wav"),
            warnings=["注意"],
        )
        text = reader_app.format_voice_evaluation_result(result)
        self.assertIn("style captionなど適用後（現在の設定で合成した音声を評価）", text)
        self.assertIn("声の高さ・YIN法の中央値（yin_f0）: 100.0 Hz", text)
        self.assertIn("明瞭度（presence_db）: -8.0 dB", text)
        self.assertIn("総合スコア: +5.20", text)
        self.assertIn("アーティファクト減点: 0.0", text)
        self.assertIn("こもり減点: 0.0", text)
        self.assertIn("AADD（音声の劣化を検出するAIモデル）", text)
        self.assertIn("AudioSR適用前: 劣化なし（検出されたAADDの劣化クラス: なし）", text)
        self.assertIn("AudioSR適用後: 判定不能（AADDを利用できません: missing", text)
        self.assertIn("試聴用WAV（AudioSR復元後）: /tmp/out.wav", text)
        self.assertIn("- 注意", text)
        unscored = voice_evaluation.VoiceEvaluation(
            mode="reference",
            metrics=metrics,
            sample_rate=48000,
            score=None,
            artifact=0.0,
            muffle=0.0,
            aadd_before={"available": True, "detected": {"noise": 1.0}},
            aadd_after={"available": True, "detected": {}},
        )
        text = reader_app.format_voice_evaluation_result(unscored)
        self.assertIn("参照音源（ref_wav をそのまま評価）", text)
        self.assertIn(
            "総合スコア: 算出なし（この音源名に対応するプリセットが定義されていないため）", text
        )
        self.assertIn("AudioSR適用前: 劣化を検出（AADDの劣化クラス: noise）", text)
        self.assertIn("総合判定: 注意（AADD（AudioSR適用前）が劣化を検出）", text)

    def test_reader_state_path_respects_environment(self) -> None:
        from speech_dispatcher import app as reader_app

        with patch.dict(
            os.environ,
            {"XDG_CONFIG_HOME": "/tmp/xdg-test", "IRODORI_SPD_READER_STATE": ""},
        ):
            self.assertEqual(
                reader_app.default_reader_state_path(),
                Path("/tmp/xdg-test/irodori-tts-spd/reader-state.json"),
            )
        with patch.dict(
            os.environ,
            {"IRODORI_SPD_READER_STATE": "~/custom-reader.json"},
        ):
            self.assertEqual(
                reader_app.default_reader_state_path(),
                Path("~/custom-reader.json").expanduser(),
            )


class _FakeEngine:
    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.sample_rate = 16000
        self.calls: list[dict[str, object]] = []

    def describe(self) -> dict[str, object]:
        return {
            "checkpoint": self.config.checkpoint or self.config.hf_checkpoint,
            "model_device": "cpu",
            "voices": {
                name: {"duration_scale": p.duration_scale} for name, p in self.config.voices.items()
            },
        }

    def synthesize(
        self,
        *,
        text: str,
        voice: str | None = None,
        rate: float = 0.0,
        volume: float = 100.0,
        pitch: float = 0.0,
        language: str | None = None,
        conn: socket.socket | None = None,
    ) -> tuple[bytes, int, float]:
        del conn
        self.calls.append(
            {
                "text": text,
                "voice": voice,
                "rate": rate,
                "volume": volume,
                "pitch": pitch,
                "language": language,
            }
        )
        if text == "TRIGGER_ERROR":
            raise RuntimeError("boom")
        audio = torch.zeros((1, 160), dtype=torch.float32)
        return (
            server.encode_pcm16_wav_bytes(audio, self.sample_rate, gain=1.0),
            self.sample_rate,
            0.01,
        )


class SocketProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.sock_path = Path(self.tmp.name) / "irodori.sock"
        self.config = ServerConfig.load(REPO_ROOT / "speech_dispatcher" / "config.example.json")
        self.engine = _FakeEngine(self.config)
        self.unix_server = server._UnixServer(
            str(self.sock_path),
            server._RequestHandler,
            self.engine,  # type: ignore[arg-type]
        )
        self.thread = threading.Thread(target=self.unix_server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.unix_server.shutdown()
        self.unix_server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def test_ping_and_list_voices(self) -> None:
        header, body = client.send_request(self.sock_path, {"cmd": "ping"})
        self.assertTrue(header["ok"])
        self.assertEqual(header["sample_rate"], 16000)
        self.assertEqual(body, b"")

        header, _ = client.send_request(self.sock_path, {"cmd": "list_voices"})
        self.assertEqual(header["voices"], list(self.config.voices.keys()))

        header, body = client.send_request(self.sock_path, {"cmd": "info"})
        self.assertTrue(header["ok"])
        self.assertEqual(header["sample_rate"], 16000)
        self.assertEqual(header["voices"], list(self.config.voices.keys()))
        self.assertEqual(header["runtime"]["model_device"], "cpu")
        self.assertIn("calm_female", header["runtime"]["voices"])
        self.assertEqual(body, b"")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = client.main(["--socket", str(self.sock_path), "--info"])
        self.assertEqual(rc, 0)
        cli_header = json.loads(out.getvalue())
        self.assertTrue(cli_header["ok"])
        self.assertEqual(cli_header["runtime"]["model_device"], "cpu")

    def test_request_validation_errors(self) -> None:
        cases = [
            ({"cmd": 123}, "'cmd' must be a string."),
            ({"cmd": "synthesize", "text": "x", "rate": "fast"}, "'rate' must be a number."),
            ({"cmd": "synthesize", "text": "x", "volume": True}, "'volume' must be a number."),
            ({"cmd": "synthesize", "text": "x", "pitch": float("nan")}, "'pitch' must be finite."),
            ({"cmd": "synthesize", "text": "x", "stream": "yes"}, "'stream' must be a boolean."),
        ]
        for payload, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(RuntimeError, re.escape(expected)):
                    client.send_request(self.sock_path, payload)
        self.assertEqual(self.engine.calls, [])

    def test_prepare_socket_path_handles_regular_file_stale_and_active_sockets(self) -> None:
        regular = Path(self.tmp.name) / "regular.txt"
        regular.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "not a Unix socket"):
            server._prepare_socket_path(regular)
        self.assertEqual(regular.read_text(encoding="utf-8"), "keep")

        stale = Path(self.tmp.name) / "stale.sock"
        stale_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale_sock.bind(str(stale))
        stale_sock.close()
        self.assertTrue(stale.exists())
        server._prepare_socket_path(stale)
        self.assertFalse(stale.exists())

        active = Path(self.tmp.name) / "active.sock"
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(active))
            listener.listen(1)
            with self.assertRaisesRegex(RuntimeError, "already listening"):
                server._prepare_socket_path(active)
            self.assertTrue(active.exists())
        finally:
            listener.close()
            if active.exists():
                active.unlink()

    def test_client_cli_streams_wav_over_stdout_with_special_chars(self) -> None:
        sample_text = "-n こんにちは It's $(id) `uname`\n二行目。"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "speech_dispatcher" / "client.py"),
                "--socket",
                str(self.sock_path),
                "--stdin",
                "--voice",
                "calm_female",
                "--rate",
                "25",
                "--volume",
                "80",
                "--pitch",
                "-10",
                "--language",
                "ja",
            ],
            input=sample_text.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr.decode("utf-8", errors="replace"))
        with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 160)
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.engine.calls[0]["text"], sample_text)
        self.assertEqual(self.engine.calls[0]["voice"], "calm_female")
        self.assertEqual(self.engine.calls[0]["rate"], 25.0)
        self.assertEqual(self.engine.calls[0]["volume"], 80.0)
        self.assertEqual(self.engine.calls[0]["pitch"], -10.0)
        self.assertEqual(self.engine.calls[0]["language"], "ja")

    def test_streaming_request_flushes_first_chunk_before_later_chunks(self) -> None:
        runtime = _FakeLongTextRuntime(seconds_per_char=0.001)
        engine = _make_long_text_engine(runtime)
        gate = threading.Event()
        original_synthesize = runtime.synthesize

        def gated_synthesize(req: Any):
            if runtime.requests:
                gate.wait(5)
            return original_synthesize(req)

        runtime.synthesize = gated_synthesize  # type: ignore[method-assign]
        sock_path = Path(self.tmp.name) / "stream.sock"
        stream_server = server._UnixServer(
            str(sock_path),
            server._RequestHandler,
            engine,  # type: ignore[arg-type]
        )
        server_thread = threading.Thread(target=stream_server.serve_forever, daemon=True)
        server_thread.start()

        class _Sink:
            def __init__(self) -> None:
                self.data = bytearray()
                self.first_chunk_written = threading.Event()

            def write(self, data: bytes) -> int:
                self.data.extend(data)
                # 44-byte streaming WAV header + 10 bytes for the first 5-sample chunk.
                if len(self.data) >= 54:
                    self.first_chunk_written.set()
                return len(data)

            def flush(self) -> None:
                pass

        sink = _Sink()
        result: dict[str, Any] = {}

        def worker() -> None:
            try:
                result["header"] = client.stream_request(
                    sock_path,
                    {
                        "cmd": "synthesize",
                        "text": "一。二。",
                        "voice": "default",
                        "stream": True,
                    },
                    timeout=5.0,
                    sink=sink,
                )
            except Exception as exc:  # pragma: no cover - assertion reports it
                result["error"] = exc

        worker_thread = threading.Thread(target=worker, daemon=True)
        try:
            worker_thread.start()
            self.assertTrue(
                sink.first_chunk_written.wait(5.0),
                msg=f"first chunk never streamed: {result!r}",
            )
            self.assertEqual(len(sink.data), 54)
            self.assertTrue(worker_thread.is_alive())
            gate.set()
            worker_thread.join(timeout=5.0)
            self.assertFalse(worker_thread.is_alive())
            self.assertNotIn("error", result)
            self.assertEqual(result["header"]["type"], "done")
            self.assertAlmostEqual(result["header"]["duration"], 0.4)
            data = bytes(sink.data)
            self.assertEqual(data[:4], b"RIFF")
            self.assertEqual(data[8:12], b"WAVE")
            self.assertEqual(struct.unpack("<I", data[4:8])[0], 0xFFFFFFFF)
            self.assertEqual(data[36:40], b"data")
            self.assertEqual(struct.unpack("<I", data[40:44])[0], 0xFFFFFFFF)
            self.assertEqual(len(data), 44 + 10 + 70)
        finally:
            gate.set()
            stream_server.shutdown()
            stream_server.server_close()
            server_thread.join(timeout=2)

    def test_streaming_prefetches_next_chunk_while_playback_is_blocked(self) -> None:
        class _PrefetchEngine:
            sample_rate = 44100

            def __init__(self) -> None:
                self.second_chunk_started = threading.Event()

            def iter_pcm_chunks(self, **_kwargs: Any):
                yield server.PcmChunk(
                    pcm=b"\x00\x00" * 2_000_000,
                    sample_rate=44100,
                    channels=1,
                    paragraph=0,
                    duration=2_000_000 / 44100,
                    pause_seconds=0.0,
                )
                self.second_chunk_started.set()
                yield server.PcmChunk(
                    pcm=b"\x01\x00" * 4,
                    sample_rate=44100,
                    channels=1,
                    paragraph=0,
                    duration=4 / 44100,
                    pause_seconds=0.0,
                )

        engine = _PrefetchEngine()
        sock_path = Path(self.tmp.name) / "prefetch.sock"
        stream_server = server._UnixServer(
            str(sock_path),
            server._RequestHandler,
            engine,  # type: ignore[arg-type]
        )
        server_thread = threading.Thread(target=stream_server.serve_forever, daemon=True)
        server_thread.start()

        release_playback = threading.Event()

        class _BlockedPlaybackSink:
            def __init__(self) -> None:
                self.data = bytearray()
                self.stalled = threading.Event()

            def write(self, data: bytes) -> int:
                if not self.stalled.is_set():
                    self.stalled.set()
                    if not release_playback.wait(5.0):
                        raise TimeoutError("test did not release playback")
                self.data.extend(data)
                return len(data)

            def flush(self) -> None:
                pass

        sink = _BlockedPlaybackSink()
        result: dict[str, Any] = {}

        def worker() -> None:
            try:
                result["header"] = client.stream_request(
                    sock_path,
                    {
                        "cmd": "synthesize",
                        "text": "一。二。",
                        "voice": "default",
                        "stream": True,
                    },
                    timeout=5.0,
                    sink=sink,
                )
            except Exception as exc:  # pragma: no cover - assertion reports it
                result["error"] = exc

        worker_thread = threading.Thread(target=worker, daemon=True)
        try:
            worker_thread.start()
            self.assertTrue(
                sink.stalled.wait(5.0),
                msg=f"playback never blocked: {result!r}",
            )
            # The next chunk must be synthesized on a worker while sending chunk 1
            # blocks on playback backpressure, so playback has no synthesis gap.
            self.assertTrue(
                engine.second_chunk_started.wait(5.0),
                "chunk 2 synthesis waited for chunk 1 playback to finish",
            )
            release_playback.set()
            worker_thread.join(timeout=5.0)
            self.assertFalse(worker_thread.is_alive())
            self.assertNotIn("error", result)
            self.assertEqual(result["header"]["type"], "done")
            self.assertEqual(len(sink.data), 44 + 4_000_000 + 8)
        finally:
            release_playback.set()
            stream_server.shutdown()
            stream_server.server_close()
            server_thread.join(timeout=2)

    def test_streaming_reports_error_after_earlier_chunk(self) -> None:
        class _FailingStreamEngine:
            sample_rate = 100

            def iter_pcm_chunks(self, **_kwargs: Any):
                yield server.PcmChunk(
                    pcm=b"\x01\x00" * 4,
                    sample_rate=100,
                    channels=1,
                    paragraph=0,
                    duration=0.04,
                    pause_seconds=0.0,
                )
                raise RuntimeError("second chunk failed")

        sock_path = Path(self.tmp.name) / "stream-mid-error.sock"
        stream_server = server._UnixServer(
            str(sock_path),
            server._RequestHandler,
            _FailingStreamEngine(),  # type: ignore[arg-type]
        )
        server_thread = threading.Thread(target=stream_server.serve_forever, daemon=True)
        server_thread.start()
        sink = io.BytesIO()
        try:
            with self.assertRaisesRegex(RuntimeError, "second chunk failed"):
                client.stream_request(
                    sock_path,
                    {
                        "cmd": "synthesize",
                        "text": "一。二。",
                        "voice": "default",
                        "stream": True,
                    },
                    timeout=5.0,
                    sink=sink,
                )
            self.assertEqual(len(sink.getvalue()), 44 + 8)
        finally:
            stream_server.shutdown()
            stream_server.server_close()
            server_thread.join(timeout=2)

    def test_streaming_send_survives_backpressure_beyond_request_timeout(self) -> None:
        class _LargeStreamEngine:
            sample_rate = 44100

            def iter_pcm_chunks(self, **_kwargs: Any):
                yield server.PcmChunk(
                    pcm=b"\x00\x00" * 600_000,
                    sample_rate=44100,
                    channels=1,
                    paragraph=0,
                    duration=600_000 / 44100,
                    pause_seconds=0.0,
                )

        sock_path = Path(self.tmp.name) / "backpressure.sock"
        stream_server = server._UnixServer(
            str(sock_path),
            server._RequestHandler,
            _LargeStreamEngine(),  # type: ignore[arg-type]
        )
        server_thread = threading.Thread(target=stream_server.serve_forever, daemon=True)
        server_thread.start()

        class _SlowSink:
            def __init__(self) -> None:
                self.data = bytearray()
                self._slept = False
                self.writes = 0

            def write(self, data: bytes) -> int:
                if not self._slept:
                    self._slept = True
                    # Stall the reader so the server's send buffer fills and sendall
                    # would exceed the request-read timeout without the fix.
                    time.sleep(0.3)
                self.data.extend(data)
                return len(data)

            def flush(self) -> None:
                pass

        sink = _SlowSink()
        try:
            with patch.object(server, "CLIENT_IO_TIMEOUT", 0.05):
                done = client.stream_request(
                    sock_path,
                    {
                        "cmd": "synthesize",
                        "text": "long",
                        "voice": "default",
                        "stream": True,
                    },
                    timeout=5.0,
                    sink=sink,
                )
            self.assertEqual(done["type"], "done")
            self.assertEqual(len(sink.data), 44 + 1_200_000)
        finally:
            stream_server.shutdown()
            stream_server.server_close()
            server_thread.join(timeout=2)

    def test_streaming_request_reports_split_voice_error_without_audio(self) -> None:
        runtime = _FakeLongTextRuntime(seconds_per_char=0.001)
        engine = _make_long_text_engine(runtime)
        sock_path = Path(self.tmp.name) / "stream-error.sock"
        stream_server = server._UnixServer(
            str(sock_path),
            server._RequestHandler,
            engine,  # type: ignore[arg-type]
        )
        server_thread = threading.Thread(target=stream_server.serve_forever, daemon=True)
        server_thread.start()
        sink = io.BytesIO()
        try:
            with self.assertRaisesRegex(RuntimeError, "invalid_argument"):
                client.stream_request(
                    sock_path,
                    {
                        "cmd": "synthesize",
                        "text": "一。二。",
                        "voice": "none",
                        "stream": True,
                    },
                    timeout=5.0,
                    sink=sink,
                )
            self.assertEqual(sink.getvalue(), b"")
        finally:
            stream_server.shutdown()
            stream_server.server_close()
            server_thread.join(timeout=2)

    def test_client_reports_server_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "boom"):
            client.send_request(
                self.sock_path,
                {"cmd": "synthesize", "text": "TRIGGER_ERROR"},
            )

    def test_client_reports_missing_socket(self) -> None:
        missing = Path(self.tmp.name) / "missing.sock"
        with self.assertRaises(FileNotFoundError):
            client.send_request(missing, {"cmd": "ping"})

    def test_client_rejects_invalid_connect_wait_env(self) -> None:
        stderr = io.StringIO()
        with (
            patch.dict(os.environ, {"IRODORI_SPD_CONNECT_WAIT": "-1"}),
            contextlib.redirect_stderr(stderr),
        ):
            rc = client.main(["--socket", str(self.sock_path), "--ping"])
        self.assertEqual(rc, 1)
        self.assertIn("IRODORI_SPD_CONNECT_WAIT", stderr.getvalue())

    def test_client_connect_wait_waits_for_socket_to_appear(self) -> None:
        late_socket = Path(self.tmp.name) / "late.sock"
        late_server: list[server._UnixServer] = []
        startup_error: list[BaseException] = []

        def start_late_server() -> None:
            time.sleep(0.25)
            try:
                late_server.append(
                    server._UnixServer(
                        str(late_socket),
                        server._RequestHandler,
                        self.engine,  # type: ignore[arg-type]
                    )
                )
                late_server[0].serve_forever()
            except BaseException as exc:  # pragma: no cover - assertion reports it
                startup_error.append(exc)

        thread = threading.Thread(target=start_late_server, daemon=True)
        thread.start()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = client.main(
                    [
                        "--socket",
                        str(late_socket),
                        "--connect-wait",
                        "2",
                        "--timeout",
                        "2",
                        "--ping",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(startup_error, [])
            self.assertTrue(json.loads(out.getvalue())["ok"])
        finally:
            if late_server:
                late_server[0].shutdown()
                late_server[0].server_close()
            thread.join(timeout=2)

    def test_client_auto_connect_wait_uses_active_user_service(self) -> None:
        late_socket = Path(self.tmp.name) / "auto-late.sock"
        late_server: list[server._UnixServer] = []

        def start_late_server() -> None:
            time.sleep(0.25)
            late_server.append(
                server._UnixServer(
                    str(late_socket),
                    server._RequestHandler,
                    self.engine,  # type: ignore[arg-type]
                )
            )
            late_server[0].serve_forever()

        thread = threading.Thread(target=start_late_server, daemon=True)
        thread.start()
        try:
            with patch.object(client, "_daemon_service_active", return_value=True) as active:
                header, _ = client.send_request(
                    late_socket,
                    {"cmd": "ping"},
                    timeout=2.0,
                    wait_seconds=None,
                )
            self.assertTrue(header["ok"])
            active.assert_called()
        finally:
            if late_server:
                late_server[0].shutdown()
                late_server[0].server_close()
            thread.join(timeout=2)

    def test_client_auto_connect_wait_fails_fast_when_service_inactive(self) -> None:
        missing = Path(self.tmp.name) / "auto-missing.sock"
        started = time.monotonic()
        with patch.object(client, "_daemon_service_active", return_value=False):
            with self.assertRaises(FileNotFoundError):
                client.send_request(
                    missing,
                    {"cmd": "ping"},
                    timeout=5.0,
                    wait_seconds=None,
                )
        self.assertLess(time.monotonic() - started, 1.0)

    def test_client_skips_blank_text(self) -> None:
        with patch("speech_dispatcher.client.send_request") as mock_send:
            rc = client.main(["--socket", str(self.sock_path), "--text", "   "])
        self.assertEqual(rc, 0)
        mock_send.assert_not_called()

    def test_output_module_invokes_client_with_japanese_and_quotes(self) -> None:
        out_wav = Path(self.tmp.name) / "captured.wav"
        template = (REPO_ROOT / "speech_dispatcher" / "irodori.conf").read_text(encoding="utf-8")
        rendered = template.replace('PlayCommand "play -q -"', f"PlayCommand \"cat > '{out_wav}'\"")
        conf_path = Path(self.tmp.name) / "irodori.conf"
        conf_path.write_text(rendered, encoding="utf-8")

        env = os.environ.copy()
        env["IRODORI_SPD_SOCKET"] = str(self.sock_path)

        proc = subprocess.Popen(
            [
                sys.executable,
                str(REPO_ROOT / "speech_dispatcher" / "sd_irodori.py"),
                str(conf_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def _read_until(prefix: str) -> list[str]:
            lines: list[str] = []
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise AssertionError(f"EOF waiting for {prefix!r}; got {lines!r}")
                lines.append(line.strip())
                if line.startswith(prefix):
                    return lines

        try:
            proc.stdin.write("INIT\n")
            proc.stdin.flush()
            _read_until("299 OK")

            proc.stdin.write("AUDIO\naudio_output_method=server\n.\n")
            proc.stdin.flush()
            _read_until("300")
            proc.stdin.write("AUDIO\naudio_output_method=pulse\n.\n")
            proc.stdin.flush()
            _read_until("203 OK AUDIO INITIALIZED")

            proc.stdin.write("LIST VOICES\n")
            proc.stdin.flush()
            voice_lines = _read_until("200 OK")
            self.assertIn("200-default\tja\tFEMALE1", voice_lines)
            self.assertIn("200-girl\ten\tCHILD_FEMALE", voice_lines)
            proc.stdin.write("LIST VOICES ja\n")
            proc.stdin.flush()
            ja_lines = _read_until("200 OK")
            self.assertIn("200-default\tja\tFEMALE1", ja_lines)
            self.assertFalse(any("\ten\t" in line for line in ja_lines))

            proc.stdin.write("SET\nlanguage=ja\nrate=50\nvolume=80\nvoice=female2\n.\n")
            proc.stdin.flush()
            _read_until("203 OK SETTINGS RECEIVED")

            text = "こんにちは It's $(id) `uname`!"
            proc.stdin.write(f"SPEAK\n<speak>{text}</speak>\n.\n")
            proc.stdin.flush()
            _read_until("702 END")

            proc.stdin.write("SET\nsynthesis_voice=whisper_female\n.\n")
            proc.stdin.flush()
            _read_until("203 OK SETTINGS RECEIVED")
            proc.stdin.write("SPEAK\nささやきテスト\n.\n")
            proc.stdin.flush()
            _read_until("702 END")

            # Larger than Linux's 128 KiB MAX_ARG_STRLEN: the module must stream it to
            # client.py over stdin instead of embedding it in a shell command.
            long_text = "これは長い文章です。This is a long sentence. " * 3000
            self.assertGreater(len(long_text.encode("utf-8")), 128 * 1024)
            proc.stdin.write(f"SPEAK\n{long_text}\n.\n")
            proc.stdin.flush()
            _read_until("702 END")

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()

        self.assertTrue(out_wav.exists(), "output module did not write captured WAV")
        self.assertEqual(len(self.engine.calls), 3)
        call = self.engine.calls[0]
        self.assertEqual(call["text"], text)
        self.assertEqual(call["voice"], "calm_female")
        self.assertEqual(call["rate"], 50.0)
        self.assertEqual(call["volume"], 80.0)
        self.assertEqual(call["language"], "ja")
        self.assertEqual(self.engine.calls[1]["voice"], "whisper_female")
        self.assertEqual(self.engine.calls[2]["text"], long_text)
        with wave.open(str(out_wav), "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 160)

    def test_output_module_pause_resume_stop_and_quit(self) -> None:
        template = (REPO_ROOT / "speech_dispatcher" / "irodori.conf").read_text(encoding="utf-8")
        rendered = template.replace(
            'PlayCommand "play -q -"', 'PlayCommand "cat > /dev/null; sleep 30"'
        )
        conf_path = Path(self.tmp.name) / "pause-irodori.conf"
        conf_path.write_text(rendered, encoding="utf-8")
        env = os.environ.copy()
        env["IRODORI_SPD_SOCKET"] = str(self.sock_path)
        proc = subprocess.Popen(
            [
                sys.executable,
                str(REPO_ROOT / "speech_dispatcher" / "sd_irodori.py"),
                str(conf_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def _read_until(prefix: str) -> list[str]:
            lines: list[str] = []
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise AssertionError(f"EOF waiting for {prefix!r}; got {lines!r}")
                lines.append(line.strip())
                if line.startswith(prefix):
                    return lines

        try:
            proc.stdin.write("INIT\n")
            proc.stdin.flush()
            _read_until("299 OK")
            proc.stdin.write("SET\nlanguage=ja\nvoice=female2\n.\n")
            proc.stdin.flush()
            _read_until("203 OK SETTINGS RECEIVED")
            text = "一時停止と再開のテスト"
            proc.stdin.write(f"SPEAK\n{text}\n.\n")
            proc.stdin.flush()
            _read_until("701 BEGIN")
            deadline = time.monotonic() + 2.0
            while len(self.engine.calls) < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.engine.calls), 1)
            proc.stdin.write("PAUSE\n")
            proc.stdin.flush()
            _read_until("704 PAUSED")
            self.assertEqual(len(self.engine.calls), 1)
            # Speech Dispatcher resumes by replaying the paused text wrapped with
            # resume markers; the module continues the existing process instead of
            # synthesizing the utterance again.
            proc.stdin.write(f"SPEAK\n<speak> speak {text}  speak </speak>\n.\n")
            proc.stdin.flush()
            _read_until("200 OK SPEAKING")
            self.assertEqual(len(self.engine.calls), 1)
            proc.stdin.write("STOP\n")
            proc.stdin.flush()
            _read_until("703 STOP")
            started = time.monotonic()
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
            self.assertLess(time.monotonic() - started, 2.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()

    def test_output_module_survives_missing_daemon_and_speaks_after_start(self) -> None:
        late_socket = Path(self.tmp.name) / "late-generic.sock"
        out_wav = Path(self.tmp.name) / "late-captured.wav"
        template = (REPO_ROOT / "speech_dispatcher" / "irodori.conf").read_text(encoding="utf-8")
        rendered = template.replace('PlayCommand "play -q -"', f"PlayCommand \"cat > '{out_wav}'\"")
        conf_path = Path(self.tmp.name) / "late-irodori.conf"
        conf_path.write_text(rendered, encoding="utf-8")

        env = os.environ.copy()
        env["IRODORI_SPD_SOCKET"] = str(late_socket)
        env["IRODORI_SPD_CONNECT_WAIT"] = "0"

        proc = subprocess.Popen(
            [
                sys.executable,
                str(REPO_ROOT / "speech_dispatcher" / "sd_irodori.py"),
                str(conf_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def _read_until(prefix: str) -> list[str]:
            lines: list[str] = []
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise AssertionError(f"EOF waiting for {prefix!r}; got {lines!r}")
                lines.append(line.strip())
                if line.startswith(prefix):
                    return lines

        late_server: list[server._UnixServer] = []
        late_thread: threading.Thread | None = None
        try:
            proc.stdin.write("INIT\n")
            proc.stdin.flush()
            _read_until("299 OK")
            proc.stdin.write("SET\nlanguage=ja\nvoice=female1\n.\n")
            proc.stdin.flush()
            _read_until("203 OK SETTINGS RECEIVED")

            # The daemon is not running yet. The module must stay alive instead of
            # exiting on the client's nonzero status and requiring a Dispatcher restart.
            proc.stdin.write("SPEAK\n最初の発話\n.\n")
            proc.stdin.flush()
            _read_until("702 END")
            self.assertIsNone(proc.poll())

            late_server.append(
                server._UnixServer(
                    str(late_socket),
                    server._RequestHandler,
                    self.engine,  # type: ignore[arg-type]
                )
            )
            late_thread = threading.Thread(target=late_server[0].serve_forever, daemon=True)
            late_thread.start()
            if out_wav.exists():
                out_wav.unlink()

            proc.stdin.write("SPEAK\n二回目の発話\n.\n")
            proc.stdin.flush()
            _read_until("702 END")
            self.assertIsNone(proc.poll())

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        finally:
            if late_server:
                late_server[0].shutdown()
                late_server[0].server_close()
            if late_thread is not None:
                late_thread.join(timeout=2)
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()

        self.assertTrue(out_wav.exists(), "output module did not speak after daemon started")
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.engine.calls[0]["text"], "二回目の発話")
        with wave.open(str(out_wav), "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 160)

    def test_install_script_renders_configs_to_custom_xdg(self) -> None:
        home_dir = Path(self.tmp.name) / "home"
        xdg_dir = Path(self.tmp.name) / "xdg"
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["XDG_CONFIG_HOME"] = str(xdg_dir)
        env["PYTHON_BIN"] = sys.executable
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh"), "--systemd"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        mod_conf = xdg_dir / "speech-dispatcher" / "modules" / "irodori.conf"
        mod_launcher = home_dir / ".local" / "libexec" / "speech-dispatcher-modules" / "sd_irodori"
        speechd_conf = xdg_dir / "speech-dispatcher" / "speechd.conf"
        cfg_json = xdg_dir / "irodori-tts-spd" / "config.json"
        unit = xdg_dir / "systemd" / "user" / "irodori-tts-spd.service"
        self.assertTrue(mod_conf.exists())
        self.assertTrue(mod_launcher.exists())
        self.assertTrue(os.access(mod_launcher, os.X_OK))
        self.assertTrue(speechd_conf.exists())
        self.assertIn(
            f'AddModule "irodori" "{mod_launcher}" "{mod_conf}"',
            speechd_conf.read_text(encoding="utf-8"),
        )
        self.assertTrue(cfg_json.exists())
        self.assertTrue((xdg_dir / "irodori-tts-spd" / "voices" / "default.wav").exists())
        self.assertTrue(unit.exists())
        self.assertIn("PlayCommand", mod_conf.read_text(encoding="utf-8"))
        self.assertNotIn("__PYTHON__", mod_conf.read_text(encoding="utf-8"))
        self.assertNotIn("__REPO_ROOT__", mod_conf.read_text(encoding="utf-8"))
        launcher_text = mod_launcher.read_text(encoding="utf-8")
        self.assertIn(sys.executable, launcher_text)
        self.assertIn(str(REPO_ROOT / "speech_dispatcher" / "sd_irodori.py"), launcher_text)
        self.assertIn(str(mod_launcher), proc.stdout)
        self.assertIn(str(mod_conf), proc.stdout)
        unit_text = unit.read_text(encoding="utf-8")
        self.assertNotIn("__PYTHON__", unit_text)
        self.assertNotIn("__REPO_ROOT__", unit_text)
        self.assertNotIn("__CONFIG_PATH__", unit_text)
        self.assertIn(str(cfg_json), unit_text)
        self.assertIn(f"ExecStart={sys.executable} ", unit_text)
        # Running install again must not overwrite an existing config.json.
        sentinel = '{"hf_checkpoint": "custom/repo", "voices": {"default": {}}}\n'
        cfg_json.write_text(sentinel, encoding="utf-8")
        proc2 = subprocess.run(
            ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
        self.assertEqual(cfg_json.read_text(encoding="utf-8"), sentinel)
        self.assertTrue(shutil.which("python3") is not None)

    def test_install_script_update_voices_overwrites_existing(self) -> None:
        home_dir = Path(self.tmp.name) / "home-update"
        xdg_dir = Path(self.tmp.name) / "xdg-update"
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["XDG_CONFIG_HOME"] = str(xdg_dir)
        env["PYTHON_BIN"] = sys.executable
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        dest = xdg_dir / "irodori-tts-spd" / "voices" / "default.wav"
        source = REPO_ROOT / "speech_dispatcher" / "voices" / "default.wav"
        self.assertTrue(dest.exists())
        dest.write_bytes(b"stale voice")
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(dest.read_bytes(), b"stale voice")
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh"), "--update-voices"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(dest.read_bytes(), source.read_bytes())

    def test_install_script_reset_restores_bundled_defaults(self) -> None:
        home_dir = Path(self.tmp.name) / "home-reset"
        xdg_dir = Path(self.tmp.name) / "xdg-reset"
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["XDG_CONFIG_HOME"] = str(xdg_dir)
        env["PYTHON_BIN"] = sys.executable
        install = ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh")]
        proc = subprocess.run(
            [*install, "--systemd"], env=env, capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        mod_conf = xdg_dir / "speech-dispatcher" / "modules" / "irodori.conf"
        mod_launcher = home_dir / ".local" / "libexec" / "speech-dispatcher-modules" / "sd_irodori"
        cfg_json = xdg_dir / "irodori-tts-spd" / "config.json"
        unit = xdg_dir / "systemd" / "user" / "irodori-tts-spd.service"
        voice = xdg_dir / "irodori-tts-spd" / "voices" / "default.wav"
        cfg_json.write_text('{"custom": true}\n', encoding="utf-8")
        mod_conf.write_text("stale module\n", encoding="utf-8")
        mod_launcher.write_text("stale launcher\n", encoding="utf-8")
        mod_launcher.chmod(0o644)
        unit.write_text("stale unit\n", encoding="utf-8")
        voice.write_bytes(b"stale voice")

        proc = subprocess.run(
            [*install, "--systemd", "--reset"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(
            cfg_json.read_bytes(),
            (REPO_ROOT / "speech_dispatcher" / "config.example.json").read_bytes(),
        )
        self.assertEqual(
            voice.read_bytes(),
            (REPO_ROOT / "speech_dispatcher" / "voices" / "default.wav").read_bytes(),
        )
        self.assertIn("PlayCommand", mod_conf.read_text(encoding="utf-8"))
        self.assertNotIn("__PYTHON__", mod_conf.read_text(encoding="utf-8"))
        self.assertTrue(os.access(mod_launcher, os.X_OK))
        self.assertIn(
            str(REPO_ROOT / "speech_dispatcher" / "sd_irodori.py"),
            mod_launcher.read_text(encoding="utf-8"),
        )
        self.assertIn("ExecStart=", unit.read_text(encoding="utf-8"))
        self.assertIn("Reset", proc.stdout)
        self.assertIn("Restored", proc.stdout)

    def test_install_script_uninstall_and_purge(self) -> None:
        home_dir = Path(self.tmp.name) / "home-uninstall"
        xdg_dir = Path(self.tmp.name) / "xdg-uninstall"
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["XDG_CONFIG_HOME"] = str(xdg_dir)
        env["PYTHON_BIN"] = sys.executable
        install = ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh")]
        proc = subprocess.run(
            [*install, "--systemd"], env=env, capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        mod_conf = xdg_dir / "speech-dispatcher" / "modules" / "irodori.conf"
        mod_launcher = home_dir / ".local" / "libexec" / "speech-dispatcher-modules" / "sd_irodori"
        speechd_conf = xdg_dir / "speech-dispatcher" / "speechd.conf"
        unit = xdg_dir / "systemd" / "user" / "irodori-tts-spd.service"
        cfg_dir = xdg_dir / "irodori-tts-spd"
        self.assertTrue(mod_conf.exists())
        self.assertTrue(mod_launcher.exists())
        self.assertTrue(speechd_conf.exists())
        speechd_conf.write_text(
            speechd_conf.read_text(encoding="utf-8")
            + 'DefaultModule irodori\nLanguageDefaultModule "ja" "irodori"\n',
            encoding="utf-8",
        )
        self.assertTrue(unit.exists())
        self.assertTrue((cfg_dir / "config.json").exists())

        proc = subprocess.run(
            [*install, "--uninstall"], env=env, capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertFalse(mod_conf.exists())
        self.assertFalse(mod_launcher.exists())
        self.assertFalse(unit.exists())
        self.assertNotIn('AddModule "irodori"', speechd_conf.read_text(encoding="utf-8"))
        self.assertNotIn("DefaultModule irodori", speechd_conf.read_text(encoding="utf-8"))
        self.assertNotIn(
            'LanguageDefaultModule "ja" "irodori"', speechd_conf.read_text(encoding="utf-8")
        )
        self.assertTrue((cfg_dir / "config.json").exists())
        self.assertTrue((cfg_dir / "voices" / "default.wav").exists())
        self.assertIn("--purge", proc.stdout)

        proc = subprocess.run(
            [*install, "--uninstall", "--purge"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertFalse(cfg_dir.exists())

        for bad_args in (
            ["--purge"],
            ["--uninstall", "--systemd"],
            ["--uninstall", "--update-voices"],
            ["--uninstall", "--reset"],
        ):
            with self.subTest(bad_args=bad_args):
                proc = subprocess.run(
                    [*install, *bad_args], env=env, capture_output=True, text=True, check=False
                )
                self.assertNotEqual(proc.returncode, 0)

    def test_install_script_rejects_missing_python(self) -> None:
        xdg_dir = Path(self.tmp.name) / "xdg-invalid"
        env = os.environ.copy()
        env["XDG_CONFIG_HOME"] = str(xdg_dir)
        env["PYTHON_BIN"] = "definitely-missing-python-for-test"
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "speech_dispatcher" / "install.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Python interpreter not found", proc.stderr)


if __name__ == "__main__":
    unittest.main()
