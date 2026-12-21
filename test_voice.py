"""Tests for engine.voice_engine (CPU-only STT/TTS)."""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

from engine.voice_engine import (
    ALLOWED_TTS_BACKENDS,
    ALLOWED_WHISPER_MODELS,
    VoiceEngine,
    strip_for_speech,
)


class _FakeSegment:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeWhisperModel:
    last_init = None
    last_transcribe_kwargs = None

    def __init__(self, model_name: str, device: str = "cpu", compute_type: str = "int8") -> None:
        _FakeWhisperModel.last_init = (model_name, device, compute_type)
        self.model_name = model_name

    def transcribe(self, path: str, **kwargs):
        _FakeWhisperModel.last_transcribe_kwargs = dict(kwargs)
        return [_FakeSegment("Hello world."), _FakeSegment("  Voice test  ")], {"language": "en"}


class TestVoiceEngine(unittest.TestCase):
    def test_allowed_constants(self) -> None:
        self.assertEqual(ALLOWED_WHISPER_MODELS, ("tiny.en", "base.en", "medium.en"))
        self.assertEqual(
            ALLOWED_TTS_BACKENDS, ("auto", "kokoro", "piper", "pyttsx3", "browser")
        )

    def test_get_status_schema(self) -> None:
        engine = VoiceEngine()
        status = engine.get_status()
        expected_keys = {
            "faster_whisper",
            "kokoro_onnx",
            "piper",
            "pyttsx3",
            "soundfile",
            "whisper_models",
            "loaded_whisper_model",
            "kokoro_ready",
            "piper_ready",
            "recommended_tts_backend",
            "notes",
        }
        self.assertTrue(expected_keys.issubset(status.keys()))
        for key in ("faster_whisper", "kokoro_onnx", "piper", "pyttsx3", "soundfile", "kokoro_ready", "piper_ready"):
            self.assertIsInstance(status[key], bool)
        self.assertEqual(status["whisper_models"], list(ALLOWED_WHISPER_MODELS))
        self.assertIn(status["recommended_tts_backend"], ALLOWED_TTS_BACKENDS)
        self.assertIsInstance(status["notes"], str)

    def test_strip_for_speech(self) -> None:
        raw = (
            "# Heading\n"
            "Check **bold**, *italic*, `inline_fn()`, and [docs](https://example.com).\n"
            "See https://example.com/path too.\n"
            "```python\nprint('hi')\n```\n"
            "- Item one\n"
            "> Quoted line"
        )
        cleaned = strip_for_speech(raw)
        self.assertIn("code block", cleaned)
        self.assertIn("Heading", cleaned)
        self.assertIn("bold", cleaned)
        self.assertIn("docs", cleaned)
        self.assertIn("inline_fn()", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertEqual(VoiceEngine.strip_for_speech(raw), cleaned)

    def test_strip_for_speech_humanizes_emojis(self) -> None:
        self.assertEqual(strip_for_speech("That's hilarious 😂😂😂"), "That's hilarious, haha")
        self.assertEqual(strip_for_speech("Wait 🤔"), "Wait, hmm")
        self.assertEqual(strip_for_speech("Here you go 🍎🍎"), "Here you go")
        self.assertEqual(strip_for_speech("We did it! 🎉🔥"), "We did it! woohoo, that's awesome")
        self.assertEqual(strip_for_speech("Got it 🫡"), "Got it, got it")
        self.assertEqual(strip_for_speech("Nailed it 🎯💯"), "Nailed it, nailed it, one hundred percent")
        self.assertEqual(strip_for_speech("I'm laughing so hard 💀"), "I'm laughing so hard, I'm dead, haha")
        self.assertEqual(strip_for_speech("Nice pasta 🤌"), "Nice pasta, chef's kiss")
        self.assertEqual(strip_for_speech("Check this 👀✅📌"), "Check this, look")
        self.assertNotIn("🍎", strip_for_speech("Two apples 🍎🍎"))

    def test_transcribe_validation_errors(self) -> None:
        engine = VoiceEngine()
        with self.assertRaises(ValueError):
            engine.transcribe_bytes(b"", ext=".webm", model_name="base.en")
        with self.assertRaises(ValueError):
            engine.transcribe_bytes(b"RIFFdata", ext=".webm", model_name="large-v3")

    def test_synthesize_browser_backend_rejected(self) -> None:
        engine = VoiceEngine()
        with self.assertRaises(ValueError):
            engine.synthesize_wav("Hello", backend="browser")

    def test_transcribe_bytes_mocked_whisper(self) -> None:
        fake_mod = types.SimpleNamespace(WhisperModel=_FakeWhisperModel)
        engine = VoiceEngine()
        with mock.patch.dict(sys.modules, {"faster_whisper": fake_mod}):
            result = engine.transcribe_bytes(b"fake-audio-bytes", ext=".wav", model_name="tiny.en")
        self.assertEqual(result["text"], "Hello world. Voice test")
        self.assertEqual(result["language"], "en")
        self.assertEqual(result["model"], "tiny.en")
        self.assertIsInstance(result["duration_ms"], float)
        self.assertEqual(_FakeWhisperModel.last_init, ("tiny.en", "cpu", "int8"))
        self.assertEqual(
            _FakeWhisperModel.last_transcribe_kwargs,
            {"beam_size": 1, "vad_filter": True, "language": "en"},
        )
        self.assertEqual(engine.get_status()["loaded_whisper_model"], "tiny.en")

        # Switching model evicts the previous one and loads the new one on CPU int8
        with mock.patch.dict(sys.modules, {"faster_whisper": fake_mod}):
            result2 = engine.transcribe_bytes(b"fake-audio-bytes", ext=".webm", model_name="base.en")
        self.assertEqual(result2["model"], "base.en")
        self.assertEqual(_FakeWhisperModel.last_init, ("base.en", "cpu", "int8"))
        self.assertEqual(engine.get_status()["loaded_whisper_model"], "base.en")

    def test_synthesize_wav_produces_valid_wav(self) -> None:
        engine = VoiceEngine()
        try:
            wav_bytes, backend_used = engine.synthesize_wav("Hello from local voice.", backend="auto", speed=1.0)
        except Exception as exc:
            # Skip gracefully only if pyttsx3 cannot initialize on a headless audio environment
            if "pyttsx3" in str(exc).lower() or engine.get_status()["recommended_tts_backend"] == "pyttsx3":
                self.skipTest(f"Skipping TTS synthesis on headless/unavailable audio device: {exc}")
            raise

        self.assertIn(backend_used, ("kokoro", "piper", "pyttsx3"))
        self.assertGreater(len(wav_bytes), 44)
        self.assertEqual(wav_bytes[:4], b"RIFF")
        self.assertEqual(wav_bytes[8:12], b"WAVE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
