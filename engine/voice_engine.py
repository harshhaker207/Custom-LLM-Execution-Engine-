"""CPU-only local Speech-to-Text (STT) and Text-to-Speech (TTS) engine.

Designed for low-VRAM setups where the LLM occupies most of GPU memory, so
both Whisper transcription and local TTS synthesis run strictly on CPU.
"""

from __future__ import annotations

import gc
import importlib.util
import io
import os
import re
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ALLOWED_WHISPER_MODELS: Tuple[str, ...] = ("tiny.en", "base.en", "medium.en")
ALLOWED_TTS_BACKENDS: Tuple[str, ...] = ("auto", "kokoro", "piper", "pyttsx3", "browser")

_SAFE_AUDIO_EXTS = {".wav", ".webm", ".ogg", ".mp3", ".m4a", ".flac", ".mp4"}
_DEFAULT_VOICE_DIR = Path(__file__).resolve().parent.parent / "models_voice"
_DEFAULT_KOKORO_MODEL = "kokoro-v1.0.onnx"
_DEFAULT_KOKORO_VOICES = "voices-v1.0.bin"
_DEFAULT_KOKORO_VOICE = "af_heart"
_DEFAULT_PYTTSX3_RATE = 175

_RE_FENCED_CODE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_RE_INLINE_CODE = re.compile(r"`([^`]+)`")
_RE_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_RE_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_HR = re.compile(r"(?m)^\s*([-*_]){3,}\s*$")
_RE_HEADING = re.compile(r"(?m)^\s*#{1,6}\s*")
_RE_BLOCKQUOTE = re.compile(r"(?m)^\s*>+\s?")
_RE_BULLET = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
_RE_BOLD_ITALIC = re.compile(r"(\*\*|__|~~|\*)")
_RE_UNDERSCORE_EMPH = re.compile(r"(?<!\w)_+|_+(?!\w)")
_RE_WHITESPACE = re.compile(r"\s+")

# Map expressive emojis to natural spoken feelings/interjections so TTS never
# reads literal Unicode names like "smiling face with smiling eyes".
# Decorative/object emojis (fruit, vehicles, tools, flags, etc.) are stripped
# silently by `_RE_REMAINING_EMOJI`.
_EMOJI_FEELINGS: Dict[str, str] = {
    # Laughter / joy / humor
    "😂": "haha",
    "🤣": "haha",
    "😆": "haha",
    "😹": "haha",
    "😀": "yay",
    "😃": "yay",
    "😄": "yay",
    "😁": "yay",
    "😸": "yay",
    "😺": "happy",
    "🥳": "woohoo",
    "🎉": "woohoo",
    "🎊": "woohoo",
    "🥂": "cheers",
    "🍻": "cheers",
    "🍾": "celebrate",
    "🤪": "so goofy",
    "😜": "hehe",
    "😝": "hehe",
    "😛": "hehe",
    "🙃": "oh well",
    "🤡": "oops, silly me",
    "💀": "I'm dead, haha",
    "☠️": "yikes",
    "☠": "yikes",
    # Warmth / affection / love / sweetness
    "😊": "that makes me smile",
    "☺️": "that makes me smile",
    "☺": "that makes me smile",
    "😇": "innocent",
    "🥰": "aww",
    "😍": "love that",
    "🤩": "amazing",
    "😘": "aww",
    "😗": "aww",
    "😙": "aww",
    "😚": "aww",
    "😻": "love that",
    "🫶": "love that",
    "🤗": "big hug",
    "🥹": "aww",
    "🥺": "aww",
    "🫠": "melting",
    "🤭": "hehe",
    "🫣": "peeking",
    "😋": "yum",
    "🤤": "yum",
    "😌": "phew",
    "🙂": "",
    "❤️": "love it",
    "❤": "love it",
    "🧡": "love it",
    "💛": "love it",
    "💚": "love it",
    "💙": "love it",
    "💜": "love it",
    "🖤": "love it",
    "🤍": "love it",
    "🤎": "love it",
    "🩷": "love it",
    "🩵": "love it",
    "🩶": "love it",
    "💖": "love it",
    "💗": "love it",
    "💓": "love it",
    "💞": "love it",
    "💕": "love it",
    "💘": "love it",
    "💝": "love it",
    "❣️": "love it",
    "❣": "love it",
    "♥️": "love it",
    "♥": "love it",
    "💋": "aww",
    "🫂": "big hug",
    # Thinking / curiosity / skepticism / neutral
    "🤔": "hmm",
    "🧐": "hmm",
    "🤨": "really?",
    "😕": "hmm, not sure",
    "🫤": "meh",
    "😐": "meh",
    "😑": "ugh",
    "😶": "speechless",
    "😒": "meh",
    "🙄": "ugh",
    "😏": "heh",
    "😉": "wink",
    "🤫": "shh",
    "🤐": "my lips are sealed",
    "🤥": "sure",
    "🤷": "who knows",
    "🤷‍♂️": "who knows",
    "🤷‍♀️": "who knows",
    # Sadness / empathy / hurt
    "😢": "aww",
    "😭": "aww",
    "😿": "aww",
    "😔": "sigh",
    "😞": "aww",
    "😟": "oh no",
    "🙁": "aww",
    "☹️": "aww",
    "☹": "aww",
    "😣": "ugh",
    "😖": "ugh",
    "😫": "ugh",
    "😩": "ugh",
    "😓": "phew",
    "😥": "aww",
    "💔": "ouch",
    "🥀": "sad",
    # Surprise / shock / fear / panic / relief
    "😮": "oh",
    "😯": "oh",
    "😲": "whoa",
    "😱": "whoa",
    "🙀": "whoa",
    "😳": "whoa",
    "🤯": "mind blown",
    "😨": "oh no",
    "😰": "yikes",
    "😬": "yikes",
    "😧": "oh no",
    "😦": "oh no",
    "😵": "whoa",
    "😵‍💫": "whoa",
    "🫨": "whoa",
    "😅": "phew",
    "😮‍💨": "sigh",
    "🥶": "brr",
    "🥵": "phew, so hot",
    # Anger / frustration / annoyance
    "😠": "ugh",
    "😡": "ugh",
    "🤬": "ugh",
    "😤": "ugh",
    "😾": "ugh",
    "👿": "oh no",
    "😈": "heh",
    "🤦": "facepalm",
    "🤦‍♂️": "facepalm",
    "🤦‍♀️": "facepalm",
    "💢": "ugh",
    # Tired / sick / gross
    "😴": "sleepy",
    "🥱": "yawn",
    "😪": "sleepy",
    "🤢": "ew",
    "🤮": "ew",
    "🤧": "achoo",
    "🤒": "ugh, sick",
    "🤕": "ouch",
    "🤑": "nice",
    "🤓": "actually",
    "🤠": "yeehaw",
    # Hands / gestures / greetings
    "👋": "hey",
    "👍": "nice",
    "👎": "nope",
    "👌": "sounds good",
    "🤌": "chef's kiss",
    "✌️": "peace",
    "✌": "peace",
    "🤞": "fingers crossed",
    "🤟": "rock on",
    "🤘": "rock on",
    "👏": "bravo",
    "🙌": "awesome",
    "👐": "awesome",
    "🤲": "please",
    "🙏": "thank you",
    "🤝": "deal",
    "🫡": "got it",
    "🤙": "sounds good",
    "💪": "let's go",
    "✊": "yes",
    "👊": "boom",
    "🤛": "boom",
    "🤜": "boom",
    # Vibes / reactions / emphasis
    "😎": "cool",
    "🔥": "that's awesome",
    "💯": "one hundred percent",
    "💥": "boom",
    "⚡": "zap",
    "✨": "",
    "⭐": "",
    "🌟": "awesome",
    "🏆": "winner",
    "🥇": "first place",
    "👑": "king",
    "🚀": "let's go",
    "🎯": "nailed it",
    "💡": "aha",
    "🔔": "heads up",
    "🚨": "heads up",
    "⚠️": "careful",
    "⚠": "careful",
    "❓": "",
    "❗": "",
    "‼️": "",
    "‼": "",
    "⁉️": "",
    "⁉": "",
    "👻": "boo",
    "💩": "oops",
    "🤖": "beep boop",
    "💤": "zzz",
    "🎶": "",
    "🎵": "",
    "🎼": "",
    "🎧": "",
    "🎤": "",
    "☕": "",
    "🍵": "",
    "🍕": "",
    "🍔": "",
    "🍎": "",
    "🍏": "",
    "🍌": "",
    "🍓": "",
    "🍇": "",
    "🍉": "",
    "🍊": "",
    "🍋": "",
    "🥑": "",
    "🌮": "",
    "🍰": "",
    "🎂": "",
    "🍩": "",
    "🍪": "",
    "🐶": "",
    "🐱": "",
    "🐼": "",
    "🦊": "",
    "🦁": "",
    "🐸": "",
    "🐵": "",
    "🐧": "",
    "🦉": "",
    "🦋": "",
    "🌸": "",
    "🌹": "",
    "🌻": "",
    "🌴": "",
    "🌈": "",
    "☀️": "",
    "☀": "",
    "🌙": "",
    "🌧️": "",
    "❄️": "",
    "❄": "",
    "✅": "",
    "❌": "",
    "❎": "",
    "✔️": "",
    "✔": "",
    "➕": "",
    "➖": "",
    "➡️": "",
    "➡": "",
    "⬅️": "",
    "⬅": "",
    "⬆️": "",
    "⬆": "",
    "⬇️": "",
    "⬇": "",
    "👉": "",
    "👈": "",
    "👆": "",
    "👇": "",
    "📌": "",
    "📍": "",
    "📎": "",
    "📝": "",
    "📚": "",
    "💻": "",
    "📱": "",
    "🧠": "",
    "👀": "look",
    "👁️": "",
    "👂": "",
}

_EMOJI_KEYS_SORTED = sorted(_EMOJI_FEELINGS.keys(), key=len, reverse=True)
_RE_EMOJI_MAP = re.compile(
    "(?:" + "|".join(re.escape(k) for k in _EMOJI_KEYS_SORTED) + ")+"
)
# Strip any remaining Unicode emojis, pictographs, variation selectors, ZWJ, skin tones, and flags
_RE_REMAINING_EMOJI = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # pictographs, emoticons, transport, symbols, extended-A
    "\U00002600-\U000027BF"  # misc symbols & dingbats
    "\U00002300-\U000023FF"  # misc technical
    "\U00002B00-\U00002BFF"  # arrows/stars
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero-width joiner
    "\U0001F3FB-\U0001F3FF"  # skin tone modifiers
    "\U0001F1E6-\U0001F1FF"  # regional indicator flags
    "]+",
    flags=re.UNICODE,
)


def _replace_emoji_run(match: re.Match[str]) -> str:
    run = match.group(0)
    # Emit each distinct feeling in a run at most once (so 😂😂 -> "haha", not "haha haha")
    seen = []
    pos = 0
    while pos < len(run):
        matched_key = None
        for key in _EMOJI_KEYS_SORTED:
            if run.startswith(key, pos):
                matched_key = key
                break
        if matched_key is None:
            pos += 1
            continue
        feeling = _EMOJI_FEELINGS[matched_key]
        if feeling and feeling not in seen:
            seen.append(feeling)
        pos += len(matched_key)
    if not seen:
        return " "
    return ", " + ", ".join(seen) + " "


def _humanize_emojis(text: str) -> str:
    s = _RE_EMOJI_MAP.sub(_replace_emoji_run, text)
    s = _RE_REMAINING_EMOJI.sub(" ", s)
    # Clean stray punctuation spacing like "Hello , haha" -> "Hello, haha" and "did it!, woohoo" -> "did it! woohoo"
    s = re.sub(r"\s+([,.!?])", r"\1", s)
    s = re.sub(r"([.!?]),\s*", r"\1 ", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"^[,.\s]+", "", s)
    return s


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _sanitize_ext(ext: str) -> str:
    cleaned = (ext or ".webm").strip().lower()
    if not cleaned.startswith("."):
        cleaned = f".{cleaned}"
    return cleaned if cleaned in _SAFE_AUDIO_EXTS else ".webm"


def strip_for_speech(text: str) -> str:
    """Clean markdown, fenced code blocks, URLs, and extra whitespace for TTS."""
    if not text:
        return ""
    s = _RE_FENCED_CODE.sub(" code block ", text)
    s = _RE_MD_IMAGE.sub(r"\1", s)
    s = _RE_MD_LINK.sub(r"\1", s)
    s = _RE_INLINE_CODE.sub(r"\1", s)
    s = _RE_URL.sub("", s)
    s = _RE_HR.sub(" ", s)
    s = _RE_HEADING.sub("", s)
    s = _RE_BLOCKQUOTE.sub("", s)
    s = _RE_BULLET.sub("", s)
    s = _RE_BOLD_ITALIC.sub("", s)
    s = _RE_UNDERSCORE_EMPH.sub("", s)
    s = _humanize_emojis(s)
    s = _RE_WHITESPACE.sub(" ", s)
    return s.strip()


class VoiceEngine:
    """Thread-safe, lazy-loading CPU voice engine for STT and TTS."""

    def __init__(self, voice_dir: Optional[os.PathLike[str] | str] = None) -> None:
        self._lock = threading.Lock()
        self._stt_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._voice_dir = Path(voice_dir) if voice_dir is not None else _DEFAULT_VOICE_DIR

        self._whisper_model: Any = None
        self._loaded_whisper_model: Optional[str] = None
        self._last_stt_time: float = 0.0

        self._tts_cancel_gen: int = 0

        self._kokoro: Any = None
        self._kokoro_paths: Optional[Tuple[str, str]] = None

        self._piper_voice: Any = None
        self._piper_model_path: Optional[str] = None

    @staticmethod
    def strip_for_speech(text: str) -> str:
        return strip_for_speech(text)

    def _resolve_kokoro_paths(self) -> Tuple[Optional[Path], Optional[Path]]:
        env_model = os.environ.get("KOKORO_MODEL_PATH", "").strip()
        env_voices = os.environ.get("KOKORO_VOICES_PATH", "").strip()

        model_path = Path(env_model) if env_model else (self._voice_dir / _DEFAULT_KOKORO_MODEL)
        voices_path = Path(env_voices) if env_voices else (self._voice_dir / _DEFAULT_KOKORO_VOICES)

        return (
            model_path if model_path.is_file() else None,
            voices_path if voices_path.is_file() else None,
        )

    def _resolve_piper_model(self) -> Optional[Path]:
        env_model = os.environ.get("PIPER_MODEL_PATH", "").strip()
        if env_model:
            p = Path(env_model)
            return p if p.is_file() else None

        if not self._voice_dir.is_dir():
            return None
        for candidate in sorted(self._voice_dir.glob("*.onnx")):
            if candidate.name.lower().startswith("kokoro"):
                continue
            return candidate
        return None

    def get_status(self) -> Dict[str, Any]:
        """Return availability, readiness, and recommendations for voice backends."""
        has_whisper = _has_module("faster_whisper")
        has_kokoro = _has_module("kokoro_onnx")
        has_piper = _has_module("piper")
        has_pyttsx3 = _has_module("pyttsx3")
        has_soundfile = _has_module("soundfile")

        kokoro_model, kokoro_voices = self._resolve_kokoro_paths()
        kokoro_ready = bool(has_kokoro and has_soundfile and kokoro_model and kokoro_voices)

        piper_model = self._resolve_piper_model()
        piper_ready = bool(has_piper and piper_model)

        if kokoro_ready:
            recommended = "kokoro"
        elif piper_ready:
            recommended = "piper"
        elif has_pyttsx3:
            recommended = "pyttsx3"
        else:
            recommended = "browser"

        notes_parts = []
        if not has_whisper:
            notes_parts.append("faster-whisper not installed (STT unavailable)")
        if has_kokoro and not kokoro_ready:
            notes_parts.append(
                f"kokoro-onnx installed; add {_DEFAULT_KOKORO_MODEL} and "
                f"{_DEFAULT_KOKORO_VOICES} to {self._voice_dir.name}/ or set "
                "KOKORO_MODEL_PATH/KOKORO_VOICES_PATH"
            )
        if not has_piper:
            notes_parts.append("piper not installed (optional)")
        elif not piper_ready:
            notes_parts.append(
                f"piper installed; add a .onnx voice model to {self._voice_dir.name}/ "
                "or set PIPER_MODEL_PATH"
            )
        if recommended == "pyttsx3":
            notes_parts.append("Using pyttsx3 system TTS fallback (CPU-only)")
        elif recommended == "browser":
            notes_parts.append("No local TTS backend ready; using browser speechSynthesis")

        with self._lock:
            loaded_model = self._loaded_whisper_model

        return {
            "faster_whisper": has_whisper,
            "kokoro_onnx": has_kokoro,
            "piper": has_piper,
            "pyttsx3": has_pyttsx3,
            "soundfile": has_soundfile,
            "whisper_models": list(ALLOWED_WHISPER_MODELS),
            "loaded_whisper_model": loaded_model,
            "kokoro_ready": kokoro_ready,
            "piper_ready": piper_ready,
            "recommended_tts_backend": recommended,
            "notes": "; ".join(notes_parts) if notes_parts else "Local CPU voice backends ready.",
        }

    def _get_whisper_model(self, model_name: str) -> Any:
        with self._lock:
            if self._whisper_model is not None and self._loaded_whisper_model == model_name:
                self._last_stt_time = time.monotonic()
                return self._whisper_model

            if self._whisper_model is not None:
                self._whisper_model = None
                self._loaded_whisper_model = None
                self._last_stt_time = 0.0
                gc.collect()

            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. Install it with: pip install faster-whisper"
                ) from exc

            cpu_threads = max(1, min(6, (os.cpu_count() or 4) // 2))
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
            )
            self._whisper_model = model
            self._loaded_whisper_model = model_name
            self._last_stt_time = time.monotonic()
            return model

    def unload_whisper(self) -> bool:
        """Evict the cached Whisper model to free RAM. Returns True if one was loaded."""
        with self._lock:
            if self._whisper_model is None:
                return False
            self._whisper_model = None
            self._loaded_whisper_model = None
            self._last_stt_time = 0.0
            gc.collect()
            return True

    def maybe_unload_idle_whisper(self, idle_seconds: float = 300.0) -> bool:
        """Evict the cached Whisper model if idle for at least ``idle_seconds``."""
        with self._lock:
            if self._whisper_model is None:
                return False
            if (time.monotonic() - self._last_stt_time) < idle_seconds:
                return False
            self._whisper_model = None
            self._loaded_whisper_model = None
            self._last_stt_time = 0.0
            gc.collect()
            return True

    def cancel_tts(self) -> None:
        """Cancel any pending or in-flight TTS synthesis."""
        with self._lock:
            self._tts_cancel_gen += 1

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        ext: str = ".webm",
        model_name: str = "base.en",
    ) -> Dict[str, Any]:
        """Transcribe audio bytes on CPU using faster-whisper."""
        if not audio_bytes:
            raise ValueError("Audio bytes must not be empty.")
        if model_name not in ALLOWED_WHISPER_MODELS:
            raise ValueError(
                f"Invalid Whisper model '{model_name}'. "
                f"Allowed models: {', '.join(ALLOWED_WHISPER_MODELS)}."
            )

        safe_ext = _sanitize_ext(ext)
        t0 = time.perf_counter()

        def _collect_text(segments: Any) -> str:
            parts = []
            for seg in segments:
                chunk = getattr(seg, "text", "")
                if chunk and chunk.strip():
                    parts.append(chunk.strip())
            return " ".join(parts)

        with self._stt_lock:
            model = self._get_whisper_model(model_name)

            try:
                segments, _info = model.transcribe(
                    io.BytesIO(audio_bytes),
                    beam_size=1,
                    vad_filter=True,
                    language="en",
                )
                text = _collect_text(segments)
            except Exception:
                tmp_path: Optional[str] = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=safe_ext) as tmp:
                        tmp.write(audio_bytes)
                        tmp_path = tmp.name

                    segments, _info = model.transcribe(
                        tmp_path,
                        beam_size=1,
                        vad_filter=True,
                        language="en",
                    )
                    text = _collect_text(segments)
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
            finally:
                with self._lock:
                    if self._whisper_model is not None:
                        self._last_stt_time = time.monotonic()

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "text": text,
            "language": "en",
            "model": model_name,
            "duration_ms": duration_ms,
        }

    def _synth_kokoro(self, text: str, voice: str, speed: float) -> bytes:
        if not _has_module("kokoro_onnx"):
            raise RuntimeError("kokoro-onnx is not installed.")
        if not _has_module("soundfile"):
            raise RuntimeError("soundfile is required for kokoro-onnx WAV output.")

        model_path, voices_path = self._resolve_kokoro_paths()
        if not model_path or not voices_path:
            raise RuntimeError(
                "Kokoro model/voices files not found. Place "
                f"{_DEFAULT_KOKORO_MODEL} and {_DEFAULT_KOKORO_VOICES} in "
                f"{self._voice_dir} or set KOKORO_MODEL_PATH/KOKORO_VOICES_PATH."
            )

        import soundfile as sf
        from kokoro_onnx import Kokoro

        path_key = (str(model_path), str(voices_path))
        with self._lock:
            if self._kokoro is None or self._kokoro_paths != path_key:
                self._kokoro = Kokoro(path_key[0], path_key[1])
                self._kokoro_paths = path_key
            kokoro = self._kokoro

        chosen_voice = voice.strip() or _DEFAULT_KOKORO_VOICE
        lang = "en-gb" if chosen_voice.startswith(("bf_", "bm_")) else "en-us"
        samples, sample_rate = kokoro.create(text, voice=chosen_voice, speed=speed, lang=lang)

        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV")
        return buf.getvalue()

    def _synth_piper(self, text: str, voice: str, speed: float) -> bytes:
        if not _has_module("piper"):
            raise RuntimeError("piper is not installed.")

        model_path = Path(voice) if (voice and Path(voice).is_file()) else self._resolve_piper_model()
        if not model_path:
            raise RuntimeError(
                f"No Piper .onnx model found in {self._voice_dir} or PIPER_MODEL_PATH."
            )

        from piper import PiperVoice

        path_str = str(model_path)
        with self._lock:
            if self._piper_voice is None or self._piper_model_path != path_str:
                self._piper_voice = PiperVoice.load(path_str)
                self._piper_model_path = path_str
            piper_voice = self._piper_voice

        length_scale = 1.0 / speed
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            try:
                from piper.config import SynthesisConfig

                syn_config = SynthesisConfig(length_scale=length_scale)
                piper_voice.synthesize(text, wav_file, syn_config=syn_config)
            except (ImportError, TypeError):
                try:
                    piper_voice.synthesize(text, wav_file, length_scale=length_scale)
                except TypeError:
                    piper_voice.synthesize(text, wav_file)
        return buf.getvalue()

    def _synth_pyttsx3(self, text: str, voice: str, speed: float) -> bytes:
        try:
            import pyttsx3
        except ImportError as exc:
            raise RuntimeError("pyttsx3 is not installed.") from exc

        tmp_path: Optional[str] = None
        engine: Any = None
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)

            engine = pyttsx3.init()
            rate = max(60, min(400, int(round(_DEFAULT_PYTTSX3_RATE * speed))))
            engine.setProperty("rate", rate)

            if voice.strip():
                target = voice.strip().lower()
                for v in engine.getProperty("voices") or []:
                    v_id = str(getattr(v, "id", "") or "")
                    v_name = str(getattr(v, "name", "") or "")
                    if target in v_id.lower() or target in v_name.lower():
                        engine.setProperty("voice", v_id)
                        break

            engine.save_to_file(text, tmp_path)
            engine.runAndWait()

            data = Path(tmp_path).read_bytes()
            if not data:
                raise RuntimeError("pyttsx3 produced empty WAV output.")
            return data
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def synthesize_wav(
        self,
        text: str,
        backend: str = "auto",
        voice: str = "",
        speed: float = 1.0,
    ) -> Tuple[bytes, str]:
        """Synthesize speech to WAV bytes on CPU.

        Returns ``(wav_bytes, backend_used)``.
        """
        if backend not in ALLOWED_TTS_BACKENDS:
            raise ValueError(
                f"Invalid TTS backend '{backend}'. "
                f"Allowed backends: {', '.join(ALLOWED_TTS_BACKENDS)}."
            )
        if backend == "browser":
            raise ValueError("Use browser speechSynthesis for backend='browser'")

        clean_text = strip_for_speech(text)
        if not clean_text:
            raise ValueError("Text is empty after cleaning for speech.")

        clamped_speed = max(0.5, min(2.0, float(speed)))

        with self._lock:
            gen = self._tts_cancel_gen

        with self._tts_lock:
            with self._lock:
                if self._tts_cancel_gen != gen:
                    raise RuntimeError("TTS cancelled")

            if backend == "auto":
                status = self.get_status()
                if status["kokoro_ready"]:
                    wav_bytes, backend_used = self._synth_kokoro(clean_text, voice, clamped_speed), "kokoro"
                elif status["piper_ready"]:
                    wav_bytes, backend_used = self._synth_piper(clean_text, voice, clamped_speed), "piper"
                elif status["pyttsx3"]:
                    wav_bytes, backend_used = self._synth_pyttsx3(clean_text, voice, clamped_speed), "pyttsx3"
                else:
                    raise RuntimeError(
                        "No local TTS backend is available. Install kokoro-onnx, piper-tts, or pyttsx3."
                    )
            elif backend == "kokoro":
                wav_bytes, backend_used = self._synth_kokoro(clean_text, voice, clamped_speed), "kokoro"
            elif backend == "piper":
                wav_bytes, backend_used = self._synth_piper(clean_text, voice, clamped_speed), "piper"
            elif backend == "pyttsx3":
                wav_bytes, backend_used = self._synth_pyttsx3(clean_text, voice, clamped_speed), "pyttsx3"
            else:
                raise RuntimeError(f"Unsupported TTS backend: {backend}")

            with self._lock:
                if self._tts_cancel_gen != gen:
                    raise RuntimeError("TTS cancelled")

            return wav_bytes, backend_used
