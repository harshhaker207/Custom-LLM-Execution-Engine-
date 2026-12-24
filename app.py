"""
Desktop App Launcher for Local MoE Studio (Qwen3-30B-A3B 3-Tier Engine).
Starts the local HTTP/SSE server and opens a standalone frameless browser-app window
(Microsoft Edge / Google Chrome `--app` mode) that cleanly shuts down the engine
when the window is closed.
"""

import argparse
import base64
import ipaddress
import json
import logging
import mimetypes
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
import webbrowser
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

import torch

from engine.cpu_planner import CPUExpertPlanner, get_gpu_vram_gb, get_system_memory_gb
from engine.memory_store import LongTermMemory
from engine.qwen3moe_tiered import Qwen3KVCache, Qwen3MoeTieredModel
from engine.shared_utils import StreamingTextDecoder


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_30B_DIR = ROOT_DIR / "models_gguf"
UI_DIR = ROOT_DIR / "ui"
UI_INDEX_PATH = UI_DIR / "index.html"
ATTACHMENTS_DIR = ROOT_DIR / "attachments"
CHAT_HISTORY_PATH = ROOT_DIR / "chat_history.json"
UI_PREFS_PATH = ROOT_DIR / "ui_prefs.json"
MAX_CONTEXT_TOKENS = 3500
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024  # 2 MB default POST JSON cap
MAX_STT_BODY_BYTES = 36 * 1024 * 1024  # 36 MB base64-wrapped audio cap
MAX_UPLOAD_BODY_BYTES = 20 * 1024 * 1024  # 20 MB base64-wrapped attachment/PDF cap
MAX_TTS_TEXT_CHARS = 4000
BODYLESS_POST_ROUTES = frozenset({
    "/api/stop",
    "/api/clear",
    "/api/models/cancel",
    "/api/models/resume",
    "/api/voice/cancel",
    "/api/voice/unload",
})
ALLOWED_AUDIO_EXTS = {".wav", ".webm", ".ogg", ".mp3", ".m4a"}
ALLOWED_VOICE_STT_MODELS = ("tiny.en", "base.en", "medium.en")
ALLOWED_VOICE_TTS_BACKENDS = ("auto", "kokoro", "piper", "pyttsx3", "browser")

STUDIO_LOG_PATH = ROOT_DIR / "studio.log"


def _setup_studio_logger() -> logging.Logger:
    logger = logging.getLogger("local_moe_studio")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        try:
            handler = RotatingFileHandler(
                str(STUDIO_LOG_PATH),
                maxBytes=2_000_000,
                backupCount=2,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            logger.addHandler(handler)
        except Exception:
            pass
    logger.propagate = False
    return logger


studio_logger = _setup_studio_logger()


class _PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds the route's max_bytes cap."""

ALLOWED_ATTACHMENT_EXTS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

STATIC_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}

# Override Windows registry MIME types so ES modules are never served as text/plain.
for _mime_ext, _mime_type in (
    (".js", "text/javascript"),
    (".mjs", "text/javascript"),
    (".css", "text/css"),
    (".json", "application/json"),
    (".svg", "image/svg+xml"),
):
    mimetypes.add_type(_mime_type, _mime_ext)

DOWNLOAD_STATES = (
    "idle",
    "queued",
    "downloading",
    "pausing",
    "paused",
    "verifying",
    "ready",
    "error",
    "deleting",
)

ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}
CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'"
)


def _atomic_write_json(path: Path, payload: Any, keep_bak: bool = True):
    """Writes JSON atomically via temp file + os.replace, with optional .bak copy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if keep_bak and path.exists():
        try:
            bak_path = path.with_suffix(path.suffix + ".bak")
            shutil.copy2(path, bak_path)
        except Exception:
            pass
    os.replace(tmp_path, path)


def _get_free_disk_gb(path: Path = DEFAULT_30B_DIR) -> float:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return round(shutil.disk_usage(path).free / (1024 ** 3), 2)
    except Exception:
        return 0.0


def _validate_custom_download_url(url: str) -> Tuple[bool, str]:
    """Enforces https:// and blocks loopback/private IP SSRF targets on custom URLs."""
    u = (url or "").strip()
    try:
        parsed = urlparse(u)
    except Exception:
        return False, "Invalid URL format."
    if parsed.scheme != "https":
        return False, "Custom model URLs must use https:// for security."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "URL is missing a hostname."
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return False, "Local/private network URLs are not allowed."
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or loopback IP URLs are not allowed."
    except ValueError:
        pass
    return True, ""


def _resolve_safe_child(base_dir: Path, raw_rel: str, allow_subdirs: bool = False) -> Tuple[Optional[Path], int]:
    """Strictly resolves a relative path inside base_dir, rejecting traversal and encoded tricks."""
    if not raw_rel or "\x00" in raw_rel:
        return None, HTTPStatus.FORBIDDEN
    decoded_once = unquote(raw_rel)
    decoded_twice = unquote(decoded_once)
    for candidate_str in (raw_rel, decoded_once, decoded_twice):
        if not candidate_str or "\x00" in candidate_str:
            return None, HTTPStatus.FORBIDDEN
        if "\\" in candidate_str or ":" in candidate_str or candidate_str.startswith("/"):
            return None, HTTPStatus.FORBIDDEN
        parts = candidate_str.split("/")
        if any(part in ("..", ".") for part in parts):
            return None, HTTPStatus.FORBIDDEN
        if not allow_subdirs and (len(parts) != 1 or Path(candidate_str).name != candidate_str):
            return None, HTTPStatus.FORBIDDEN

    base_resolved = base_dir.resolve()
    target = (base_resolved / decoded_once).resolve()
    if allow_subdirs:
        if target == base_resolved or base_resolved not in target.parents:
            return None, HTTPStatus.FORBIDDEN
    else:
        if target.parent != base_resolved:
            return None, HTTPStatus.FORBIDDEN
    if not target.exists() or not target.is_file():
        return None, HTTPStatus.NOT_FOUND
    return target, HTTPStatus.OK


def _friendly_runtime_error(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if "out of memory" in low or "cuda error: out of memory" in low:
        return "GPU ran out of memory. Try switching to Low Memory optimization or closing other GPU apps."
    if "illegal memory access" in low:
        return "GPU memory fault occurred during inference. Restart the app and try Low Memory mode."
    return f"{type(exc).__name__}: {msg}"


def _collect_attachment_ids(chats: List[Dict[str, Any]]) -> set:
    ids = set()
    for c in chats:
        for m in c.get("messages", []) or []:
            for att in m.get("attachments", []) or []:
                if not isinstance(att, dict):
                    continue
                att_id = str(att.get("attachment_id") or "").strip()
                if not att_id:
                    raw_url = str(att.get("url") or "").strip()
                    if raw_url.startswith("/api/attachments/"):
                        att_id = raw_url[len("/api/attachments/"):].strip()
                if att_id:
                    ids.add(att_id)
    return ids


def _cleanup_orphaned_attachments(removed_chats: List[Dict[str, Any]], remaining_chats: List[Dict[str, Any]]):
    if not removed_chats or not ATTACHMENTS_DIR.exists():
        return
    removed_ids = _collect_attachment_ids(removed_chats)
    if not removed_ids:
        return
    kept_ids = _collect_attachment_ids(remaining_chats)
    for att_id in removed_ids - kept_ids:
        target, code = _resolve_safe_child(ATTACHMENTS_DIR, att_id, allow_subdirs=False)
        if target is not None and code == HTTPStatus.OK:
            try:
                target.unlink()
            except OSError:
                pass


class ChatHistoryStore:
    """Thread-safe persistent storage for recent conversations (`chat_history.json`)."""

    def __init__(self, path: Path = CHAT_HISTORY_PATH):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.chats: List[Dict[str, Any]] = []
        self._load()

    @staticmethod
    def _parse_chats_json(raw: str) -> Optional[List[Dict[str, Any]]]:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("chats"), list):
            return data["chats"]
        return None

    def _load(self):
        if not self.path.exists():
            return
        try:
            parsed = self._parse_chats_json(self.path.read_text(encoding="utf-8"))
            if parsed is not None:
                self.chats = parsed
                return
        except Exception as exc:
            studio_logger.warning("Primary chat history failed to parse (%s); attempting .bak recovery.", exc)
        bak_path = self.path.with_name(self.path.name + ".bak")
        if bak_path.exists():
            try:
                parsed = self._parse_chats_json(bak_path.read_text(encoding="utf-8"))
                if parsed is not None:
                    self.chats = parsed
                    studio_logger.info("Recovered %d chats from %s", len(self.chats), bak_path.name)
                    return
            except Exception as exc:
                studio_logger.warning("Backup chat history failed to parse (%s); starting empty.", exc)
        self.chats = []

    def _save(self):
        try:
            # Keep newest 50 chats bounded cleanly on disk with atomic write + .bak
            evicted = self.chats[50:]
            self.chats = self.chats[:50]
            payload = {"schema_version": 1, "chats": self.chats}
            _atomic_write_json(self.path, payload, keep_bak=True)
            if evicted:
                _cleanup_orphaned_attachments(evicted, self.chats)
        except Exception as exc:
            studio_logger.exception("Failed to save chat history: %s", exc)

    @staticmethod
    def _make_title(text: str) -> str:
        clean = " ".join((text or "").strip().split())
        if not clean:
            return "New Chat"
        return (clean[:46] + "...") if len(clean) > 46 else clean

    def list_chats(self) -> List[Dict[str, Any]]:
        with self.lock:
            ordered = sorted(self.chats, key=lambda c: c.get("updated_at", ""), reverse=True)
            out = []
            for c in ordered:
                msgs = c.get("messages", [])
                preview = ""
                for m in reversed(msgs):
                    if m.get("text"):
                        preview = " ".join(str(m["text"]).split())[:72]
                        break
                out.append({
                    "id": c["id"],
                    "title": c.get("title", "New Chat"),
                    "created_at": c.get("created_at", ""),
                    "updated_at": c.get("updated_at", ""),
                    "message_count": len(msgs),
                    "preview": preview,
                })
            return out

    def get_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            for c in self.chats:
                if c.get("id") == chat_id:
                    return json.loads(json.dumps(c))
        return None

    def append_turn(
        self,
        chat_id: Optional[str],
        user_display: str,
        user_prompt: str,
        assistant_reply: str,
        attachments_meta: Optional[List[Dict[str, Any]]] = None,
        plan_info: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        memory_saved: Optional[List[str]] = None,
        stopped: bool = False,
    ) -> Dict[str, Any]:
        now_iso = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            target = None
            if chat_id:
                for c in self.chats:
                    if c.get("id") == chat_id:
                        target = c
                        break
            if target is None:
                new_id = uuid.uuid4().hex[:12]
                title_src = user_display.strip() or (
                    f"Attached: {attachments_meta[0].get('name', 'File')}" if attachments_meta else user_prompt
                )
                target = {
                    "id": new_id,
                    "title": self._make_title(title_src),
                    "created_at": now_iso,
                    "updated_at": now_iso,
                    "messages": [],
                }
                self.chats.insert(0, target)

            clean_atts: List[Any] = []
            for att in (attachments_meta or []):
                if isinstance(att, dict):
                    item = dict(att)
                    if (
                        (item.get("attachment_id") or item.get("url"))
                        and isinstance(item.get("dataUrl"), str)
                        and len(item["dataUrl"]) > 1024
                    ):
                        item.pop("dataUrl", None)
                    clean_atts.append(item)
                else:
                    clean_atts.append(att)

            target["messages"].append({
                "role": "user",
                "text": user_display,
                "prompt": user_prompt[:4000],
                "attachments": clean_atts,
                "ts": now_iso,
            })
            target["messages"].append({
                "role": "assistant",
                "text": assistant_reply,
                "plan": plan_info,
                "telemetry": telemetry,
                "memory_saved": memory_saved or [],
                "stopped": stopped,
                "ts": now_iso,
            })
            target["updated_at"] = now_iso
            # Move updated chat to front
            self.chats = [target] + [c for c in self.chats if c.get("id") != target["id"]]
            self._save()
            return {"id": target["id"], "title": target["title"]}

    def delete_chat(self, chat_id: str) -> bool:
        with self.lock:
            removed_chats = [c for c in self.chats if c.get("id") == chat_id]
            if not removed_chats:
                return False
            self.chats = [c for c in self.chats if c.get("id") != chat_id]
            self._save()
            _cleanup_orphaned_attachments(removed_chats, self.chats)
            return True

    def rewind_chat(self, chat_id: str, keep_messages: int) -> Optional[Dict[str, Any]]:
        keep_n = max(0, int(keep_messages))
        now_iso = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            for c in self.chats:
                if c.get("id") == chat_id:
                    old_msgs = c.get("messages", []) or []
                    kept_msgs = old_msgs[:keep_n]
                    dropped_msgs = old_msgs[keep_n:]
                    c["messages"] = kept_msgs
                    c["updated_at"] = now_iso
                    self._save()
                    if dropped_msgs:
                        _cleanup_orphaned_attachments([{"messages": dropped_msgs}], self.chats)
                    return json.loads(json.dumps(c))
        return None

    def rename_chat(self, chat_id: str, new_title: str) -> Optional[Dict[str, Any]]:
        clean = " ".join(str(new_title or "").strip().split())[:120].strip()
        if not clean:
            raise ValueError("Title cannot be empty")
        with self.lock:
            for c in self.chats:
                if c.get("id") == chat_id:
                    c["title"] = clean
                    self._save()
                    return json.loads(json.dumps(c))
        return None

MODEL_CATALOG = [
    {
        "id": "Q2_K",
        "name": "Qwen3-30B-A3B-Instruct-2507 (Q2_K)",
        "filename": "Qwen3-30B-A3B-Instruct-2507-Q2_K.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q2_K.gguf",
        "size_hint": "10.5 GB",
        "size_gb": 10.5,
        "laptop_tier": "4 GB VRAM + 16 GB RAM",
        "supports_vision": False,
        "desc": "Fastest & smallest; ideal for 4-8 GB VRAM + 16 GB RAM laptops",
    },
    {
        "id": "Q3_K_M",
        "name": "Qwen3-30B-A3B-Instruct-2507 (Q3_K_M)",
        "filename": "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
        "size_hint": "13.9 GB",
        "size_gb": 13.9,
        "laptop_tier": "6-8 GB VRAM + 16-24 GB RAM",
        "supports_vision": False,
        "desc": "Balanced quality & speed",
    },
    {
        "id": "Q4_K_M",
        "name": "Qwen3-30B-A3B-Instruct-2507 (Q4_K_M)",
        "filename": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "size_hint": "17.3 GB",
        "size_gb": 17.3,
        "laptop_tier": "8+ GB VRAM + 24-32 GB RAM",
        "supports_vision": False,
        "desc": "Highest accuracy; best with 24+ GB RAM",
    },
]

OPT_PRESETS = {
    "balanced": {"vram_headroom_gb": 0.65, "ram_headroom_gb": 1.00},
    "max_speed": {"vram_headroom_gb": 0.40, "ram_headroom_gb": 0.65},
    "low_memory": {"vram_headroom_gb": 1.15, "ram_headroom_gb": 2.00},
}


_GGUF_ARCH_CACHE: Dict[Tuple[str, int, int], str] = {}
SUPPORTED_GGUF_ARCHS = {"qwen3moe"}
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_PREFIX = "ollama:"
LLAMACPP_BIN_DIR = ROOT_DIR / "bin" / "llama_cpp"
_SIZE_TOKEN_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?b)(?![a-z0-9])", re.IGNORECASE)


def _find_llama_server_exe() -> Optional[str]:
    direct = LLAMACPP_BIN_DIR / "llama-server.exe"
    if direct.exists():
        return str(direct)
    bin_root = ROOT_DIR / "bin"
    if bin_root.exists():
        hits = sorted(bin_root.rglob("llama-server.exe"))
        if hits:
            return str(hits[0])
    return shutil.which("llama-server")


def _extract_model_family_tokens(stem: str) -> Tuple[Optional[str], set]:
    low = re.sub(r"[^a-z0-9.]+", "-", stem.lower())
    m_sz = _SIZE_TOKEN_RE.search(low)
    size_tok = m_sz.group(1).lower() if m_sz else None
    ignore = {
        "mmproj", "instruct", "chat", "it", "gguf", "q2", "q3", "q4", "q5", "q6", "q8",
        "k", "m", "s", "l", "xl", "xs", "xxs", "0", "f16", "f32", "bf16", "ud", "iq2", "iq3", "iq4",
        "a3b", "2507", "2508", "model",
    }
    toks = {t for t in low.split("-") if t and t not in ignore and not _SIZE_TOKEN_RE.fullmatch(t)}
    return size_tok, toks


def _find_matching_mmproj(model_path: Path) -> Optional[Path]:
    """Finds a compatible mmproj-*.gguf in the same directory without mixing model sizes."""
    folder = model_path.parent
    if not folder.exists():
        return None
    m_size, m_toks = _extract_model_family_tokens(model_path.stem)
    if not m_toks:
        return None
    best_path: Optional[Path] = None
    best_score = 0
    for cand in sorted(folder.glob("*.gguf")):
        if not _is_mmproj_gguf(cand):
            continue
        c_size, c_toks = _extract_model_family_tokens(cand.stem)
        # Never pair e.g. a 30B mmproj with a 4B model!
        if m_size and c_size and m_size != c_size:
            continue
        if m_size and not c_size:
            continue
        overlap = len(m_toks & c_toks)
        if overlap == 0:
            continue
        score = overlap * 10 + (5 if (m_size and c_size == m_size) else 0)
        if "q8_0" in cand.name.lower() and "q8_0" in model_path.name.lower():
            score += 3
        elif "f16" in cand.name.lower():
            score += 1
        if score > best_score:
            best_score = score
            best_path = cand
    return best_path


def _load_attachment_image_data_url(att: Dict[str, Any]) -> Optional[str]:
    """Loads a data:image/...;base64,... URL strictly from attachments/ (or safe inline fallback)."""
    att_id = str(att.get("attachment_id") or "").strip()
    if not att_id:
        raw_url = str(att.get("url") or "").strip()
        if raw_url.startswith("/api/attachments/"):
            att_id = raw_url[len("/api/attachments/"):].strip()
    if att_id:
        safe_path, _ = _resolve_safe_child(ATTACHMENTS_DIR, att_id)
        if safe_path is not None and safe_path.exists() and safe_path.is_file():
            ext = safe_path.suffix.lower()
            mime = ALLOWED_ATTACHMENT_EXTS.get(ext)
            if mime and "svg" not in mime:
                b64 = base64.b64encode(safe_path.read_bytes()).decode("ascii")
                return f"data:{mime};base64,{b64}"
    data_url = str(att.get("dataUrl") or "").strip()
    if data_url.startswith("data:image/") and ";base64," in data_url and "svg" not in data_url.split(";", 1)[0].lower():
        return data_url
    return None


def _find_ollama_exe() -> Optional[str]:
    found = shutil.which("ollama")
    if found:
        return found
    win_default = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if win_default.exists():
        return str(win_default)
    return None


def _ollama_http_json(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 4.0) -> Dict[str, Any]:
    url = OLLAMA_BASE_URL + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def _ollama_is_up(timeout: float = 0.8) -> bool:
    try:
        _ollama_http_json("GET", "/api/tags", timeout=timeout)
        return True
    except Exception:
        return False


def _is_ollama_target(target: str) -> bool:
    return str(target or "").strip().lower().startswith(OLLAMA_PREFIX)


def _ollama_model_name(target: str) -> str:
    s = str(target or "").strip()
    return s[len(OLLAMA_PREFIX):].strip() if s.lower().startswith(OLLAMA_PREFIX) else s


def _load_attachment_image_b64(att: Dict[str, Any]) -> Optional[str]:
    """Loads raw base64 image bytes for a vision model from disk (or inline fallback)."""
    att_id = str(att.get("attachment_id") or "").strip()
    if not att_id:
        raw_url = str(att.get("url") or "").strip()
        if raw_url.startswith("/api/attachments/"):
            att_id = raw_url[len("/api/attachments/"):].strip()
    if att_id:
        safe_path, _ = _resolve_safe_child(ATTACHMENTS_DIR, att_id)
        if safe_path is not None and safe_path.exists() and safe_path.is_file():
            if safe_path.suffix.lower() in ALLOWED_ATTACHMENT_EXTS:
                return base64.b64encode(safe_path.read_bytes()).decode("ascii")
    data_url = str(att.get("dataUrl") or "").strip()
    if data_url.startswith("data:image/") and ";base64," in data_url:
        mime_part, b64_part = data_url.split(";base64,", 1)
        if "svg" in mime_part.lower():
            return None
        return b64_part.strip() or None
    return None


def _is_mmproj_gguf(path: Path) -> bool:
    return "mmproj" in path.name.lower()


def _peek_gguf_arch(path: Path) -> str:
    """Reads general.architecture from a GGUF header (cached by path/size/mtime)."""
    try:
        st = path.stat()
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return "unknown"
    cached = _GGUF_ARCH_CACHE.get(key)
    if cached is not None:
        return cached
    arch = "unknown"
    try:
        from engine.gguf_loader import GGUFMmapFile
        gf = GGUFMmapFile(path)
        try:
            raw_arch = gf.metadata.get("general.architecture")
            if raw_arch:
                arch = str(raw_arch).strip().lower()
        finally:
            try:
                gf.close()
            except Exception:
                pass
    except Exception:
        arch = "unknown"
    _GGUF_ARCH_CACHE[key] = arch
    return arch


def _validate_switch_target(path: Path) -> Tuple[bool, str, str]:
    """Returns (ok, arch, error_message) without unloading the active model."""
    if not path.exists():
        return False, "missing", f"Model file not found: {path}"
    if _is_mmproj_gguf(path):
        return False, "clip", "This is a vision projector (mmproj) file, not a standalone chat model."
    arch = _peek_gguf_arch(path)
    if arch == "clip":
        return False, arch, "This is a vision projector (clip) file, not a standalone chat model."
    if arch in SUPPORTED_GGUF_ARCHS:
        return True, arch, ""
    if arch != "unknown" and _find_llama_server_exe():
        return True, arch, ""
    return (
        False,
        arch,
        f"Unsupported model architecture '{arch}'. Install llama-server.exe in bin/llama_cpp/ to run non-qwen3moe GGUF models.",
    )


def find_30b_gguf() -> Path:
    if DEFAULT_30B_DIR.exists():
        matches = [p for p in sorted(DEFAULT_30B_DIR.glob("Qwen3-30B-A3B-*.gguf")) if not _is_mmproj_gguf(p)]
        if matches:
            return matches[0]
    return DEFAULT_30B_DIR / "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf"


def _unescape_pdf_str(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            esc_map = {110: 10, 114: 13, 116: 9, 98: 8, 102: 12, 40: 40, 41: 41, 92: 92}
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:  # octal \ddd
                oct_digits = []
                j = i + 1
                while j < n and len(oct_digits) < 3 and 48 <= raw[j] <= 55:
                    oct_digits.append(chr(raw[j]))
                    j += 1
                out.append(int("".join(oct_digits), 8) & 0xFF)
                i = j
                continue
            if nxt in (10, 13):  # line continuation
                i += 2
                if nxt == 13 and i < n and raw[i] == 10:
                    i += 1
                continue
        out.append(ch)
        i += 1
    if out.startswith(b"\xfe\xff"):
        return out[2:].decode("utf-16-be", errors="replace")
    return out.decode("latin-1", errors="replace")


def _decode_pdf_hex(raw_hex: bytes) -> str:
    cleaned = re.sub(rb"\s+", b"", raw_hex)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        b = bytes.fromhex(cleaned.decode("ascii"))
    except Exception:
        return ""
    if b.startswith(b"\xfe\xff"):
        return b[2:].decode("utf-16-be", errors="replace")
    # Heuristic: if every second byte is 0x00, treat as UTF-16-BE
    if len(b) >= 4 and sum(1 for i in range(0, len(b), 2) if b[i] == 0) > len(b) // 3:
        return b.decode("utf-16-be", errors="replace")
    return b.decode("latin-1", errors="replace")


def extract_pdf_text(pdf_bytes: bytes, max_chars: int = 20000) -> Tuple[str, int]:
    """
    Extracts readable text from a PDF using optional pypdf/fitz if available,
    falling back to a zero-dependency pure-Python FlateDecode + text-operator parser.
    Returns (extracted_text, page_estimate).
    """
    # Optional fast paths if user ever installs pypdf or PyMuPDF
    try:
        import io
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n\n".join(pages).strip()[:max_chars], len(reader.pages)
    except Exception:
        pass

    page_count = max(1, len(re.findall(rb"/Type\s*/Page\b", pdf_bytes)))
    streams = re.findall(rb"stream(?:\r\n|\r|\n)(.*?)(?:\r\n|\r|\n)?endstream", pdf_bytes, flags=re.DOTALL)
    parts: List[str] = []

    for st in streams:
        data = st
        try:
            data = zlib.decompress(st.rstrip(b"\r\n"))
        except Exception:
            pass
        if b"BT" not in data and b"Tj" not in data and b"TJ" not in data:
            continue

        # Extract text blocks from Tj / TJ / ' operators (literal (...) and hex <...>)
        for block in re.findall(rb"BT(.*?)ET", data, flags=re.DOTALL):
            line_chunks: List[str] = []
            for m in re.finditer(
                rb"\(((?:\\.|[^\\()])*)\)\s*(?:Tj|'|\"|\s*)|<([0-9A-Fa-f\s]+)>\s*(?:Tj|'|\"|\s*)|\[(.*?)\]\s*TJ",
                block,
                flags=re.DOTALL,
            ):
                if m.group(1) is not None:
                    txt = _unescape_pdf_str(m.group(1))
                    if txt:
                        line_chunks.append(txt)
                elif m.group(2) is not None:
                    txt = _decode_pdf_hex(m.group(2))
                    if txt:
                        line_chunks.append(txt)
                elif m.group(3) is not None:
                    arr_txt = []
                    for sub in re.finditer(
                        rb"\(((?:\\.|[^\\()])*)\)|<([0-9A-Fa-f\s]+)>|(-?\d+(?:\.\d+)?)",
                        m.group(3),
                        flags=re.DOTALL,
                    ):
                        if sub.group(1) is not None:
                            arr_txt.append(_unescape_pdf_str(sub.group(1)))
                        elif sub.group(2) is not None:
                            arr_txt.append(_decode_pdf_hex(sub.group(2)))
                        elif sub.group(3) is not None:
                            try:
                                if float(sub.group(3)) < -120:
                                    arr_txt.append(" ")
                            except ValueError:
                                pass
                    joined_arr = "".join(arr_txt)
                    if joined_arr:
                        line_chunks.append(joined_arr)
            if line_chunks:
                parts.append("".join(line_chunks))

        if sum(len(p) for p in parts) >= max_chars:
            break

    text = "\n".join(p.strip() for p in parts if p.strip())
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text[:max_chars], page_count


class EngineState:
    """Thread-safe container for the loaded 3-Tier MoE engine, planner, memory, and KV-cache."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.gguf_path = Path(args.gguf)
        self.model_name = self.gguf_path.stem
        self.memory_dir = Path(args.memory_file).parent / "chat_memories"
        self.memory = LongTermMemory(path=None)
        self.chat_history = ChatHistoryStore(CHAT_HISTORY_PATH)
        self.active_chat_id: Optional[str] = None
        self.loaded_chat_context: str = ""
        self.profile_path = Path(args.profile_file)

        self.model: Optional[Qwen3MoeTieredModel] = None
        self.planner: Optional[CPUExpertPlanner] = None
        self.kv_cache: Optional[Qwen3KVCache] = None
        self.is_first_turn: bool = True
        self.session_turns: List[Tuple[str, str]] = []

        # Triple backend state: "moe" (custom 3-Tier Qwen3MoE) | "ollama" | "llamacpp" (llama-server.exe)
        self.backend: str = "moe"
        self.ollama_model: Optional[str] = None
        self.supports_vision: bool = False
        self.ollama_messages: List[Dict[str, Any]] = []
        self._ollama_exe: Optional[str] = _find_ollama_exe()
        self._ollama_proc: Optional[subprocess.Popen] = None
        self._ollama_lock = threading.Lock()
        self._ollama_models_cache: List[Dict[str, Any]] = []
        self._ollama_vision_cache: Dict[str, Tuple[bool, str]] = {}
        self._ollama_last_probe: float = 0.0
        self._llamacpp_exe: Optional[str] = _find_llama_server_exe()
        self._llamacpp_proc: Optional[subprocess.Popen] = None
        self._llamacpp_port: Optional[int] = None
        self._llamacpp_mmproj: Optional[Path] = None
        self._llamacpp_log_tail: List[str] = []

        self.status: str = "loading"  # "loading" | "ready" | "generating" | "error"
        self.error_msg: Optional[str] = None
        self._version_lock = threading.Lock()
        self._status_version: int = 1
        self._models_version: int = 1

        self.gen_lock = threading.Lock()
        self.stop_event = threading.Event()
        self._work_queue: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._closed = False

        # Settings, UI prefs (server-persisted in ui_prefs.json) & Auto-Optimization state
        self.ui_prefs_path = UI_PREFS_PATH
        self.auto_optimize: bool = (args.hot_experts is None and args.warm_experts is None)
        self.opt_preset: str = "balanced"
        self.vram_headroom_gb: float = 0.65
        self.ram_headroom_gb: float = 1.00
        self.max_hot_cap: Optional[int] = args.hot_experts
        self.max_warm_cap: Optional[int] = args.warm_experts
        self.lookahead: bool = True
        self.top_p: float = 0.8
        self.top_k: int = 20
        self.repetition_penalty: float = 1.05
        self.system_prompt: str = "You are a helpful AI assistant."
        # Calmer defaults for non-technical users (saved in ui_prefs.json when changed)
        self.show_planner: bool = False
        self.show_telemetry: bool = False
        self.sidebar_collapsed: bool = False
        self.default_max_tokens: int = 300
        self.default_temperature: float = 0.7
        # Voice / Call defaults (CPU-only optional engine; saved in ui_prefs.json)
        self._voice_engine = None
        self._voice_engine_lock = threading.Lock()
        self._voice_engine_error: Optional[str] = None
        self.voice_stt_model: str = "base.en"
        self.voice_tts_backend: str = "auto"
        self.voice_tts_voice: str = ""
        self.voice_tts_speed: float = 1.0
        self.voice_auto_send: bool = True
        self.voice_barge_in: bool = True
        self.voice_silence_ms: int = 1100
        self._load_ui_prefs()

        # Model installer state
        self.download_cancel = threading.Event()
        self.download_lock = threading.Lock()
        self.download_state: Dict[str, Any] = {
            "active": False,
            "status": "idle",
            "id": None,
            "filename": None,
            "url": None,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "pct": 0.0,
            "speed_mbs": 0.0,
            "eta_min": 0.0,
            "error": None,
            "error_recoverable": True,
            "error_detail": None,
        }
        self._restore_paused_download()
        if self._ollama_exe:
            threading.Thread(target=self._discover_ollama_bg, daemon=True, name="ollama-discover").start()

    def _ensure_ollama_running(self, wait_s: float = 10.0) -> bool:
        if _ollama_is_up():
            return True
        if not self._ollama_exe:
            self._ollama_exe = _find_ollama_exe()
        if not self._ollama_exe:
            return False
        with self._ollama_lock:
            if _ollama_is_up():
                return True
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._ollama_proc = subprocess.Popen(
                    [self._ollama_exe, "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creation_flags,
                )
            except Exception:
                return False
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if _ollama_is_up(timeout=0.6):
                return True
            time.sleep(0.35)
        return False

    def _ollama_model_caps(self, name: str, digest: str = "") -> Tuple[bool, str]:
        cache_key = f"{name}:{digest}"
        cached = self._ollama_vision_cache.get(cache_key)
        if cached is not None:
            return cached
        has_vision = False
        arch = "ollama"
        try:
            info = _ollama_http_json("POST", "/api/show", {"name": name}, timeout=5.0)
            caps = [str(c).lower() for c in (info.get("capabilities") or [])]
            has_vision = "vision" in caps
            details = info.get("model_info") or {}
            if isinstance(details, dict):
                raw_arch = details.get("general.architecture")
                if raw_arch:
                    arch = str(raw_arch).strip().lower()
            if not has_vision and any(k in name.lower() for k in ("-vl", "vl:", "llava", "moondream", "minicpm-v", "gemma3", "qwen3.5")):
                if info.get("projector_info"):
                    has_vision = True
        except Exception:
            pass
        result = (has_vision, arch)
        self._ollama_vision_cache[cache_key] = result
        return result

    def _refresh_ollama_models(self, auto_start: bool = False, max_age_s: float = 15.0) -> List[Dict[str, Any]]:
        now = time.time()
        if not auto_start and (now - self._ollama_last_probe) < max_age_s:
            return list(self._ollama_models_cache)
        self._ollama_last_probe = now
        if auto_start and not self._ensure_ollama_running():
            return list(self._ollama_models_cache)
        if not _ollama_is_up(timeout=0.5):
            return list(self._ollama_models_cache)
        out: List[Dict[str, Any]] = []
        try:
            tags = _ollama_http_json("GET", "/api/tags", timeout=3.0)
            for m in tags.get("models") or []:
                mname = str(m.get("name") or "").strip()
                if not mname:
                    continue
                digest = str(m.get("digest") or "")[:16]
                has_vision, arch = self._ollama_model_caps(mname, digest)
                out.append({
                    "filename": mname,
                    "path": f"{OLLAMA_PREFIX}{mname}",
                    "backend": "ollama",
                    "size_gb": round(float(m.get("size") or 0) / (1024 ** 3), 2),
                    "active": (self.backend == "ollama" and self.ollama_model == mname),
                    "is_mmproj": False,
                    "arch": arch,
                    "vision": has_vision,
                    "supported": True,
                })
        except Exception:
            return list(self._ollama_models_cache)
        changed = (
            [(x["path"], x["vision"]) for x in out]
            != [(x["path"], x["vision"]) for x in self._ollama_models_cache]
        )
        self._ollama_models_cache = out
        if changed:
            self._bump_models_version()
        return list(out)

    def _discover_ollama_bg(self):
        try:
            if not self._ensure_ollama_running(wait_s=8.0):
                return
            self._refresh_ollama_models(auto_start=False, max_age_s=0.0)
        except Exception:
            pass

    def _ollama_unload_model(self, model_name: Optional[str]):
        if not model_name or not _ollama_is_up(timeout=0.8):
            return
        try:
            _ollama_http_json(
                "POST",
                "/api/generate",
                {"model": model_name, "keep_alive": 0},
                timeout=6.0,
            )
        except Exception:
            pass

    def _bump_status_version(self) -> int:
        with self._version_lock:
            self._status_version += 1
            return self._status_version

    def _bump_models_version(self) -> int:
        with self._version_lock:
            self._models_version += 1
            return self._models_version

    def get_status_version(self) -> int:
        with self._version_lock:
            return self._status_version

    def get_models_version(self) -> int:
        with self._version_lock:
            return self._models_version

    def _load_ui_prefs(self):
        if not self.ui_prefs_path.exists():
            return
        try:
            data = json.loads(self.ui_prefs_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            if "show_planner" in data:
                self.show_planner = bool(data["show_planner"])
            if "show_telemetry" in data:
                self.show_telemetry = bool(data["show_telemetry"])
            if "sidebar_collapsed" in data:
                self.sidebar_collapsed = bool(data["sidebar_collapsed"])
            if "max_tokens" in data:
                self.default_max_tokens = max(32, min(4096, int(data["max_tokens"])))
            if "temperature" in data:
                self.default_temperature = max(0.0, min(2.0, float(data["temperature"])))
            if "opt_preset" in data and str(data["opt_preset"]) in OPT_PRESETS:
                self.opt_preset = str(data["opt_preset"])
                preset = OPT_PRESETS[self.opt_preset]
                self.vram_headroom_gb = preset["vram_headroom_gb"]
                self.ram_headroom_gb = preset["ram_headroom_gb"]
            if "lookahead" in data:
                self.lookahead = bool(data["lookahead"])
            if "top_p" in data:
                self.top_p = max(0.05, min(1.0, float(data["top_p"])))
            if "top_k" in data:
                self.top_k = max(0, min(200, int(data["top_k"])))
            if "repetition_penalty" in data:
                self.repetition_penalty = max(1.0, min(2.0, float(data["repetition_penalty"])))
            if "system_prompt" in data and str(data["system_prompt"]).strip():
                self.system_prompt = str(data["system_prompt"]).strip()
            if "voice_stt_model" in data and str(data["voice_stt_model"]).strip() in ALLOWED_VOICE_STT_MODELS:
                self.voice_stt_model = str(data["voice_stt_model"]).strip()
            if "voice_tts_backend" in data and str(data["voice_tts_backend"]).strip().lower() in ALLOWED_VOICE_TTS_BACKENDS:
                self.voice_tts_backend = str(data["voice_tts_backend"]).strip().lower()
            if "voice_tts_voice" in data:
                self.voice_tts_voice = str(data["voice_tts_voice"] or "").strip()[:200]
            if "voice_tts_speed" in data:
                self.voice_tts_speed = max(0.5, min(2.0, float(data["voice_tts_speed"])))
            if "voice_auto_send" in data:
                self.voice_auto_send = bool(data["voice_auto_send"])
            if "voice_barge_in" in data:
                self.voice_barge_in = bool(data["voice_barge_in"])
            if "voice_silence_ms" in data:
                self.voice_silence_ms = max(400, min(4000, int(data["voice_silence_ms"])))
        except Exception:
            pass

    def _save_ui_prefs(self):
        try:
            payload = {
                "schema_version": 1,
                "show_planner": self.show_planner,
                "show_telemetry": self.show_telemetry,
                "sidebar_collapsed": self.sidebar_collapsed,
                "max_tokens": self.default_max_tokens,
                "temperature": self.default_temperature,
                "opt_preset": self.opt_preset,
                "lookahead": self.lookahead,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty,
                "system_prompt": self.system_prompt,
                "voice_stt_model": self.voice_stt_model,
                "voice_tts_backend": self.voice_tts_backend,
                "voice_tts_voice": self.voice_tts_voice,
                "voice_tts_speed": self.voice_tts_speed,
                "voice_auto_send": self.voice_auto_send,
                "voice_barge_in": self.voice_barge_in,
                "voice_silence_ms": self.voice_silence_ms,
            }
            _atomic_write_json(self.ui_prefs_path, payload, keep_bak=True)
        except Exception:
            pass

    def get_voice_engine(self) -> Tuple[Optional[Any], Optional[str]]:
        if self._voice_engine is not None:
            return self._voice_engine, None
        with self._voice_engine_lock:
            if self._voice_engine is not None:
                return self._voice_engine, None
            try:
                from engine.voice_engine import VoiceEngine
                self._voice_engine = VoiceEngine()
                self._voice_engine_error = None
                return self._voice_engine, None
            except Exception as exc:
                self._voice_engine_error = f"{type(exc).__name__}: {exc}"
                return None, self._voice_engine_error

    def cancel_voice_tts(self) -> Dict[str, Any]:
        eng = self._voice_engine
        if eng is not None and hasattr(eng, "cancel_tts"):
            try:
                eng.cancel_tts()
            except Exception as exc:
                studio_logger.warning("cancel_tts failed: %s", exc)
        return {"ok": True}

    def unload_voice_whisper(self) -> Dict[str, Any]:
        eng = self._voice_engine
        unloaded = False
        if eng is not None and hasattr(eng, "unload_whisper"):
            try:
                unloaded = bool(eng.unload_whisper())
            except Exception as exc:
                studio_logger.warning("unload_whisper failed: %s", exc)
        return {"ok": True, "unloaded": unloaded}

    def get_voice_settings(self) -> Dict[str, Any]:
        return {
            "voice_stt_model": self.voice_stt_model,
            "voice_tts_backend": self.voice_tts_backend,
            "voice_tts_voice": self.voice_tts_voice,
            "voice_tts_speed": self.voice_tts_speed,
            "voice_auto_send": self.voice_auto_send,
            "voice_barge_in": self.voice_barge_in,
            "voice_silence_ms": self.voice_silence_ms,
        }

    def get_voice_status_payload(self) -> Dict[str, Any]:
        eng, err = self.get_voice_engine()
        if eng is None:
            return {
                "ok": True,
                "status": {
                    "installed": False,
                    "faster_whisper": False,
                    "kokoro_onnx": False,
                    "piper": False,
                    "pyttsx3": False,
                    "soundfile": False,
                    "whisper_models": list(ALLOWED_VOICE_STT_MODELS),
                    "loaded_whisper_model": None,
                    "kokoro_ready": False,
                    "piper_ready": False,
                    "recommended_tts_backend": "browser",
                    "notes": [f"Voice engine unavailable: {err or 'not installed'}"],
                },
                "settings": self.get_voice_settings(),
            }
        try:
            status = eng.get_status()
        except Exception as exc:
            status = {
                "installed": False,
                "faster_whisper": False,
                "kokoro_onnx": False,
                "piper": False,
                "pyttsx3": False,
                "soundfile": False,
                "whisper_models": list(ALLOWED_VOICE_STT_MODELS),
                "loaded_whisper_model": None,
                "kokoro_ready": False,
                "piper_ready": False,
                "recommended_tts_backend": "browser",
                "notes": [f"Voice status error: {exc}"],
            }
        return {
            "ok": True,
            "status": status,
            "settings": self.get_voice_settings(),
        }

    def _read_part_meta(self, part_path: Path) -> Dict[str, Any]:
        base_name = part_path.name[:-5]
        cat_match = next((c for c in MODEL_CATALOG if c["filename"] == base_name), None)
        meta_file = DEFAULT_30B_DIR / (part_path.name + ".json")
        url_file = DEFAULT_30B_DIR / (part_path.name + ".url")
        meta: Dict[str, Any] = {}
        if meta_file.exists():
            try:
                loaded = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}
        saved_url = meta.get("url")
        if not saved_url and url_file.exists():
            try:
                saved_url = url_file.read_text(encoding="utf-8").strip() or None
            except Exception:
                saved_url = None
        dl_bytes = part_path.stat().st_size if part_path.exists() else 0
        total_bytes = int(meta.get("total_bytes") or 0)
        if total_bytes <= 0 and cat_match and cat_match.get("size_gb"):
            total_bytes = int(float(cat_match["size_gb"]) * (1024 ** 3))
        pct = round(min(99.9, (dl_bytes / total_bytes) * 100.0), 1) if total_bytes > 0 else 0.0
        return {
            "filename": base_name,
            "part_name": part_path.name,
            "id": meta.get("id") or (cat_match["id"] if cat_match else "custom"),
            "quant": cat_match["id"] if cat_match else None,
            "url": saved_url or (cat_match["url"] if cat_match else None),
            "downloaded_bytes": dl_bytes,
            "total_bytes": total_bytes,
            "size_gb": round(dl_bytes / (1024 ** 3), 2),
            "total_gb": round(total_bytes / (1024 ** 3), 2) if total_bytes > 0 else 0.0,
            "pct": pct,
        }

    def _write_part_meta(self, filename: str, target_id: str, url: str, total_bytes: int = 0):
        try:
            meta = {"schema_version": 1, "id": target_id, "filename": filename, "url": url, "total_bytes": int(total_bytes or 0)}
            _atomic_write_json(DEFAULT_30B_DIR / (filename + ".part.json"), meta, keep_bak=False)
            (DEFAULT_30B_DIR / (filename + ".part.url")).write_text(url, encoding="utf-8")
        except Exception:
            pass

    def _cleanup_part_meta(self, filename: str):
        for suffix in (".part.json", ".part.url"):
            p = DEFAULT_30B_DIR / (filename + suffix)
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass

    def _restore_paused_download(self):
        if not DEFAULT_30B_DIR.exists():
            return
        parts = sorted(DEFAULT_30B_DIR.glob("*.gguf.part"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not parts:
            return
        meta = self._read_part_meta(parts[0])
        self.download_state = {
            "active": False,
            "status": "paused",
            "id": meta["id"],
            "filename": meta["filename"],
            "url": meta["url"],
            "downloaded_bytes": meta["downloaded_bytes"],
            "total_bytes": meta["total_bytes"],
            "pct": meta["pct"],
            "speed_mbs": 0.0,
            "eta_min": 0.0,
            "error": None,
            "error_recoverable": True,
            "error_detail": None,
        }

    def start_loader(self):
        t = threading.Thread(target=self._worker_loop, name="engine-worker", daemon=True)
        t.start()

    def _worker_loop(self):
        self._load_model()
        while True:
            item = self._work_queue.get()
            if item is None:
                break
            kind = item[0]
            if kind == "chat":
                _, prompt, display_text, attachments_meta, max_tokens, temperature, request_id, evt_q = item
                try:
                    self._run_chat_job(prompt, display_text, attachments_meta, max_tokens, temperature, request_id, evt_q)
                finally:
                    evt_q.put(None)
            elif kind == "switch_model":
                _, new_path, done_ev, result_box = item
                try:
                    self._switch_model_worker(str(new_path))
                    result_box["ok"] = True
                except Exception as exc:
                    result_box["ok"] = False
                    result_box["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    done_ev.set()

    def _switch_model_worker(self, target: str):
        target_str = str(target or "").strip()
        if _is_ollama_target(target_str):
            ollama_name = _ollama_model_name(target_str)
            if not ollama_name:
                raise ValueError("Ollama model name is required.")
            with self.gen_lock:
                prev_status = self.status
                self.status = "loading"
                self.error_msg = None
                self._bump_status_version()
                try:
                    if not self._ensure_ollama_running(wait_s=12.0):
                        raise RuntimeError("Ollama server could not be started on 127.0.0.1:11434.")
                    models = self._refresh_ollama_models(auto_start=False, max_age_s=0.0)
                    match = next((m for m in models if m["filename"] == ollama_name), None)
                    if match is None:
                        raise FileNotFoundError(f"Ollama model '{ollama_name}' is not installed.")
                except Exception as exc:
                    self.status = prev_status
                    self.error_msg = f"{type(exc).__name__}: {exc}"
                    self._bump_status_version()
                    self._bump_models_version()
                    studio_logger.warning("Ollama preflight failed (keeping active model): %s", self.error_msg)
                    print(f"[WebUI] Ollama preflight failed: {self.error_msg}")
                    raise
                try:
                    # Unload 3-Tier MoE CUDA model first so RTX 3050 has full VRAM for vision model
                    if self.model is not None:
                        try:
                            self.memory.record_turns_summary(self.session_turns)
                        except Exception:
                            pass
                        try:
                            self.model.close()
                        except Exception:
                            pass
                        self.model = None
                        self.planner = None
                        self.kv_cache = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    if self.backend == "ollama" and self.ollama_model and self.ollama_model != ollama_name:
                        self._ollama_unload_model(self.ollama_model)
                    self._stop_llamacpp_server()
                    self.backend = "ollama"
                    self.ollama_model = ollama_name
                    self.model_name = ollama_name
                    self.supports_vision = bool(match.get("vision", False))
                    self.ollama_messages.clear()
                    self.is_first_turn = True
                    self.status = "ready"
                    self.error_msg = None
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] Ollama model ready: {ollama_name} (vision={self.supports_vision})")
                except Exception as exc:
                    self.status = "error"
                    self.error_msg = f"{type(exc).__name__}: {exc}"
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] Ollama switch failed: {self.error_msg}")
                    raise
            return

        new_path = Path(target_str)
        ok, arch, err_msg = _validate_switch_target(new_path)
        if not ok:
            if not new_path.exists():
                raise FileNotFoundError(err_msg)
            raise ValueError(err_msg)
        if arch not in SUPPORTED_GGUF_ARCHS and not (self._llamacpp_exe or _find_llama_server_exe()):
            raise RuntimeError("llama-server.exe not found in bin/llama_cpp/ or PATH.")
        with self.gen_lock:
            self.status = "loading"
            self.error_msg = None
            self._bump_status_version()
            if self.backend == "ollama" and self.ollama_model:
                self._ollama_unload_model(self.ollama_model)
                self.ollama_model = None
                self.ollama_messages.clear()
            self._stop_llamacpp_server()
            if self.model is not None:
                try:
                    self.memory.record_turns_summary(self.session_turns)
                except Exception:
                    pass
                try:
                    self.model.close()
                except Exception:
                    pass
                self.model = None
                self.planner = None
                self.kv_cache = None
                self.session_turns.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self.gguf_path = new_path
            self.model_name = new_path.stem
            if arch not in SUPPORTED_GGUF_ARCHS:
                # Route non-qwen3moe GGUFs (qwen3vl, gemma3, llama, etc.) to llama-server.exe
                mmproj = _find_matching_mmproj(new_path)
                try:
                    self._start_llamacpp_server(new_path, mmproj)
                    self.backend = "llamacpp"
                    self.supports_vision = (mmproj is not None)
                    self.ollama_messages.clear()
                    self.is_first_turn = True
                    self.status = "ready"
                    self.error_msg = None
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] llama.cpp ready: {new_path.name} (vision={self.supports_vision}, mmproj={mmproj.name if mmproj else None})")
                except Exception as exc:
                    self.status = "error"
                    self.error_msg = f"{type(exc).__name__}: {exc}"
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] llama.cpp switch failed: {self.error_msg}")
                    raise
                return

            self.backend = "moe"
            self.supports_vision = False
            try:
                model = Qwen3MoeTieredModel(
                    gguf_path=new_path,
                    hot_experts=self.max_hot_cap or 2000,
                    warm_experts=self.max_warm_cap or 2000,
                    prewarm=self.args.preload,
                )
                planner = CPUExpertPlanner(
                    num_layers=model.cfg.num_layers,
                    num_experts=model.cfg.num_experts,
                    expert_mb=model.store.expert_mb,
                    profile_path=self.profile_path,
                    max_hot_cap=self.max_hot_cap,
                    max_warm_cap=self.max_warm_cap,
                    vram_safety_headroom_gb=self.vram_headroom_gb,
                    ram_safety_headroom_gb=self.ram_headroom_gb,
                )
                model.store.enable_lookahead = self.lookahead
                self.model = model
                self.planner = planner
                self.kv_cache = Qwen3KVCache(model.cfg.num_layers)
                self.is_first_turn = True
                self.status = "ready"
                self.error_msg = None
                self._bump_status_version()
                self._bump_models_version()
            except Exception as exc:
                self.status = "error"
                self.error_msg = f"{type(exc).__name__}: {exc}"
                self._bump_status_version()
                self._bump_models_version()
                print(f"[WebUI] Model switch failed: {self.error_msg}")
                raise

    def _stop_llamacpp_server(self):
        proc = self._llamacpp_proc
        self._llamacpp_proc = None
        self._llamacpp_port = None
        self._llamacpp_mmproj = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _start_llamacpp_server(self, model_path: Path, mmproj_path: Optional[Path]) -> int:
        exe = self._llamacpp_exe or _find_llama_server_exe()
        if not exe:
            raise RuntimeError("llama-server.exe not found in bin/llama_cpp/ or PATH.")
        self._llamacpp_exe = exe
        self._stop_llamacpp_server()
        port = find_free_port(preferred=8081, host="127.0.0.1")
        cmd = [
            exe,
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", "4096",
            "--jinja",
            "--no-webui",
        ]
        if mmproj_path is not None and mmproj_path.exists():
            cmd.extend(["--mmproj", str(mmproj_path)])
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._llamacpp_log_tail = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        self._llamacpp_proc = proc
        self._llamacpp_port = port
        self._llamacpp_mmproj = mmproj_path

        def _drain_logs(p: subprocess.Popen):
            try:
                assert p.stdout is not None
                for ln in p.stdout:
                    s = ln.rstrip()
                    if s:
                        self._llamacpp_log_tail.append(s)
                        if len(self._llamacpp_log_tail) > 40:
                            self._llamacpp_log_tail.pop(0)
            except Exception:
                pass

        threading.Thread(target=_drain_logs, args=(proc,), daemon=True, name="llamacpp-log").start()

        deadline = time.time() + 120.0
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = "\n".join(self._llamacpp_log_tail[-12:])
                self._stop_llamacpp_server()
                raise RuntimeError(f"llama-server exited early (code {proc.returncode}).\n{tail}".strip())
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        return port
            except Exception:
                pass
            time.sleep(0.5)

        tail = "\n".join(self._llamacpp_log_tail[-12:])
        self._stop_llamacpp_server()
        raise RuntimeError(f"llama-server did not become ready within 120s.\n{tail}".strip())

    def _run_llamacpp_chat_job(
        self,
        prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        _emit,
    ):
        port = self._llamacpp_port
        if not port or self._llamacpp_proc is None or self._llamacpp_proc.poll() is not None:
            raise RuntimeError("llama-server is not running. Click Load on the model again.")

        image_urls: List[str] = []
        for att in attachments_meta:
            if isinstance(att, dict) and att.get("kind") == "image":
                data_url = _load_attachment_image_data_url(att)
                if data_url:
                    image_urls.append(data_url)

        if image_urls and not self.supports_vision:
            _emit({
                "type": "notice",
                "text": f"{self.model_name} has no matching mmproj vision projector; sending text only.",
            })
            image_urls = []

        new_facts = self.memory.extract_and_store(display_text or prompt)
        if new_facts:
            _emit({"type": "memory_saved", "facts": new_facts})

        base_prompt = self.system_prompt
        if self.is_first_turn and self.loaded_chat_context:
            base_prompt = f"{self.system_prompt}\n\nEarlier messages in this conversation (for continuity):\n{self.loaded_chat_context}"
        system_prompt = self.memory.build_system_prompt(base_prompt=base_prompt)

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.ollama_messages[-12:])
        if image_urls:
            content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            for url in image_urls:
                content_parts.append({"type": "image_url", "image_url": {"url": url}})
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "repeat_penalty": float(self.repetition_penalty),
        }

        _emit({"type": "phase", "phase": "thinking_prefill"})
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_start = time.perf_counter()
        t_first = None
        reply_chunks: List[str] = []
        decode_tokens = 0
        prompt_tokens = 0
        prefill_ms = 0.0
        decode_ms = 0.0
        stopped = False
        sent_prefill_phase = False

        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if self.stop_event.is_set():
                    stopped = True
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except Exception:
                    continue
                if chunk.get("error"):
                    err_obj = chunk["error"]
                    raise RuntimeError(err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj))
                timings = chunk.get("timings")
                if isinstance(timings, dict):
                    if timings.get("prompt_n") is not None:
                        prompt_tokens = int(timings["prompt_n"])
                    if timings.get("prompt_ms") is not None:
                        prefill_ms = float(timings["prompt_ms"])
                    if timings.get("predicted_n") is not None:
                        decode_tokens = int(timings["predicted_n"])
                    if timings.get("predicted_ms") is not None:
                        decode_ms = float(timings["predicted_ms"])
                choices = chunk.get("choices") or []
                delta = ""
                if choices:
                    d_obj = choices[0].get("delta") or {}
                    delta = str(d_obj.get("content") or "")
                now = time.perf_counter()
                if not sent_prefill_phase and delta:
                    sent_prefill_phase = True
                    t_first = now
                    prefill_ms = prefill_ms or (now - t_start) * 1000.0
                    _emit({
                        "type": "phase",
                        "phase": "prefill",
                        "prefill_ms": round(prefill_ms, 1),
                        "prompt_tokens": prompt_tokens,
                        "context_tokens": prompt_tokens,
                    })
                if delta:
                    reply_chunks.append(delta)
                    decode_tokens += 1 if not isinstance(timings, dict) else 0
                    live_decode_ms = max(1.0, (now - (t_first or t_start)) * 1000.0)
                    tps = (decode_tokens / (live_decode_ms / 1000.0)) if decode_tokens > 0 else 0.0
                    _emit({
                        "type": "token",
                        "text": delta,
                        "decode_tokens": decode_tokens,
                        "decode_ms": round(live_decode_ms, 1),
                        "tps": round(tps, 2),
                        "context_tokens": prompt_tokens + decode_tokens,
                    })

        reply = "".join(reply_chunks)
        if not decode_ms and t_first is not None:
            decode_ms = max(1.0, (time.perf_counter() - t_first) * 1000.0)
        tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
        self.session_turns.append((display_text or prompt, reply))
        self.ollama_messages.append({"role": "user", "content": prompt})
        self.ollama_messages.append({"role": "assistant", "content": reply})
        if len(self.ollama_messages) > 24:
            self.ollama_messages = self.ollama_messages[-24:]
        self.is_first_turn = False
        self.loaded_chat_context = ""

        free_v, total_v = get_gpu_vram_gb()
        telemetry_payload = {
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "decode_tokens": decode_tokens,
            "prompt_tokens": prompt_tokens,
            "context_tokens": prompt_tokens + decode_tokens,
            "tps": round(tps, 2),
            "vram_alloc_gb": round(max(0.0, total_v - free_v), 2),
            "vram_peak_gb": round(max(0.0, total_v - free_v), 2),
            "tiers": None,
            "cache": {
                "hot_hits": 0, "warm_hits": 0, "cold_misses": 0,
                "hot_pct": 0.0, "warm_pct": 0.0, "cold_pct": 0.0,
                "cpu_avx_hits": 0, "prefetch_hits": 0,
            },
            "backend": "llamacpp",
            "images_sent": len(image_urls),
        }
        plan_info_payload = {
            "category": "vision" if image_urls else "llamacpp",
            "sub_branch": "vision" if image_urls else "llamacpp",
            "complexity": "auto",
            "staged_hot": 0,
            "staged_warm": 0,
            "plan_ms": 0.0,
        }
        saved_chat = self.chat_history.append_turn(
            chat_id=self.active_chat_id,
            user_display=display_text,
            user_prompt=prompt,
            assistant_reply=reply,
            attachments_meta=attachments_meta,
            plan_info=plan_info_payload,
            telemetry=telemetry_payload,
            memory_saved=new_facts,
            stopped=stopped,
        )
        self.active_chat_id = saved_chat["id"]
        self._bind_active_chat_memory(saved_chat["id"])
        self._bump_status_version()
        _emit({
            "type": "done",
            "stopped": stopped,
            "reply": reply,
            "chat_id": saved_chat["id"],
            "chat_title": saved_chat["title"],
            "telemetry": telemetry_payload,
        })

    def _run_ollama_chat_job(
        self,
        prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        _emit,
    ):
        ollama_name = self.ollama_model or ""
        if not ollama_name:
            raise RuntimeError("No Ollama model is currently active.")
        if not self._ensure_ollama_running(wait_s=10.0):
            raise RuntimeError("Ollama server is not running on 127.0.0.1:11434.")

        images_b64: List[str] = []
        for att in attachments_meta:
            if isinstance(att, dict) and att.get("kind") == "image":
                b64 = _load_attachment_image_b64(att)
                if b64:
                    images_b64.append(b64)

        if images_b64 and not self.supports_vision:
            _emit({
                "type": "notice",
                "text": f"{ollama_name} does not advertise vision support; sending text only.",
            })
            images_b64 = []

        new_facts = self.memory.extract_and_store(display_text or prompt)
        if new_facts:
            _emit({"type": "memory_saved", "facts": new_facts})

        base_prompt = self.system_prompt
        if self.is_first_turn and self.loaded_chat_context:
            base_prompt = f"{self.system_prompt}\n\nEarlier messages in this conversation (for continuity):\n{self.loaded_chat_context}"
        system_prompt = self.memory.build_system_prompt(base_prompt=base_prompt)

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.ollama_messages[-12:])
        user_msg: Dict[str, Any] = {"role": "user", "content": prompt}
        if images_b64:
            user_msg["images"] = images_b64
        messages.append(user_msg)

        payload: Dict[str, Any] = {
            "model": ollama_name,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
                "top_p": float(self.top_p),
                "top_k": int(self.top_k),
                "repeat_penalty": float(self.repetition_penalty),
            },
        }

        _emit({"type": "phase", "phase": "thinking_prefill"})
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_start = time.perf_counter()
        t_first = None
        reply_chunks: List[str] = []
        decode_tokens = 0
        prompt_tokens = 0
        prefill_ms = 0.0
        decode_ms = 0.0
        stopped = False
        sent_prefill_phase = False

        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if self.stop_event.is_set():
                    stopped = True
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except Exception:
                    continue
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                msg = chunk.get("message") or {}
                delta = str(msg.get("content") or "")
                now = time.perf_counter()
                if not sent_prefill_phase and (delta or chunk.get("done")):
                    sent_prefill_phase = True
                    t_first = now
                    prefill_ms = (now - t_start) * 1000.0
                    _emit({
                        "type": "phase",
                        "phase": "prefill",
                        "prefill_ms": round(prefill_ms, 1),
                        "prompt_tokens": prompt_tokens,
                        "context_tokens": prompt_tokens,
                    })
                if delta:
                    reply_chunks.append(delta)
                    decode_tokens += 1
                    decode_ms = max(1.0, (now - (t_first or t_start)) * 1000.0)
                    tps = decode_tokens / (decode_ms / 1000.0)
                    _emit({
                        "type": "token",
                        "text": delta,
                        "decode_tokens": decode_tokens,
                        "decode_ms": round(decode_ms, 1),
                        "tps": round(tps, 2),
                        "context_tokens": prompt_tokens + decode_tokens,
                    })
                if chunk.get("done"):
                    if chunk.get("prompt_eval_count"):
                        prompt_tokens = int(chunk["prompt_eval_count"])
                    if chunk.get("eval_count"):
                        decode_tokens = int(chunk["eval_count"])
                    if chunk.get("prompt_eval_duration"):
                        prefill_ms = float(chunk["prompt_eval_duration"]) / 1e6
                    if chunk.get("eval_duration"):
                        decode_ms = float(chunk["eval_duration"]) / 1e6
                    break

        reply = "".join(reply_chunks)
        tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
        self.session_turns.append((display_text or prompt, reply))
        self.ollama_messages.append({"role": "user", "content": prompt})
        self.ollama_messages.append({"role": "assistant", "content": reply})
        if len(self.ollama_messages) > 24:
            self.ollama_messages = self.ollama_messages[-24:]
        self.is_first_turn = False
        self.loaded_chat_context = ""

        free_v, total_v = get_gpu_vram_gb()
        telemetry_payload = {
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "decode_tokens": decode_tokens,
            "prompt_tokens": prompt_tokens,
            "context_tokens": prompt_tokens + decode_tokens,
            "tps": round(tps, 2),
            "vram_alloc_gb": round(max(0.0, total_v - free_v), 2),
            "vram_peak_gb": round(max(0.0, total_v - free_v), 2),
            "tiers": None,
            "cache": {
                "hot_hits": 0, "warm_hits": 0, "cold_misses": 0,
                "hot_pct": 0.0, "warm_pct": 0.0, "cold_pct": 0.0,
                "cpu_avx_hits": 0, "prefetch_hits": 0,
            },
            "backend": "ollama",
            "images_sent": len(images_b64),
        }
        plan_info_payload = {
            "category": "vision" if images_b64 else "ollama",
            "sub_branch": "vision" if images_b64 else "ollama",
            "complexity": "auto",
            "staged_hot": 0,
            "staged_warm": 0,
            "plan_ms": 0.0,
        }
        saved_chat = self.chat_history.append_turn(
            chat_id=self.active_chat_id,
            user_display=display_text,
            user_prompt=prompt,
            assistant_reply=reply,
            attachments_meta=attachments_meta,
            plan_info=plan_info_payload,
            telemetry=telemetry_payload,
            memory_saved=new_facts,
            stopped=stopped,
        )
        self.active_chat_id = saved_chat["id"]
        self._bind_active_chat_memory(saved_chat["id"])
        self._bump_status_version()
        _emit({
            "type": "done",
            "stopped": stopped,
            "reply": reply,
            "chat_id": saved_chat["id"],
            "chat_title": saved_chat["title"],
            "telemetry": telemetry_payload,
        })

    def _run_chat_job(
        self,
        prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        request_id: str,
        evt_q: "queue.Queue",
    ):
        def _emit(payload: Dict[str, Any]):
            payload["request_id"] = request_id
            payload.setdefault("chat_id", self.active_chat_id)
            evt_q.put(payload)

        try:
            if self.backend == "ollama":
                self._run_ollama_chat_job(
                    prompt=prompt,
                    display_text=display_text,
                    attachments_meta=attachments_meta,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    _emit=_emit,
                )
                return
            if self.backend == "llamacpp":
                self._run_llamacpp_chat_job(
                    prompt=prompt,
                    display_text=display_text,
                    attachments_meta=attachments_meta,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    _emit=_emit,
                )
                return

            model = self.model
            planner = self.planner
            memory = self.memory

            if self.kv_cache is None:
                self.kv_cache = Qwen3KVCache(model.cfg.num_layers)
                self.is_first_turn = True

            if self.kv_cache.get_seq_length() > MAX_CONTEXT_TOKENS:
                memory.record_turns_summary(self.session_turns)
                self.kv_cache = Qwen3KVCache(model.cfg.num_layers)
                self.is_first_turn = True
                _emit({
                    "type": "notice",
                    "text": "Context compacted cleanly (session summary + long-term memories retained).",
                })

            _emit({"type": "phase", "phase": "preparing_experts"})
            model.store.reset_stats()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t_plan = time.perf_counter()
            plan = planner.plan_for_query(
                prompt=prompt,
                resident_hot=set(model.store.hot_pool.keys()),
                resident_warm=set(model.store.warm_pool.keys()),
                access_freq=model.store.access_freq,
                last_step=model.store.last_step,
                step_counter=model.store.step_counter,
            )
            model.store.apply_cpu_plan(plan)
            plan_ms = (time.perf_counter() - t_plan) * 1000.0

            plan_info_payload = {
                "type": "plan",
                "category": plan.category,
                "sub_branch": plan.sub_branch or plan.category,
                "complexity": plan.complexity,
                "branch_weights": plan.branch_weights,
                "hot_budget": plan.hot_budget,
                "warm_budget": plan.warm_budget,
                "cold_budget": plan.cold_budget,
                "staged_hot": len(plan.hot_experts),
                "staged_warm": len(plan.warm_experts),
                "used_learned_profile": plan.used_learned_profile,
                "plan_ms": round(plan_ms, 2),
                "free_vram_gb": round(plan.free_vram_gb, 2),
                "total_vram_gb": round(plan.total_vram_gb, 2),
                "target_vram_used_gb": round(plan.target_vram_used_gb, 2),
                "free_ram_gb": round(plan.free_ram_gb, 2),
            }
            _emit(dict(plan_info_payload))

            new_facts = memory.extract_and_store(display_text or prompt)
            if new_facts:
                _emit({"type": "memory_saved", "facts": new_facts})

            base_prompt = self.system_prompt
            if self.is_first_turn and self.loaded_chat_context:
                base_prompt = f"{self.system_prompt}\n\nEarlier messages in this conversation (for continuity):\n{self.loaded_chat_context}"
            system_prompt = memory.build_system_prompt(base_prompt=base_prompt)
            decoder = StreamingTextDecoder(model.tokenizer)
            reply_chunks: List[str] = []
            prefill_ms = 0.0
            decode_ms = 0.0
            decode_tokens = 0
            prompt_tokens = 0
            context_tokens = self.kv_cache.get_seq_length()
            stopped = False

            _emit({"type": "phase", "phase": "thinking_prefill"})
            for tok_id, info in model.stream_chat_turn(
                prompt=prompt,
                kv_cache=self.kv_cache,
                system_prompt=system_prompt,
                is_first_turn=self.is_first_turn,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
            ):
                if info["phase"] == "prefill":
                    prefill_ms = info["step_ms"]
                    prompt_tokens = info["prompt_tokens"]
                    context_tokens = info.get("context_tokens", context_tokens)
                    _emit({
                        "type": "phase",
                        "phase": "prefill",
                        "prefill_ms": round(prefill_ms, 1),
                        "prompt_tokens": prompt_tokens,
                        "context_tokens": context_tokens,
                    })
                else:
                    decode_ms += info["step_ms"]
                    decode_tokens += 1
                    context_tokens = info.get("context_tokens", context_tokens)

                if tok_id >= 0:
                    delta = decoder.push(tok_id)
                    if delta:
                        reply_chunks.append(delta)
                        tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
                        _emit({
                            "type": "token",
                            "text": delta,
                            "decode_tokens": decode_tokens,
                            "decode_ms": round(decode_ms, 1),
                            "tps": round(tps, 2),
                            "context_tokens": context_tokens,
                        })

                if self.stop_event.is_set():
                    stopped = True
                    break

            tail = decoder.flush()
            if tail and not self.stop_event.is_set():
                reply_chunks.append(tail)
                tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
                _emit({
                    "type": "token",
                    "text": tail,
                    "decode_tokens": decode_tokens,
                    "decode_ms": round(decode_ms, 1),
                    "tps": round(tps, 2),
                    "context_tokens": context_tokens,
                })

            reply = "".join(reply_chunks)
            planner.record_turn_activations(plan.category, model.store.turn_activations)
            self.session_turns.append((display_text or prompt, reply))
            self.is_first_turn = False
            self.loaded_chat_context = ""

            tiers = model.store.get_tier_bytes()
            st = model.store.stats
            total_hits = st["hot_hits"] + st["warm_hits"] + st["cold_misses"]
            hot_pct = (st["hot_hits"] / total_hits * 100.0) if total_hits else 0.0
            warm_pct = (st["warm_hits"] / total_hits * 100.0) if total_hits else 0.0
            cold_pct = (st["cold_misses"] / total_hits * 100.0) if total_hits else 0.0
            tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
            cuda_ok = torch.cuda.is_available()
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3) if cuda_ok else 0.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if cuda_ok else 0.0

            telemetry_payload = {
                "prefill_ms": round(prefill_ms, 1),
                "decode_ms": round(decode_ms, 1),
                "decode_tokens": decode_tokens,
                "prompt_tokens": prompt_tokens,
                "context_tokens": context_tokens,
                "tps": round(tps, 2),
                "vram_alloc_gb": round(alloc_gb, 2),
                "vram_peak_gb": round(peak_gb, 2),
                "tiers": tiers,
                "cache": {
                    "hot_hits": st["hot_hits"],
                    "warm_hits": st["warm_hits"],
                    "cold_misses": st["cold_misses"],
                    "hot_pct": round(hot_pct, 1),
                    "warm_pct": round(warm_pct, 1),
                    "cold_pct": round(cold_pct, 1),
                    "cpu_avx_hits": st.get("cpu_warm_hits", 0) + st.get("cpu_cold_hits", 0),
                    "prefetch_hits": st["prefetch_hits"],
                },
            }

            saved_chat = self.chat_history.append_turn(
                chat_id=self.active_chat_id,
                user_display=display_text,
                user_prompt=prompt,
                assistant_reply=reply,
                attachments_meta=attachments_meta,
                plan_info=plan_info_payload,
                telemetry=telemetry_payload,
                memory_saved=new_facts,
                stopped=stopped,
            )
            self.active_chat_id = saved_chat["id"]
            self._bind_active_chat_memory(saved_chat["id"])
            self._bump_status_version()

            _emit({
                "type": "done",
                "stopped": stopped,
                "reply": reply,
                "chat_id": saved_chat["id"],
                "chat_title": saved_chat["title"],
                "telemetry": telemetry_payload,
            })
        except Exception as exc:
            traceback.print_exc()
            _emit({
                "type": "error",
                "error": _friendly_runtime_error(exc),
                "technical_detail": f"{type(exc).__name__}: {exc}",
            })
        finally:
            self.stop_event.clear()
            has_engine = (
                (self.backend == "ollama" and bool(self.ollama_model))
                or (self.backend == "llamacpp" and self._llamacpp_proc is not None and self._llamacpp_proc.poll() is None)
                or (self.model is not None)
            )
            if has_engine and self.status != "error":
                self.status = "ready"
            self._bump_status_version()
            self.gen_lock.release()

    def _load_model(self):
        try:
            if not self.gguf_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {self.gguf_path}. "
                    "Download it first with: python download_30b.py --quant Q3_K_M"
                )
            model = Qwen3MoeTieredModel(
                gguf_path=self.gguf_path,
                hot_experts=self.args.hot_experts or 2000,
                warm_experts=self.args.warm_experts or 2000,
                prewarm=self.args.preload,
            )
            planner = CPUExpertPlanner(
                num_layers=model.cfg.num_layers,
                num_experts=model.cfg.num_experts,
                expert_mb=model.store.expert_mb,
                profile_path=self.profile_path,
                max_hot_cap=self.args.hot_experts,
                max_warm_cap=self.args.warm_experts,
            )
            kv_cache = Qwen3KVCache(model.cfg.num_layers)
            with self.gen_lock:
                self.model = model
                self.planner = planner
                self.kv_cache = kv_cache
                self.is_first_turn = True
                self.status = "ready"
                self.error_msg = None
                self._bump_status_version()
            print(f"[WebUI] Engine ready: {self.model_name}")
        except Exception as exc:
            self.status = "error"
            self.error_msg = f"{type(exc).__name__}: {exc}"
            self._bump_status_version()
            print(f"[WebUI] Engine failed to load: {self.error_msg}")

    def get_status_payload(self) -> Dict[str, Any]:
        free_vram_gb, total_vram_gb = get_gpu_vram_gb()
        free_ram_gb, total_ram_gb = get_system_memory_gb()
        cuda_ok = torch.cuda.is_available()
        vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3) if cuda_ok else 0.0
        vram_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if cuda_ok else 0.0

        tiers = None
        device = "cuda" if cuda_ok else "cpu"
        context_tokens = 0
        profiles: Dict[str, Dict[str, int]] = {}

        if self.backend == "ollama" and self.ollama_model:
            device = "vision" if self.supports_vision else "ollama"
        elif self.backend == "llamacpp" and self._llamacpp_proc is not None:
            device = "vision" if self.supports_vision else "llama.cpp"
        elif self.model is not None:
            device = self.model.device
            tiers = self.model.store.get_tier_bytes()
        if self.kv_cache is not None:
            context_tokens = self.kv_cache.get_seq_length()
        if self.planner is not None:
            for cat, pdata in self.planner.profiles.items():
                profiles[cat] = {
                    "samples": int(pdata.get("samples", 0)),
                    "active_experts": len(pdata.get("counts", {})),
                }

        return {
            "version": self.get_status_version(),
            "status": self.status,
            "error": self.error_msg,
            "model_name": self.model_name,
            "backend": self.backend,
            "gguf_path": f"{OLLAMA_PREFIX}{self.ollama_model}" if (self.backend == "ollama" and self.ollama_model) else str(self.gguf_path),
            "device": device,
            "cuda_available": cuda_ok,
            "supports_vision": self.supports_vision,
            "hardware": {
                "free_vram_gb": round(free_vram_gb, 2),
                "total_vram_gb": round(total_vram_gb, 2),
                "vram_alloc_gb": round(vram_alloc_gb, 2),
                "vram_peak_gb": round(vram_peak_gb, 2),
                "free_ram_gb": round(free_ram_gb, 2),
                "total_ram_gb": round(total_ram_gb, 2),
            },
            "tiers": tiers,
            "context_tokens": context_tokens,
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "memory_count": len(self.memory.list_facts()),
            "profiles": profiles,
        }

    def _chat_memory_path(self, chat_id: str) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(chat_id or "")).strip("_") or "default"
        return self.memory_dir / f"{safe_id}.json"

    def _bind_active_chat_memory(self, chat_id: str):
        target = self._chat_memory_path(chat_id)
        if self.memory.path != target:
            self.memory.bind_path(target, save=True)

    def get_memory_payload(self) -> Dict[str, Any]:
        return {
            "chat_id": self.active_chat_id,
            "facts": self.memory.list_facts(),
            "recent_summaries": list(self.memory.recent_summaries),
        }

    def add_memory(self, text: str, category: str = "note") -> Dict[str, Any]:
        added = self.memory.add_fact(category or "note", text)
        if added and self.model is not None:
            with self.gen_lock:
                if not self.is_first_turn:
                    self.memory.record_turns_summary(self.session_turns)
                    self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
                    self.is_first_turn = True
        payload = self.get_memory_payload()
        payload["added"] = added
        if added:
            self._bump_status_version()
        return payload

    def forget_memory(self, target: str) -> Dict[str, Any]:
        removed = self.memory.forget(target or "all")
        with self.gen_lock:
            self.ollama_messages.clear()
            if self.model is not None:
                self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
                self.session_turns.clear()
                self.is_first_turn = True
        payload = self.get_memory_payload()
        payload["removed"] = removed
        self._bump_status_version()
        return payload

    def clear_chat(self) -> Dict[str, Any]:
        with self.gen_lock:
            if self.active_chat_id is not None:
                self.memory.record_turns_summary(self.session_turns)
            self.session_turns.clear()
            self.ollama_messages.clear()
            self.active_chat_id = None
            self.loaded_chat_context = ""
            # Fresh empty memory for the new chat (isolated from previous chats)
            self.memory = LongTermMemory(path=None)
            if self.model is not None:
                self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
            self.is_first_turn = True
            ctx = self.kv_cache.get_seq_length() if self.kv_cache is not None else 0
        self._bump_status_version()
        return {"ok": True, "context_tokens": ctx, "active_chat_id": None}

    def load_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        chat = self.chat_history.get_chat(chat_id)
        if chat is None:
            return None
        with self.gen_lock:
            self.active_chat_id = chat["id"]
            self.memory = LongTermMemory(self._chat_memory_path(chat["id"]))
            self.session_turns.clear()
            self.ollama_messages.clear()
            msgs = chat.get("messages", [])
            # Build compact continuity context from the last 4 turns for follow-up questions
            pairs = []
            cur_u = None
            for m in msgs:
                if m.get("role") == "user":
                    cur_u = m.get("text") or m.get("prompt") or ""
                elif m.get("role") == "assistant" and cur_u is not None:
                    a_txt = m.get("text") or ""
                    pairs.append((cur_u, a_txt))
                    self.session_turns.append((cur_u, a_txt))
                    self.ollama_messages.append({"role": "user", "content": cur_u})
                    self.ollama_messages.append({"role": "assistant", "content": a_txt})
                    cur_u = None
            if len(self.ollama_messages) > 24:
                self.ollama_messages = self.ollama_messages[-24:]
            recap_lines = []
            for uq, ar in pairs[-4:]:
                u_s = " ".join(uq.split())[:220]
                a_s = " ".join(ar.split())[:300]
                if u_s:
                    recap_lines.append(f"User: {u_s}")
                if a_s:
                    recap_lines.append(f"Assistant: {a_s}")
            self.loaded_chat_context = "\n".join(recap_lines)
            if self.model is not None:
                self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
            self.is_first_turn = True
        self._bump_status_version()
        return chat

    def rename_chat(self, chat_id: str, new_title: str) -> Optional[Dict[str, Any]]:
        chat = self.chat_history.rename_chat(chat_id, new_title)
        if chat is None:
            return None
        return {
            "ok": True,
            "chat": chat,
            "chats": self.chat_history.list_chats(),
            "active_chat_id": self.active_chat_id,
        }

    def rewind_chat(self, chat_id: str, keep_messages: int) -> Optional[Dict[str, Any]]:
        chat = self.chat_history.rewind_chat(chat_id, keep_messages)
        if chat is None:
            return None
        if self.active_chat_id == chat_id:
            with self.gen_lock:
                self.session_turns.clear()
                self.ollama_messages.clear()
                msgs = chat.get("messages", [])
                pairs = []
                cur_u = None
                for m in msgs:
                    if m.get("role") == "user":
                        cur_u = m.get("text") or m.get("prompt") or ""
                    elif m.get("role") == "assistant" and cur_u is not None:
                        a_txt = m.get("text") or ""
                        pairs.append((cur_u, a_txt))
                        self.session_turns.append((cur_u, a_txt))
                        self.ollama_messages.append({"role": "user", "content": cur_u})
                        self.ollama_messages.append({"role": "assistant", "content": a_txt})
                        cur_u = None
                if len(self.ollama_messages) > 24:
                    self.ollama_messages = self.ollama_messages[-24:]
                recap_lines = []
                for uq, ar in pairs[-4:]:
                    u_s = " ".join(uq.split())[:220]
                    a_s = " ".join(ar.split())[:300]
                    if u_s:
                        recap_lines.append(f"User: {u_s}")
                    if a_s:
                        recap_lines.append(f"Assistant: {a_s}")
                self.loaded_chat_context = "\n".join(recap_lines)
                if self.model is not None:
                    self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
                self.is_first_turn = True
            self._bump_status_version()
        return chat

    def delete_chat(self, chat_id: str) -> Dict[str, Any]:
        removed = self.chat_history.delete_chat(chat_id)
        if removed:
            mem_path = self._chat_memory_path(chat_id)
            if mem_path.exists():
                try:
                    mem_path.unlink()
                except OSError:
                    pass
        reset_active = False
        if removed and self.active_chat_id == chat_id:
            self.clear_chat()
            reset_active = True
        return {
            "ok": removed,
            "reset_active": reset_active,
            "chats": self.chat_history.list_chats(),
            "active_chat_id": self.active_chat_id,
        }

    def get_settings_payload(self) -> Dict[str, Any]:
        recommended = None
        if self.planner is not None:
            hb, wb, free_v, free_r, _, _ = self.planner.compute_tier_budgets("low", 0, 0)
            recommended = {
                "hot_budget": hb,
                "warm_budget": wb,
                "free_vram_gb": round(free_v, 2),
                "free_ram_gb": round(free_r, 2),
            }
        return {
            "auto_optimize": self.auto_optimize,
            "opt_preset": self.opt_preset,
            "vram_headroom_gb": self.vram_headroom_gb,
            "ram_headroom_gb": self.ram_headroom_gb,
            "max_hot_cap": self.max_hot_cap,
            "max_warm_cap": self.max_warm_cap,
            "lookahead": self.lookahead,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "system_prompt": self.system_prompt,
            "show_planner": self.show_planner,
            "show_telemetry": self.show_telemetry,
            "sidebar_collapsed": self.sidebar_collapsed,
            "max_tokens": self.default_max_tokens,
            "temperature": self.default_temperature,
            "voice_stt_model": self.voice_stt_model,
            "voice_tts_backend": self.voice_tts_backend,
            "voice_tts_voice": self.voice_tts_voice,
            "voice_tts_speed": self.voice_tts_speed,
            "voice_auto_send": self.voice_auto_send,
            "voice_barge_in": self.voice_barge_in,
            "voice_silence_ms": self.voice_silence_ms,
            "recommended": recommended,
        }

    def update_settings(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if "auto_optimize" in body:
            self.auto_optimize = bool(body["auto_optimize"])
        if "opt_preset" in body and str(body["opt_preset"]) in OPT_PRESETS:
            self.opt_preset = str(body["opt_preset"])
            preset = OPT_PRESETS[self.opt_preset]
            self.vram_headroom_gb = preset["vram_headroom_gb"]
            self.ram_headroom_gb = preset["ram_headroom_gb"]
        else:
            if "vram_headroom_gb" in body:
                self.vram_headroom_gb = max(0.25, min(4.0, float(body["vram_headroom_gb"])))
            if "ram_headroom_gb" in body:
                self.ram_headroom_gb = max(0.5, min(8.0, float(body["ram_headroom_gb"])))

        if self.auto_optimize:
            self.max_hot_cap = None
            self.max_warm_cap = None
        else:
            if "max_hot_cap" in body:
                v = body["max_hot_cap"]
                self.max_hot_cap = max(8, int(v)) if v not in (None, "", 0) else None
            if "max_warm_cap" in body:
                v = body["max_warm_cap"]
                self.max_warm_cap = max(0, int(v)) if v not in (None, "") else None

        if "lookahead" in body:
            self.lookahead = bool(body["lookahead"])
        if "top_p" in body:
            self.top_p = max(0.05, min(1.0, float(body["top_p"])))
        if "top_k" in body:
            self.top_k = max(0, min(200, int(body["top_k"])))
        if "repetition_penalty" in body:
            self.repetition_penalty = max(1.0, min(2.0, float(body["repetition_penalty"])))
        if "system_prompt" in body:
            sp = str(body["system_prompt"]).strip()
            self.system_prompt = sp or "You are a helpful AI assistant."
        if "show_planner" in body:
            self.show_planner = bool(body["show_planner"])
        if "show_telemetry" in body:
            self.show_telemetry = bool(body["show_telemetry"])
        if "sidebar_collapsed" in body:
            self.sidebar_collapsed = bool(body["sidebar_collapsed"])
        if "max_tokens" in body:
            self.default_max_tokens = max(32, min(4096, int(body["max_tokens"])))
        if "temperature" in body:
            self.default_temperature = max(0.0, min(2.0, float(body["temperature"])))
        if "voice_stt_model" in body:
            vm = str(body["voice_stt_model"]).strip()
            if vm in ALLOWED_VOICE_STT_MODELS:
                self.voice_stt_model = vm
        if "voice_tts_backend" in body:
            vb = str(body["voice_tts_backend"]).strip().lower()
            if vb in ALLOWED_VOICE_TTS_BACKENDS:
                self.voice_tts_backend = vb
        if "voice_tts_voice" in body:
            self.voice_tts_voice = str(body["voice_tts_voice"] or "").strip()[:200]
        if "voice_tts_speed" in body:
            try:
                self.voice_tts_speed = max(0.5, min(2.0, float(body["voice_tts_speed"])))
            except (TypeError, ValueError):
                pass
        if "voice_auto_send" in body:
            self.voice_auto_send = bool(body["voice_auto_send"])
        if "voice_barge_in" in body:
            self.voice_barge_in = bool(body["voice_barge_in"])
        if "voice_silence_ms" in body:
            try:
                self.voice_silence_ms = max(400, min(4000, int(body["voice_silence_ms"])))
            except (TypeError, ValueError):
                pass

        if self.planner is not None:
            self.planner.vram_safety_headroom_gb = self.vram_headroom_gb
            self.planner.ram_safety_headroom_gb = self.ram_headroom_gb
            self.planner.max_hot_cap = self.max_hot_cap
            self.planner.max_warm_cap = self.max_warm_cap
        if self.model is not None:
            self.model.store.enable_lookahead = self.lookahead

        self._save_ui_prefs()
        return self.get_settings_payload()

    def get_models_payload(self) -> Dict[str, Any]:
        DEFAULT_30B_DIR.mkdir(parents=True, exist_ok=True)
        installed = []
        has_llamacpp = bool(self._llamacpp_exe or _find_llama_server_exe())
        for p in sorted(DEFAULT_30B_DIR.glob("*.gguf")):
            is_mmproj = _is_mmproj_gguf(p)
            arch = "clip" if is_mmproj else _peek_gguf_arch(p)
            is_moe = (not is_mmproj) and (arch in SUPPORTED_GGUF_ARCHS)
            is_llamacpp = (not is_mmproj) and (not is_moe) and (arch != "unknown") and has_llamacpp
            mmproj = _find_matching_mmproj(p) if is_llamacpp else None
            supported = is_moe or is_llamacpp
            backend_name = "moe" if is_moe else ("llamacpp" if is_llamacpp else "moe")
            is_active = (
                (self.backend == "moe" and is_moe and p.resolve() == self.gguf_path.resolve())
                or (self.backend == "llamacpp" and is_llamacpp and p.resolve() == self.gguf_path.resolve())
            )
            installed.append({
                "filename": p.name,
                "path": str(p),
                "backend": backend_name,
                "size_gb": round(p.stat().st_size / (1024 ** 3), 2),
                "active": is_active,
                "is_mmproj": is_mmproj,
                "arch": arch,
                "vision": (mmproj is not None),
                "mmproj_name": mmproj.name if mmproj is not None else None,
                "supported": supported,
            })
        ollama_models = self._refresh_ollama_models(auto_start=False, max_age_s=15.0)
        for om in ollama_models:
            om_copy = dict(om)
            om_copy["active"] = (self.backend == "ollama" and self.ollama_model == om["filename"])
            installed.append(om_copy)
        vision_models = [
            {"name": m["filename"], "path": m["path"], "backend": m.get("backend", "ollama")}
            for m in installed
            if m.get("vision") and m.get("supported")
        ]
        catalog = []
        for item in MODEL_CATALOG:
            fpath = DEFAULT_30B_DIR / item["filename"]
            ppath = DEFAULT_30B_DIR / (item["filename"] + ".part")
            catalog.append({
                **item,
                "installed": fpath.exists(),
                "partial_gb": round(ppath.stat().st_size / (1024 ** 3), 2) if ppath.exists() else 0.0,
            })
        partials = []
        for pp in sorted(DEFAULT_30B_DIR.glob("*.gguf.part"), key=lambda p: p.stat().st_mtime, reverse=True):
            partials.append(self._read_part_meta(pp))
        with self.download_lock:
            dl = dict(self.download_state)
            # If idle and a partial exists, surface it cleanly so progress bar + Resume/Delete stay visible
            if dl.get("status") == "idle" and partials:
                p0 = partials[0]
                dl = {
                    "active": False,
                    "status": "paused",
                    "id": p0["id"],
                    "filename": p0["filename"],
                    "url": p0["url"],
                    "downloaded_bytes": p0["downloaded_bytes"],
                    "total_bytes": p0["total_bytes"],
                    "pct": p0["pct"],
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                    "error": None,
                    "error_recoverable": True,
                    "error_detail": None,
                }
        return {
            "version": self.get_models_version(),
            "installed": installed,
            "vision_models": vision_models,
            "ollama_available": bool(self._ollama_exe),
            "catalog": catalog,
            "partials": partials,
            "active_gguf": f"{OLLAMA_PREFIX}{self.ollama_model}" if (self.backend == "ollama" and self.ollama_model) else str(self.gguf_path),
            "free_disk_gb": _get_free_disk_gb(DEFAULT_30B_DIR),
            "download": dl,
        }

    def delete_installed_model(self, model_path: str) -> Tuple[bool, str]:
        p = Path((model_path or "").strip())
        if not p.exists():
            return False, "Model file not found."
        if p.resolve().parent != DEFAULT_30B_DIR.resolve():
            return False, "Refusing to delete files outside models_gguf."
        if p.resolve() == self.gguf_path.resolve() and (self.model is not None or self.backend == "llamacpp"):
            return False, "Cannot delete the currently active model. Switch to another model first."
        try:
            sz_gb = round(p.stat().st_size / (1024 ** 3), 2)
            p.unlink()
            self._bump_models_version()
            return True, f"Deleted {p.name} (freed {sz_gb} GB)."
        except Exception as exc:
            return False, f"Could not delete file: {exc}"

    def delete_model_part(self, filename: str) -> Tuple[bool, str]:
        safe_name = Path((filename or "").strip()).name
        if not safe_name:
            return False, "Filename is required."
        if safe_name.endswith(".part"):
            safe_name = safe_name[:-5]
        with self.download_lock:
            is_target = (self.download_state.get("filename") == safe_name)
            was_active = bool(self.download_state.get("active") and is_target)
            if is_target:
                self.download_state["status"] = "deleting"
                self._bump_models_version()
            if was_active:
                self.download_cancel.set()
        if was_active:
            # Wait briefly if a download was just cancelled
            for _ in range(20):
                with self.download_lock:
                    if not self.download_state["active"]:
                        break
                time.sleep(0.1)
        with self.download_lock:
            if self.download_state.get("filename") == safe_name and not self.download_state["active"]:
                self.download_state["status"] = "deleting"
                self._bump_models_version()
        part_path = DEFAULT_30B_DIR / (safe_name + ".part")
        try:
            if part_path.exists():
                part_path.unlink()
            self._cleanup_part_meta(safe_name)
        except Exception as exc:
            with self.download_lock:
                if self.download_state.get("filename") == safe_name:
                    self.download_state.update({
                        "active": False,
                        "status": "error",
                        "error": f"Could not delete partial download: {exc}",
                        "error_recoverable": True,
                        "error_detail": str(exc),
                    })
                    self._bump_models_version()
            return False, f"Could not delete partial download: {exc}"
        with self.download_lock:
            if self.download_state.get("filename") == safe_name:
                self.download_state.update({
                    "active": False,
                    "status": "idle",
                    "id": None,
                    "filename": None,
                    "url": None,
                    "downloaded_bytes": 0,
                    "total_bytes": 0,
                    "pct": 0.0,
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                    "error": None,
                    "error_recoverable": True,
                    "error_detail": None,
                })
            self._bump_models_version()
        return True, f"Deleted partial download {safe_name}.part"

    def _laptop_budget_for_tier(self, tier: str) -> Tuple[float, float]:
        _, total_vram = get_gpu_vram_gb()
        _, total_ram = get_system_memory_gb()
        presets = {
            "light": (0.0, 8.0),
            "mid": (4.0, 16.0),
            "pro": (8.0, 32.0),
        }
        return presets.get(tier, (total_vram, total_ram))

    def search_hf_models(self, query: str, tier: str = "auto") -> Dict[str, Any]:
        import requests
        q = (query or "").strip() or "Qwen3-30B-A3B GGUF"
        params = {
            "search": q,
            "filter": "gguf",
            "sort": "downloads",
            "direction": "-1",
            "limit": 12,
        }
        resp = requests.get("https://huggingface.co/api/models", params=params, timeout=12)
        resp.raise_for_status()
        items = resp.json()
        vram_gb, ram_gb = self._laptop_budget_for_tier(tier)
        results = []
        for it in items:
            rid = it.get("id") or it.get("modelId") or ""
            tags = it.get("tags") or []
            is_vision = any(t in ("image-text-to-text", "vision", "multimodal") for t in tags) or ("vl" in rid.lower() or "vision" in rid.lower())
            results.append({
                "id": rid,
                "downloads": int(it.get("downloads", 0)),
                "likes": int(it.get("likes", 0)),
                "vision": is_vision,
                "pipeline_tag": it.get("pipeline_tag") or "",
            })
        return {
            "query": q,
            "tier": tier,
            "vram_gb": round(vram_gb, 1),
            "ram_gb": round(ram_gb, 1),
            "results": results,
        }

    def list_hf_repo_ggufs(self, repo_id: str, tier: str = "auto") -> Dict[str, Any]:
        import requests
        rid = (repo_id or "").strip().strip("/")
        if not rid or "/" not in rid:
            raise ValueError("Invalid HuggingFace repo id")
        resp = requests.get(f"https://huggingface.co/api/models/{rid}", params={"blobs": "true"}, timeout=12)
        resp.raise_for_status()
        data = resp.json()
        vram_gb, ram_gb = self._laptop_budget_for_tier(tier)
        files = []
        for s in data.get("siblings", []):
            fname = s.get("rfilename", "")
            if not fname.lower().endswith(".gguf"):
                continue
            sz = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
            sz_gb = round(sz / (1024 ** 3), 2) if sz > 0 else 0.0
            if sz_gb <= 0:
                fit = "Unknown"
            elif sz_gb <= max(2.0, vram_gb + ram_gb * 0.45):
                fit = "Fits Smoothly"
            elif sz_gb <= max(4.0, vram_gb + ram_gb * 0.85):
                fit = "3-Tier Streaming"
            else:
                fit = "Too Heavy"
            files.append({
                "filename": Path(fname).name,
                "rfilename": fname,
                "size_gb": sz_gb,
                "fit": fit,
                "url": f"https://huggingface.co/{rid}/resolve/main/{quote(fname, safe='/')}",
            })
        files.sort(key=lambda x: x["size_gb"])
        return {"repo": rid, "files": files}

    def start_model_install(self, quant: Optional[str] = None, url: Optional[str] = None, filename: Optional[str] = None) -> Tuple[bool, str]:
        with self.download_lock:
            if self.download_state["active"]:
                return False, "A model download is already in progress."

        target_id = quant or "custom"
        if quant:
            match = next((c for c in MODEL_CATALOG if c["id"] == quant), None)
            if not match:
                return False, f"Unknown quantization: {quant}"
            target_url = match["url"]
            target_name = match["filename"]
        else:
            target_url = (url or "").strip()
            ok_url, url_err = _validate_custom_download_url(target_url)
            if not ok_url:
                return False, url_err
            raw_name = (filename or target_url.split("?")[0].rstrip("/").split("/")[-1] or "custom_model.gguf").strip()
            if not raw_name.endswith(".gguf"):
                raw_name += ".gguf"
            target_name = Path(raw_name).name

        DEFAULT_30B_DIR.mkdir(parents=True, exist_ok=True)
        part_path = DEFAULT_30B_DIR / (target_name + ".part")
        prev_meta = self._read_part_meta(part_path) if part_path.exists() else {}
        prev_bytes = int(prev_meta.get("downloaded_bytes") or 0)
        prev_total = int(prev_meta.get("total_bytes") or 0)
        prev_pct = round(min(99.9, (prev_bytes / prev_total) * 100.0), 1) if prev_total > 0 else 0.0
        if prev_total > 0:
            rem_gb = max(0.0, (prev_total - prev_bytes) / (1024 ** 3))
            free_gb = _get_free_disk_gb(DEFAULT_30B_DIR)
            if free_gb > 0 and free_gb < rem_gb * 1.15:
                return False, f"Not enough disk space: need ~{rem_gb * 1.15:.1f} GB free, only {free_gb:.1f} GB available."
        self._write_part_meta(target_name, target_id, target_url, total_bytes=prev_total)
        self.download_cancel.clear()
        with self.download_lock:
            self.download_state = {
                "active": True,
                "status": "queued",
                "id": target_id,
                "filename": target_name,
                "url": target_url,
                "downloaded_bytes": prev_bytes,
                "total_bytes": prev_total,
                "pct": prev_pct,
                "speed_mbs": 0.0,
                "eta_min": 0.0,
                "error": None,
                "error_recoverable": True,
                "error_detail": None,
            }
            self._bump_models_version()

        t = threading.Thread(
            target=self._download_worker,
            args=(target_id, target_name, target_url),
            name="model-downloader",
            daemon=True,
        )
        t.start()
        return True, f"Started downloading {target_name}"

    def _download_worker(self, target_id: str, filename: str, url: str):
        try:
            import requests
            DEFAULT_30B_DIR.mkdir(parents=True, exist_ok=True)
            final_path = DEFAULT_30B_DIR / filename
            part_path = DEFAULT_30B_DIR / (filename + ".part")

            if final_path.exists():
                with self.download_lock:
                    self.download_state.update({
                        "active": False,
                        "status": "ready",
                        "pct": 100.0,
                        "downloaded_bytes": final_path.stat().st_size,
                        "total_bytes": final_path.stat().st_size,
                        "speed_mbs": 0.0,
                        "eta_min": 0.0,
                        "error": None,
                        "error_recoverable": True,
                        "error_detail": None,
                    })
                    self._bump_models_version()
                return

            head = requests.head(url, allow_redirects=True, timeout=(15, 30))
            head.raise_for_status()
            total_bytes = int(head.headers.get("Content-Length", 0))
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

            session_start = time.perf_counter()
            downloaded_session = 0

            with requests.get(url, headers=headers, stream=True, timeout=(20, 60)) as resp:
                if existing > 0 and resp.status_code == 200:
                    existing = 0
                    mode = "wb"
                elif resp.status_code in (200, 206):
                    mode = "ab" if existing > 0 else "wb"
                else:
                    resp.raise_for_status()
                    mode = "wb"

                if total_bytes == 0:
                    total_bytes = existing + int(resp.headers.get("Content-Length", 0))

                # Preflight disk check once remote size is known
                if total_bytes > existing:
                    rem_gb = (total_bytes - existing) / (1024 ** 3)
                    free_gb = _get_free_disk_gb(DEFAULT_30B_DIR)
                    if free_gb > 0 and free_gb < rem_gb * 1.15:
                        with self.download_lock:
                            self.download_state.update({
                                "active": False,
                                "status": "error",
                                "error": f"Low disk space: need ~{rem_gb * 1.15:.1f} GB free, only {free_gb:.1f} GB available.",
                                "error_recoverable": False,
                                "error_detail": None,
                            })
                            self._bump_models_version()
                        return

                self._write_part_meta(filename, target_id, url, total_bytes=total_bytes)
                with self.download_lock:
                    self.download_state.update({
                        "status": "downloading",
                        "downloaded_bytes": existing,
                        "total_bytes": total_bytes,
                        "pct": round((existing / total_bytes * 100.0), 1) if total_bytes else 0.0,
                        "error": None,
                        "error_detail": None,
                    })
                    self._bump_models_version()

                last_upd = 0.0
                checked_magic = (existing >= 4)
                with open(part_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=262144):
                        if self.download_cancel.is_set():
                            f.flush()
                            pct_now = round((existing / total_bytes * 100.0), 1) if total_bytes else 0.0
                            with self.download_lock:
                                self.download_state.update({
                                    "active": False,
                                    "status": "paused",
                                    "downloaded_bytes": existing,
                                    "total_bytes": total_bytes,
                                    "pct": pct_now,
                                    "speed_mbs": 0.0,
                                    "eta_min": 0.0,
                                })
                                self._bump_models_version()
                            return
                        if not chunk:
                            continue
                        if not checked_magic and len(chunk) >= 4 and existing == 0:
                            checked_magic = True
                            with self.download_lock:
                                self.download_state["status"] = "verifying"
                                self._bump_models_version()
                            if chunk[:4] != b"GGUF":
                                with self.download_lock:
                                    self.download_state.update({
                                        "active": False,
                                        "status": "error",
                                        "error": "This URL did not return a valid GGUF model file (wrong file format or login wall).",
                                        "error_recoverable": False,
                                        "error_detail": "Invalid GGUF magic header",
                                    })
                                    self._bump_models_version()
                                return
                            with self.download_lock:
                                self.download_state["status"] = "downloading"
                                self._bump_models_version()
                        f.write(chunk)
                        existing += len(chunk)
                        downloaded_session += len(chunk)
                        now = time.perf_counter()
                        if now - last_upd >= 0.4:
                            elapsed = max(1e-3, now - session_start)
                            speed_mbs = (downloaded_session / (1024 * 1024)) / elapsed
                            rem_mb = max(0, total_bytes - existing) / (1024 * 1024)
                            eta_min = (rem_mb / speed_mbs / 60.0) if speed_mbs > 0 else 0.0
                            pct = (existing / total_bytes * 100.0) if total_bytes else 0.0
                            with self.download_lock:
                                self.download_state.update({
                                    "downloaded_bytes": existing,
                                    "total_bytes": total_bytes,
                                    "pct": round(pct, 1),
                                    "speed_mbs": round(speed_mbs, 2),
                                    "eta_min": round(eta_min, 1),
                                })
                                self._bump_models_version()
                            last_upd = now
                    f.flush()

            with self.download_lock:
                self.download_state.update({
                    "status": "verifying",
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                })
                self._bump_models_version()
            if not part_path.exists() or part_path.stat().st_size < 4:
                with self.download_lock:
                    self.download_state.update({
                        "active": False,
                        "status": "error",
                        "error": "Downloaded file is empty or missing.",
                        "error_recoverable": False,
                        "error_detail": "Partial file missing or shorter than 4 bytes",
                    })
                    self._bump_models_version()
                return
            with open(part_path, "rb") as vf:
                magic = vf.read(4)
            if magic != b"GGUF":
                with self.download_lock:
                    self.download_state.update({
                        "active": False,
                        "status": "error",
                        "error": "Downloaded file failed GGUF header verification.",
                        "error_recoverable": False,
                        "error_detail": "Invalid GGUF magic header",
                    })
                    self._bump_models_version()
                return

            part_path.rename(final_path)
            self._cleanup_part_meta(filename)
            with self.download_lock:
                self.download_state.update({
                    "active": False,
                    "status": "ready",
                    "downloaded_bytes": final_path.stat().st_size,
                    "total_bytes": final_path.stat().st_size,
                    "pct": 100.0,
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                    "error": None,
                    "error_recoverable": True,
                    "error_detail": None,
                })
                self._bump_models_version()
        except Exception as exc:
            msg = str(exc)
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code in (401, 403, 404, 410):
                recoverable = False
                user_msg = f"File not accessible or removed (HTTP {status_code}). Check the link or delete this partial download."
            elif status_code == 429:
                recoverable = True
                user_msg = "HuggingFace rate-limited the request (429). Wait a moment and click Resume."
            else:
                recoverable = True
                user_msg = f"Network error — your progress is saved. Click Resume to continue. ({type(exc).__name__})"
            with self.download_lock:
                self.download_state.update({
                    "active": False,
                    "status": "error",
                    "error": user_msg,
                    "error_detail": msg,
                    "error_recoverable": recoverable,
                })
                self._bump_models_version()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        try:
            self.memory.record_turns_summary(self.session_turns)
        except Exception:
            pass
        if self.model is not None:
            try:
                self.model.close()
            except Exception:
                pass
        self._stop_llamacpp_server()
        if self.backend == "ollama" and self.ollama_model:
            self._ollama_unload_model(self.ollama_model)
        if self._ollama_proc is not None and self._ollama_proc.poll() is None:
            try:
                self._ollama_proc.terminate()
                self._ollama_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    self._ollama_proc.kill()
                except Exception:
                    pass
            except Exception:
                pass


def make_handler(state: EngineState):
    class WebUIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args):
            # Keep terminal output clean; log only non-200/errors if needed.
            pass

        def _is_valid_host(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if not host_hdr:
                return True
            if host_hdr.startswith("["):
                host_only = host_hdr.split("]")[0].lstrip("[")
            else:
                host_only = host_hdr.split(":")[0]
            return host_only in ALLOWED_HOSTS

        def _send_security_headers(self, include_csp: bool = False):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            if include_csp:
                self.send_header("Content-Security-Policy", CSP_POLICY)

        def _etag_matches(self, etag: str) -> bool:
            inm = self.headers.get("If-None-Match")
            if not inm:
                return False
            target_norm = etag[2:] if etag.startswith("W/") else etag
            for token in inm.split(","):
                t = token.strip()
                if t == "*":
                    return True
                t_norm = t[2:] if t.startswith("W/") else t
                if t == etag or t_norm == target_norm:
                    return True
            return False

        def _send_not_modified(self, etag: str):
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(include_csp=False)
            self.end_headers()

        def _send_json(self, code: int, payload: Dict[str, Any], etag: Optional[str] = None):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if etag:
                self.send_header("ETag", etag)
            self._send_security_headers(include_csp=False)
            self.end_headers()
            self.wfile.write(raw)

        def _send_static_file(self, file_path: Path, include_csp: bool = False):
            data = file_path.read_bytes()
            ext = file_path.suffix.lower()
            content_type = STATIC_MIME_TYPES.get(ext, "application/octet-stream")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(include_csp=include_csp)
            self.end_headers()
            self.wfile.write(data)

        def _is_valid_origin(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return True
            try:
                host = (urlparse(origin).hostname or "").strip().lower()
            except Exception:
                return False
            return host in ALLOWED_HOSTS

        def _is_valid_post_content_type(self, path: str) -> bool:
            ctype = (self.headers.get("Content-Type") or "").strip().lower()
            if "application/json" in ctype:
                return True
            length_hdr = (self.headers.get("Content-Length") or "").strip()
            try:
                has_body = int(length_hdr) > 0 if length_hdr else False
            except ValueError:
                return False
            if not has_body and path in BODYLESS_POST_ROUTES:
                return True
            return False

        def _read_json_body(self, max_bytes: int = MAX_JSON_BODY_BYTES) -> Optional[Dict[str, Any]]:
            length_hdr = self.headers.get("Content-Length")
            if not length_hdr:
                return {}
            try:
                length = int(length_hdr)
            except ValueError:
                return None
            if length < 0:
                return None
            if length > max_bytes:
                raise _PayloadTooLargeError(f"Request body exceeds {max_bytes // (1024 * 1024)} MB limit.")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else None
            except Exception:
                return None

        def _send_sse(self, event: Dict[str, Any]) -> bool:
            line = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(line)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def do_GET(self):
            if not self._is_valid_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Host header"})
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                if not UI_INDEX_PATH.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "ui/index.html not found"})
                    return
                self._send_static_file(UI_INDEX_PATH, include_csp=True)
                return

            if path == "/styles.css":
                target, code = _resolve_safe_child(UI_DIR, "styles.css", allow_subdirs=False)
                if target is None:
                    self._send_json(code, {"error": "ui/styles.css not found"})
                    return
                self._send_static_file(target, include_csp=False)
                return

            if path.startswith("/js/"):
                rel = path[len("/js/"):]
                target, code = _resolve_safe_child(UI_DIR / "js", rel, allow_subdirs=True)
                if target is None:
                    msg = "Forbidden" if code == HTTPStatus.FORBIDDEN else "Script not found"
                    self._send_json(code, {"error": msg})
                    return
                self._send_static_file(target, include_csp=False)
                return

            if path.startswith("/api/attachments/"):
                raw_name = path[len("/api/attachments/"):]
                target, code = _resolve_safe_child(ATTACHMENTS_DIR, raw_name, allow_subdirs=False)
                if target is None:
                    msg = "Invalid attachment filename" if code == HTTPStatus.FORBIDDEN else "Attachment not found"
                    self._send_json(code, {"error": msg})
                    return
                data = target.read_bytes()
                ext = target.suffix.lower()
                self.send_response(HTTPStatus.OK)
                if ext == ".svg":
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                else:
                    mime = ALLOWED_ATTACHMENT_EXTS.get(ext) or STATIC_MIME_TYPES.get(ext) or "application/octet-stream"
                    self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, max-age=86400")
                self._send_security_headers(include_csp=False)
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/status":
                ver = state.get_status_version()
                etag = f'W/"{ver}"'
                if self._etag_matches(etag):
                    self._send_not_modified(etag)
                    return
                payload = state.get_status_payload()
                self._send_json(HTTPStatus.OK, payload, etag=f'W/"{payload["version"]}"')
                return

            if path == "/api/memory":
                self._send_json(HTTPStatus.OK, state.get_memory_payload())
                return

            if path == "/api/settings":
                self._send_json(HTTPStatus.OK, state.get_settings_payload())
                return

            if path == "/api/voice/status":
                self._send_json(HTTPStatus.OK, state.get_voice_status_payload())
                return

            if path == "/api/models":
                ver = state.get_models_version()
                etag = f'W/"{ver}"'
                if self._etag_matches(etag):
                    self._send_not_modified(etag)
                    return
                payload = state.get_models_payload()
                self._send_json(HTTPStatus.OK, payload, etag=f'W/"{payload["version"]}"')
                return

            if path == "/api/chats":
                self._send_json(HTTPStatus.OK, {
                    "chats": state.chat_history.list_chats(),
                    "active_chat_id": state.active_chat_id,
                })
                return

            if path == "/api/chats/export":
                qs = parse_qs(urlparse(self.path).query)
                chat_id = (qs.get("id") or [""])[0].strip()
                fmt = (qs.get("format") or ["md"])[0].strip().lower()
                if fmt not in ("md", "json"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported export format. Use 'md' or 'json'."})
                    return
                if not chat_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Chat id is required"})
                    return
                chat = state.chat_history.get_chat(chat_id)
                if chat is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                safe_title = re.sub(r"[^A-Za-z0-9_-]+", "_", str(chat.get("title") or chat_id)).strip("_")[:60] or chat_id
                if fmt == "json":
                    data = json.dumps(chat, indent=2, ensure_ascii=False).encode("utf-8")
                    ctype = "application/json; charset=utf-8"
                else:
                    lines = [f"# {chat.get('title', 'Chat Export')}", ""]
                    for m in chat.get("messages", []) or []:
                        role = "You" if m.get("role") == "user" else "Assistant"
                        ts = m.get("ts") or ""
                        header = f"## {role} ({ts})" if ts else f"## {role}"
                        lines.append(header)
                        lines.append("")
                        lines.append(str(m.get("text") or ""))
                        lines.append("")
                    data = "\n".join(lines).encode("utf-8")
                    ctype = "text/markdown; charset=utf-8"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{safe_title}.{fmt}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self._send_security_headers(include_csp=False)
                self.end_headers()
                self.wfile.write(data)
                return

            if path.startswith("/api/chats/"):
                chat_id = path.split("/api/chats/", 1)[1].strip("/")
                chat = state.chat_history.get_chat(chat_id)
                if chat is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                self._send_json(HTTPStatus.OK, {"chat": chat, "active_chat_id": state.active_chat_id})
                return

            if path == "/api/models/search":
                qs = parse_qs(urlparse(self.path).query)
                q = (qs.get("q") or [""])[0]
                tier = (qs.get("tier") or ["auto"])[0]
                try:
                    self._send_json(HTTPStatus.OK, state.search_hf_models(q, tier))
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"HuggingFace search failed: {exc}"})
                return

            if path == "/api/models/files":
                qs = parse_qs(urlparse(self.path).query)
                repo = (qs.get("repo") or [""])[0]
                tier = (qs.get("tier") or ["auto"])[0]
                try:
                    self._send_json(HTTPStatus.OK, state.list_hf_repo_ggufs(repo, tier))
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"Failed to fetch repo files: {exc}"})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self):
            if not self._is_valid_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Host header"})
                return
            path = urlparse(self.path).path
            if not self._is_valid_origin():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Origin header"})
                return
            if not self._is_valid_post_content_type(path):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Content-Type must be application/json"})
                return
            try:
                self._dispatch_POST(path)
            except _PayloadTooLargeError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": str(exc)})
            except Exception as exc:
                studio_logger.exception("Unhandled POST %s error: %s", path, exc)
                try:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                except Exception:
                    pass

        def _dispatch_POST(self, path: str):

            if path == "/api/stop":
                state.stop_event.set()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/extract_pdf":
                body = self._read_json_body(max_bytes=MAX_UPLOAD_BODY_BYTES)
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                b64 = str(body.get("data", ""))
                filename = str(body.get("filename", "document.pdf"))
                if not b64:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No PDF data provided"})
                    return
                try:
                    raw = base64.b64decode(b64)
                    text, pages = extract_pdf_text(raw)
                    if not text:
                        self._send_json(HTTPStatus.OK, {
                            "ok": False,
                            "filename": filename,
                            "pages": pages,
                            "error": "No extractable text found (PDF may be scanned/image-only or encrypted).",
                        })
                        return
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "filename": filename,
                        "pages": pages,
                        "text": text,
                    })
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Failed to parse PDF: {exc}"})
                return

            if path == "/api/clear":
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Cannot clear while generating. Stop generation first."})
                    return
                self._send_json(HTTPStatus.OK, state.clear_chat())
                return

            if path == "/api/memory":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                text = str(body.get("text", "")).strip()
                category = str(body.get("category", "note")).strip() or "note"
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Memory text is required"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Wait for generation to finish before editing memory."})
                    return
                self._send_json(HTTPStatus.OK, state.add_memory(text, category))
                return

            if path == "/api/memory/forget":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Wait for generation to finish before editing memory."})
                    return
                target = str(body.get("target", "all")).strip() or "all"
                self._send_json(HTTPStatus.OK, state.forget_memory(target))
                return

            if path == "/api/settings":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Wait for generation to finish."})
                    return
                self._send_json(HTTPStatus.OK, state.update_settings(body))
                return

            if path == "/api/stt":
                body = self._read_json_body(max_bytes=MAX_STT_BODY_BYTES)
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body"})
                    return
                audio_b64 = str(body.get("audio_b64") or "").strip()
                if not audio_b64:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "No audio data provided."})
                    return
                if audio_b64.startswith("data:") and ";base64," in audio_b64:
                    audio_b64 = audio_b64.split(";base64,", 1)[1].strip()
                if len(audio_b64) > (MAX_AUDIO_BYTES * 4 // 3) + 64:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Audio exceeds 25 MB limit."})
                    return
                raw_ext = str(body.get("ext") or ".webm").strip().lower()
                if raw_ext and not raw_ext.startswith("."):
                    raw_ext = "." + raw_ext
                ext = raw_ext if raw_ext in ALLOWED_AUDIO_EXTS else ".webm"
                model_name = str(body.get("model") or state.voice_stt_model or "base.en").strip()
                if model_name not in ALLOWED_VOICE_STT_MODELS:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid STT model: {model_name}"})
                    return
                try:
                    audio_bytes = base64.b64decode(audio_b64, validate=True)
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid base64 audio payload."})
                    return
                if not audio_bytes:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Decoded audio is empty."})
                    return
                if len(audio_bytes) > MAX_AUDIO_BYTES:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Audio exceeds 25 MB limit."})
                    return
                eng, err = state.get_voice_engine()
                if eng is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": f"Voice engine unavailable: {err}"})
                    return
                try:
                    res = eng.transcribe_bytes(audio_bytes, ext=ext, model_name=model_name)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except (RuntimeError, ImportError) as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": f"STT failed: {exc}"})
                    return
                self._send_json(HTTPStatus.OK, {
                    "ok": True,
                    "text": res.get("text", ""),
                    "language": res.get("language", "en"),
                    "model": res.get("model", model_name),
                    "duration_ms": res.get("duration_ms", 0.0),
                })
                return

            if path == "/api/tts":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body"})
                    return
                text = str(body.get("text") or "").strip()
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "No text provided."})
                    return
                if len(text) > MAX_TTS_TEXT_CHARS:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Text exceeds {MAX_TTS_TEXT_CHARS} character limit."})
                    return
                backend = str(body.get("backend") or state.voice_tts_backend or "auto").strip().lower()
                if backend not in ALLOWED_VOICE_TTS_BACKENDS:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid TTS backend: {backend}"})
                    return
                if backend == "browser":
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "Browser TTS backend selected; use Web Speech API."})
                    return
                voice = str(body.get("voice") if "voice" in body else state.voice_tts_voice or "").strip()
                try:
                    raw_speed = body.get("speed", state.voice_tts_speed)
                    speed = max(0.5, min(2.0, float(raw_speed)))
                except (TypeError, ValueError):
                    speed = state.voice_tts_speed
                eng, err = state.get_voice_engine()
                if eng is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": f"Voice engine unavailable: {err}"})
                    return
                try:
                    wav_bytes, used_backend = eng.synthesize_wav(text, backend=backend, voice=voice, speed=speed)
                except (ValueError, RuntimeError, ImportError) as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": f"TTS failed: {exc}"})
                    return
                if not wav_bytes:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "TTS returned empty audio."})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-TTS-Backend", str(used_backend))
                self._send_security_headers(include_csp=False)
                self.end_headers()
                self.wfile.write(wav_bytes)
                return

            if path == "/api/models/install":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                ok, msg = state.start_model_install(
                    quant=body.get("quant"),
                    url=body.get("url"),
                    filename=body.get("filename"),
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                return

            if path == "/api/models/cancel":
                with state.download_lock:
                    if state.download_state.get("active"):
                        state.download_state["status"] = "pausing"
                        state._bump_models_version()
                state.download_cancel.set()
                for _ in range(15):
                    with state.download_lock:
                        if not state.download_state["active"]:
                            break
                    time.sleep(0.1)
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/models/resume":
                with state.download_lock:
                    url = state.download_state.get("url")
                    fname = state.download_state.get("filename")
                    qid = state.download_state.get("id")
                ok, msg = state.start_model_install(
                    quant=qid if qid and qid != "custom" else None,
                    url=url,
                    filename=fname,
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                return

            if path == "/api/models/delete_part":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                ok, msg = state.delete_model_part(str(body.get("filename", "")))
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, {"ok": ok, "message": msg})
                return

            if path == "/api/models/delete":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                ok, msg = state.delete_installed_model(str(body.get("path", "")))
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                return

            if path == "/api/voice/cancel":
                self._send_json(HTTPStatus.OK, state.cancel_voice_tts())
                return

            if path == "/api/voice/unload":
                self._send_json(HTTPStatus.OK, state.unload_voice_whisper())
                return

            if path == "/api/client_error":
                body = self._read_json_body() or {}
                err_msg = (
                    f"[UI Error] {body.get('msg', 'Unknown')} "
                    f"(line={body.get('line')}, col={body.get('col')})"
                )
                print(err_msg)
                studio_logger.error(err_msg)
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/models/switch":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                target_path = str(body.get("path", "")).strip()
                if not target_path:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Model path is required"})
                    return
                if not _is_ollama_target(target_path):
                    target_p = Path(target_path)
                    ok_target, _, target_err = _validate_switch_target(target_p)
                    if not ok_target:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": target_err})
                        return
                if state.status == "generating" or state.status == "loading":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Engine is busy."})
                    return
                done_ev = threading.Event()
                result_box: Dict[str, Any] = {}
                state._work_queue.put(("switch_model", target_path, done_ev, result_box))
                done_ev.wait()
                if result_box.get("ok"):
                    self._send_json(HTTPStatus.OK, {"ok": True, "model_name": state.model_name})
                else:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": result_box.get("error", "Switch failed")})
                return

            if path == "/api/chats/load":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Stop generation before switching chats."})
                    return
                chat_id = str(body.get("id", "")).strip()
                chat = state.load_chat(chat_id)
                if chat is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "chat": chat, "active_chat_id": state.active_chat_id})
                return

            if path == "/api/attachments":
                body = self._read_json_body(max_bytes=MAX_UPLOAD_BODY_BYTES)
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                raw_fname = str(body.get("filename", "")).strip()
                ext = Path(raw_fname).suffix.lower()
                if ext not in ALLOWED_ATTACHMENT_EXTS:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"Unsupported image extension '{ext or '(none)'}'. Allowed: png, jpg, jpeg, gif, webp, bmp."},
                    )
                    return
                b64 = str(body.get("data", "")).strip()
                if not b64:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No image data provided"})
                    return
                if b64.lower().startswith("data:") and "," in b64:
                    data_hdr, b64 = b64.split(",", 1)
                    if "svg" in data_hdr.lower():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "SVG uploads are not allowed."})
                        return
                b64_compact = "".join(b64.split())
                if len(b64_compact) > (MAX_ATTACHMENT_BYTES * 4) // 3 + 16:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Attachment exceeds 10 MB limit."})
                    return
                try:
                    raw_bytes = base64.b64decode(b64_compact, validate=True)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid base64 image data: {exc}"})
                    return
                if not raw_bytes or len(raw_bytes) > MAX_ATTACHMENT_BYTES:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Attachment must be between 1 byte and 10 MB."})
                    return
                if b"<svg" in raw_bytes[:512].lower():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "SVG content is not allowed."})
                    return
                ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
                att_id = f"{uuid.uuid4().hex}{ext}"
                dest = (ATTACHMENTS_DIR / att_id).resolve()
                if dest.parent != ATTACHMENTS_DIR.resolve():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid attachment destination."})
                    return
                dest.write_bytes(raw_bytes)
                self._send_json(HTTPStatus.OK, {
                    "ok": True,
                    "id": att_id,
                    "url": f"/api/attachments/{att_id}",
                    "mime": ALLOWED_ATTACHMENT_EXTS[ext],
                    "size": len(raw_bytes),
                })
                return

            if path == "/api/chats/rename":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                chat_id = str(body.get("id", "")).strip()
                title = str(body.get("title", "")).strip()
                if not title:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Title cannot be empty"})
                    return
                if not chat_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Chat id is required"})
                    return
                try:
                    res = state.rename_chat(chat_id, title)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if res is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/chats/rewind":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Stop generation before rewinding a chat."})
                    return
                chat_id = str(body.get("id", "")).strip()
                if not chat_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Chat id is required"})
                    return
                try:
                    keep_messages = int(body.get("keep_messages"))
                except (TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "keep_messages must be an integer"})
                    return
                if keep_messages < 0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "keep_messages must be >= 0"})
                    return
                chat = state.rewind_chat(chat_id, keep_messages)
                if chat is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "chat": chat, "active_chat_id": state.active_chat_id})
                return

            if path == "/api/chats/delete":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Stop generation before deleting a chat."})
                    return
                chat_id = str(body.get("id", "")).strip()
                self._send_json(HTTPStatus.OK, state.delete_chat(chat_id))
                return

            if path == "/api/chat":
                self._handle_chat()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def _handle_chat(self):
            body = self._read_json_body()
            if body is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            prompt = str(body.get("prompt", "")).strip()
            if not prompt:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Prompt cannot be empty"})
                return

            display_text = str(body.get("display_text", prompt))
            raw_atts = body.get("attachments_meta")
            attachments_meta = raw_atts if isinstance(raw_atts, list) else []
            request_id = str(body.get("request_id") or uuid.uuid4().hex[:10])

            try:
                max_tokens = max(1, min(4096, int(body.get("max_tokens", 300))))
            except (TypeError, ValueError):
                max_tokens = 300

            try:
                temperature = max(0.0, min(2.0, float(body.get("temperature", 0.7))))
            except (TypeError, ValueError):
                temperature = 0.7

            engine_ready = (
                (state.backend == "ollama" and bool(state.ollama_model))
                or (state.backend == "llamacpp" and state._llamacpp_proc is not None and state._llamacpp_proc.poll() is None)
                or (state.model is not None and state.planner is not None)
            )
            if state.status == "loading" or not engine_ready:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Model is still loading. Please wait a moment."})
                return
            if state.status == "error":
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": state.error_msg or "Model failed to load."})
                return

            if not state.gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.CONFLICT, {"error": "Engine is already generating a response."})
                return

            self.close_connection = True
            state.stop_event.clear()
            state.status = "generating"
            state._bump_status_version()

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            evt_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
            state._work_queue.put(("chat", prompt, display_text, attachments_meta, max_tokens, temperature, request_id, evt_q))

            while True:
                evt = evt_q.get()
                if evt is None:
                    break
                if not self._send_sse(evt):
                    state.stop_event.set()
                    break

    return WebUIHandler


class ReuseThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True





ROOT_DIR = Path(__file__).resolve().parent
APP_PROFILE_DIR = ROOT_DIR / ".app_profile"


def find_free_port(preferred: int = 7860, host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, preferred))
            return preferred
        except OSError:
            s.bind((host, 0))
            return s.getsockname()[1]


def find_app_browser() -> Optional[str]:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    for name in ("msedge", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return None


def main():
    parser = argparse.ArgumentParser(description="Launch Local MoE Studio as a Desktop App")
    parser.add_argument("--gguf", type=str, default=str(find_30b_gguf()), help="Path to Qwen3-30B-A3B GGUF file")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=7860, help="Preferred HTTP port")
    parser.add_argument("--hot-experts", type=int, default=None, help="Optional upper cap on Active VRAM experts")
    parser.add_argument("--warm-experts", type=int, default=None, help="Optional upper cap on Warm RAM experts")
    parser.add_argument("--preload", action="store_true", help="Pre-warm experts at startup instead of on-demand")
    parser.add_argument("--memory-file", type=str, default="user_memory.json", help="Long-term memory JSON path")
    parser.add_argument("--profile-file", type=str, default="expert_profiles.json", help="Learned MoE expert profile path")
    parser.add_argument("--width", type=int, default=1280, help="App window width")
    parser.add_argument("--height", type=int, default=840, help="App window height")
    args = parser.parse_args()

    port = find_free_port(args.port, args.host)
    state = EngineState(args)
    server = ReuseThreadingHTTPServer((args.host, port), make_handler(state))
    url = f"http://{args.host}:{port}"

    print("=" * 76)
    print(" LOCAL MoE STUDIO — DESKTOP APP MODE")
    print("=" * 76)
    print(f"[App] URL:   {url}")
    print(f"[App] Model: {state.gguf_path}")

    srv_thread = threading.Thread(target=server.serve_forever, name="http-server", daemon=True)
    srv_thread.start()
    state.start_loader()

    browser_exe = find_app_browser()
    proc: Optional[subprocess.Popen] = None

    try:
        if browser_exe:
            APP_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            cmd = [
                browser_exe,
                f"--app={url}",
                f"--user-data-dir={APP_PROFILE_DIR}",
                f"--window-size={args.width},{args.height}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-features=Translate",
            ]
            print(f"[App] Launching desktop window via {Path(browser_exe).name}...")
            proc = subprocess.Popen(cmd)
            proc.wait()
            print("[App] Window closed. Shutting down engine...")
        else:
            print("[App] Edge/Chrome not found; opening default browser instead (Ctrl+C to exit).")
            webbrowser.open(url)
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[App] Interrupted. Shutting down...")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
        server.shutdown()
        server.server_close()
        state.close()


if __name__ == "__main__":
    main()
