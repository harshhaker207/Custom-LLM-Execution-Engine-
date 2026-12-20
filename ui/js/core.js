// Core shared utilities, ETag-aware fetch, reactive state, error reporting, and focus trap.

export const $ = (id) => document.getElementById(id);

export const state = {
  engineStatus: "loading",
  isGenerating: false,
  activeChatId: null,
  activeRequestId: null,
  supportsVision: false,
  visionModels: [],
  installedModelsCount: null, // null until /api/models responds
  modelName: "Qwen3-30B-A3B",
  uiPrefs: {
    showPlanner: false,
    showTelemetry: false,
  },
  currentPreset: "balanced",
};

const etagCache = new Map();
let lastAnnouncedPhase = "";

export function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function toast(message, opts = {}) {
  const stack = $("toastStack");
  if (!stack) return () => {};
  const { type = "info", actionLabel = null, onAction = null, durationMs = 4200 } = opts;
  const el = document.createElement("div");
  el.className = `toast ${type === "error" ? "error" : type === "warn" ? "warn" : ""}`;
  const msgSpan = document.createElement("span");
  msgSpan.textContent = message;
  el.appendChild(msgSpan);
  let timer = null;
  const dismiss = () => {
    if (timer) clearTimeout(timer);
    if (el.parentNode) el.remove();
  };
  if (actionLabel && typeof onAction === "function") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "toast-action";
    btn.textContent = actionLabel;
    btn.addEventListener("click", () => {
      dismiss();
      onAction();
    });
    el.appendChild(btn);
  }
  stack.appendChild(el);
  timer = setTimeout(dismiss, durationMs);
  return dismiss;
}

export function reportClientError(msg, line = 0, col = 0) {
  try {
    fetch("/api/client_error", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ msg: String(msg || "Unknown UI error"), line, col }),
    }).catch(() => {});
  } catch {
    // Ignore reporting failures
  }
}

export function installGlobalErrorHandlers() {
  window.addEventListener("error", (ev) => {
    const msg = ev.message || "Unexpected UI error";
    reportClientError(msg, ev.lineno || 0, ev.colno || 0);
    toast(`UI error: ${msg}`, { type: "error", durationMs: 6000 });
  });

  window.addEventListener("unhandledrejection", (ev) => {
    const reason = ev.reason ? (ev.reason.message || String(ev.reason)) : "Unhandled promise error";
    reportClientError(`UnhandledRejection: ${reason}`);
    toast(`UI error: ${reason}`, { type: "error", durationMs: 6000 });
  });
}

export async function copyTextWithFallback(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback
    }
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

export async function apiFetch(url, opts = {}) {
  const { etagKey = null, headers = {}, ...rest } = opts;
  const reqHeaders = new Headers(headers);
  if (etagKey && etagCache.has(etagKey)) {
    const cached = etagCache.get(etagKey);
    if (cached && cached.etag) {
      reqHeaders.set("If-None-Match", cached.etag);
    }
  }
  const res = await fetch(url, {
    cache: "no-store",
    ...rest,
    headers: reqHeaders,
  });
  if (res.status === 304 && etagKey && etagCache.has(etagKey)) {
    const cached = etagCache.get(etagKey);
    return {
      ok: true,
      status: 304,
      notModified: true,
      etag: cached.etag,
      data: cached.data,
    };
  }
  const etag = res.headers.get("ETag");
  let data = null;
  const contentType = res.headers.get("Content-Type") || "";
  if (contentType.includes("application/json")) {
    data = await res.json().catch(() => null);
  }
  if (res.ok && etagKey && etag && data !== null) {
    etagCache.set(etagKey, { etag, data });
  }
  return {
    ok: res.ok,
    status: res.status,
    notModified: false,
    etag,
    data,
    res,
  };
}

export async function saveUiPrefsPartial(partial) {
  try {
    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(partial),
    });
  } catch {
    // Ignore transient preference sync failure
  }
}

export function isSvgFile(filename = "", mime = "") {
  const lowName = String(filename || "").toLowerCase().trim();
  const lowMime = String(mime || "").toLowerCase().trim();
  return lowName.endsWith(".svg") || lowName.endsWith(".svgz") || lowMime.includes("svg");
}

export function isSafeImageSrc(src) {
  if (!src || typeof src !== "string") return false;
  const trimmed = src.trim();
  const low = trimmed.toLowerCase();
  if (low.startsWith("data:image/svg")) return false;
  const basePath = low.split(/[?#]/)[0];
  if (basePath.endsWith(".svg") || basePath.endsWith(".svgz")) return false;
  if (trimmed.startsWith("/api/attachments/")) return true;
  if (/^data:image\/(png|jpe?g|gif|webp|bmp);base64,/i.test(trimmed)) return true;
  if (/^https?:\/\//i.test(trimmed)) return true;
  return false;
}

export function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export function formatElapsed(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

// Updates the dedicated aria-live="polite" region ONLY on phase transitions (never per token).
export function announcePhase(text) {
  const next = String(text || "").trim();
  if (!next || next === lastAnnouncedPhase) return;
  lastAnnouncedPhase = next;
  const el = $("phaseAnnouncer");
  if (el) el.textContent = next;
}

export function resetPhaseAnnouncement() {
  lastAnnouncedPhase = "";
  const el = $("phaseAnnouncer");
  if (el) el.textContent = "";
}

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  "summary",
  "[tabindex]:not([tabindex=\"-1\"])",
].join(", ");

export function createFocusTrap(modalEl) {
  let opener = null;
  let active = false;

  function getFocusable() {
    if (!modalEl) return [];
    return Array.from(modalEl.querySelectorAll(FOCUSABLE_SELECTOR)).filter((el) => {
      if (el.hidden) return false;
      const rect = el.getBoundingClientRect();
      return rect.width > 0 || rect.height > 0;
    });
  }

  function onKeyDown(e) {
    if (!active || e.key !== "Tab") return;
    const items = getFocusable();
    if (items.length === 0) {
      e.preventDefault();
      return;
    }
    const first = items[0];
    const last = items[items.length - 1];
    const current = document.activeElement;
    if (e.shiftKey) {
      if (current === first || !modalEl.contains(current)) {
        e.preventDefault();
        last.focus();
      }
    } else if (current === last || !modalEl.contains(current)) {
      e.preventDefault();
      first.focus();
    }
  }

  return {
    activate(triggerEl = null) {
      if (active) return;
      opener = triggerEl || document.activeElement;
      active = true;
      document.addEventListener("keydown", onKeyDown);
      requestAnimationFrame(() => {
        const items = getFocusable();
        if (items.length > 0) items[0].focus();
      });
    },
    deactivate() {
      if (!active) return;
      active = false;
      document.removeEventListener("keydown", onKeyDown);
      if (opener && typeof opener.focus === "function" && document.contains(opener)) {
        requestAnimationFrame(() => opener.focus());
      }
      opener = null;
    },
  };
}
