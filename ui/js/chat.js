// Chat rendering, streaming SSE, attachments (externalized upload + SVG guard), drafts, and first-run state.

import {
  $,
  state,
  escapeHtml,
  toast,
  copyTextWithFallback,
  arrayBufferToBase64,
  formatElapsed,
  isSvgFile,
  isSafeImageSrc,
  announcePhase,
  resetPhaseAnnouncement,
} from "./core.js";
import { renderMarkdown } from "./markdown.js";

const IGNORED_DIRS = new Set([
  ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next", ".mypy_cache",
]);
const IMAGE_EXTS = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp"]);
const BINARY_EXTS = new Set([
  "ico", "zip", "gz", "tar", "7z", "rar",
  "exe", "dll", "so", "dylib", "lib", "obj", "bin", "gguf", "safetensors", "pt", "pth", "onnx",
  "mp3", "mp4", "wav", "avi", "mov", "ttf", "woff", "woff2", "pyc",
]);
const MAX_ATTACH_CHARS = 20000;
const MAX_CONTEXT_TOKENS = 3500;
const TRIM_TARGET_TOKENS = 3400;

const CODE_EXT_MAP = {
  python: "py", py: "py",
  javascript: "js", js: "js", mjs: "mjs", cjs: "cjs",
  typescript: "ts", ts: "ts", tsx: "tsx", jsx: "jsx",
  cpp: "cpp", "c++": "cpp", cc: "cpp", cxx: "cpp",
  c: "c", h: "h", hpp: "hpp",
  csharp: "cs", cs: "cs",
  rust: "rs", rs: "rs",
  go: "go", golang: "go",
  java: "java", kotlin: "kt", swift: "swift",
  html: "html", css: "css", scss: "scss",
  json: "json", yaml: "yaml", yml: "yaml", toml: "toml", xml: "xml",
  sql: "sql",
  bash: "sh", sh: "sh", shell: "sh", zsh: "sh",
  powershell: "ps1", ps1: "ps1",
  markdown: "md", md: "md",
  text: "txt", txt: "txt",
};

const draftsByChat = new Map();
let pendingAttachments = [];
let chatLoadAbort = null;
let lastSentPrompt = "";
let dictateRecorder = null;
let dictateStream = null;
let dictateChunks = [];
let activeReadAloudAudio = null;
let activeReadAloudUrl = null;
let activeReadAloudBtn = null;
let callbacks = {
  fetchStatus: () => {},
  fetchMemory: () => {},
  fetchChats: () => {},
  onOpenRecommendedModels: () => {},
  onVoiceToken: null,
  onVoiceDone: null,
  onVoiceError: null,
};

export function getLastSentPrompt() {
  return lastSentPrompt;
}

function approxTokens(text) {
  return Math.ceil(String(text || "").length / 4);
}

function getSmartCodeExt(lang) {
  const key = String(lang || "text").trim().toLowerCase();
  return CODE_EXT_MAP[key] || (key.replace(/[^a-z0-9]/g, "").slice(0, 8) || "txt");
}

function stopActiveReadAloud() {
  if (activeReadAloudAudio) {
    try {
      activeReadAloudAudio.pause();
      activeReadAloudAudio.src = "";
    } catch {
      // ignore
    }
    activeReadAloudAudio = null;
  }
  if (activeReadAloudUrl) {
    try { URL.revokeObjectURL(activeReadAloudUrl); } catch { /* ignore */ }
    activeReadAloudUrl = null;
  }
  if (typeof window !== "undefined" && window.speechSynthesis) {
    try { window.speechSynthesis.cancel(); } catch { /* ignore */ }
  }
  if (activeReadAloudBtn) {
    activeReadAloudBtn.textContent = "Read Aloud";
    activeReadAloudBtn.classList.remove("active");
    activeReadAloudBtn = null;
  }
}

function fallbackWebSpeech(text, btn) {
  if (typeof window === "undefined" || !window.speechSynthesis) {
    toast("Speech playback is not available in this browser.", { type: "warn" });
    return false;
  }
  try {
    const clean = String(text || "").replace(/```[\s\S]*?```/g, " code block ").replace(/[*_`#>~]+/g, "").trim();
    if (!clean) return false;
    const utter = new SpeechSynthesisUtterance(clean);
    const speed = Number($("voiceTtsSpeed")?.value || 1.0);
    utter.rate = Math.max(0.5, Math.min(2.0, speed));
    utter.onend = () => {
      if (activeReadAloudBtn === btn) stopActiveReadAloud();
    };
    utter.onerror = () => {
      if (activeReadAloudBtn === btn) stopActiveReadAloud();
    };
    activeReadAloudBtn = btn;
    btn.textContent = "Stop";
    btn.classList.add("active");
    window.speechSynthesis.speak(utter);
    return true;
  } catch {
    return false;
  }
}

async function toggleReadAloud(text, btn) {
  if (activeReadAloudBtn === btn) {
    stopActiveReadAloud();
    return;
  }
  stopActiveReadAloud();
  const cleanText = String(text || "").trim();
  if (!cleanText) return;
  const backend = $("voiceTtsBackend")?.value || "auto";
  if (backend === "browser") {
    fallbackWebSpeech(cleanText, btn);
    return;
  }
  btn.textContent = "Loading…";
  btn.classList.add("active");
  activeReadAloudBtn = btn;
  try {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: cleanText,
        backend,
        voice: $("voiceTtsVoice")?.value || "",
        speed: Number($("voiceTtsSpeed")?.value || 1.0),
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    if (activeReadAloudBtn !== btn) return; // cancelled while loading
    const blob = await res.blob();
    if (activeReadAloudBtn !== btn) return;
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    activeReadAloudUrl = url;
    activeReadAloudAudio = audio;
    btn.textContent = "Stop";
    audio.onended = () => {
      if (activeReadAloudBtn === btn) stopActiveReadAloud();
    };
    audio.onerror = () => {
      if (activeReadAloudBtn === btn) stopActiveReadAloud();
    };
    await audio.play();
  } catch {
    if (activeReadAloudBtn !== btn) return;
    stopActiveReadAloud();
    fallbackWebSpeech(cleanText, btn);
  }
}

export function closeExportMenu() {
  const menu = $("exportChatMenu");
  const btn = $("exportChatBtn");
  if (menu) menu.classList.remove("open");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function updateContextBudgetBar() {
  const bar = $("contextBudgetBar");
  const txt = $("contextBudgetText");
  if (!bar || !txt) return;
  const promptInput = $("promptInput");
  const promptToks = approxTokens(promptInput ? promptInput.value : "");
  const attachToks = pendingAttachments.reduce((acc, a) => {
    if (a.kind === "image") return acc;
    return acc + approxTokens(a.text || "");
  }, 0);
  const totalToks = promptToks + attachToks;
  if (totalToks > MAX_CONTEXT_TOKENS) {
    txt.textContent = `Context budget: ~${totalToks.toLocaleString()} / ${MAX_CONTEXT_TOKENS.toLocaleString()} tok (exceeds limit)`;
    bar.classList.add("show");
  } else {
    bar.classList.remove("show");
  }
}

function trimDraftToFit() {
  const promptInput = $("promptInput");
  const maxChars = TRIM_TARGET_TOKENS * 4;
  let promptText = promptInput ? promptInput.value : "";
  const textAtts = pendingAttachments.filter((a) => a.kind !== "image");
  let attachChars = textAtts.reduce((acc, a) => acc + (a.text || "").length, 0);
  let excess = promptText.length + attachChars - maxChars;
  if (excess <= 0) {
    updateContextBudgetBar();
    return;
  }
  // Trim largest text attachments first
  const sorted = textAtts.slice().sort((a, b) => (b.text || "").length - (a.text || "").length);
  for (const att of sorted) {
    if (excess <= 0) break;
    const len = (att.text || "").length;
    const cut = Math.min(len, excess);
    att.text = (att.text || "").slice(0, len - cut);
    att.truncated = true;
    excess -= cut;
  }
  if (excess > 0 && promptInput) {
    promptInput.value = promptText.slice(0, Math.max(0, promptText.length - excess));
    autoResizeComposer();
  }
  renderAttachStrip();
  toast("Trimmed prompt/attachments to fit within ~3,500 tokens.");
}

function renderMemorySavedChip(memChip, facts) {
  const list = Array.isArray(facts) ? facts.filter(Boolean) : [];
  if (!memChip || list.length === 0) return;
  memChip.style.display = "inline-flex";
  memChip.innerHTML = "";
  const label = document.createElement("span");
  label.textContent = `Saved to memory: ${list.join("; ")}`;
  memChip.appendChild(label);
  const undoBtn = document.createElement("button");
  undoBtn.type = "button";
  undoBtn.className = "mem-undo-btn";
  undoBtn.textContent = "Undo";
  undoBtn.title = "Remove this saved memory";
  undoBtn.addEventListener("click", async () => {
    undoBtn.disabled = true;
    undoBtn.textContent = "Removing…";
    let okCount = 0;
    for (const fact of list) {
      try {
        const res = await fetch("/api/memory/forget", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target: fact }),
        });
        if (res.ok) okCount++;
      } catch {
        // continue
      }
    }
    if (okCount > 0) {
      label.textContent = "Removed from memory";
      undoBtn.remove();
      toast("Memory undone.");
      callbacks.fetchMemory();
      callbacks.fetchStatus();
    } else {
      undoBtn.disabled = false;
      undoBtn.textContent = "Undo";
      toast("Could not undo saved memory.", { type: "error" });
    }
  });
  memChip.appendChild(undoBtn);
}

async function rewindChatAndRemoveDOM(rowEl, keepMessages) {
  if (state.activeChatId && typeof keepMessages === "number" && keepMessages >= 0) {
    try {
      const res = await fetch("/api/chats/rewind", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: state.activeChatId, keep_messages: keepMessages }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        toast(err.error || "Could not rewind chat.", { type: "error" });
        return false;
      }
    } catch {
      toast("Could not rewind chat.", { type: "error" });
      return false;
    }
  }
  if (rowEl && rowEl.parentNode) {
    let cur = rowEl;
    while (cur) {
      const next = cur.nextSibling;
      cur.remove();
      cur = next;
    }
  }
  callbacks.fetchChats();
  callbacks.fetchStatus();
  return true;
}

function populateTurnActions(turn, opts = {}) {
  const {
    text = "",
    stopped = false,
    userText = "",
    attached = [],
    prompt = "",
    userMsgIndex = null,
    userRowEl = null,
  } = opts;
  const slot = turn.actionsSlot;
  if (!slot) return;
  slot.innerHTML = "";

  if (stopped) {
    const contBtn = document.createElement("button");
    contBtn.type = "button";
    contBtn.className = "action-pill-btn primary";
    contBtn.textContent = "Continue";
    contBtn.addEventListener("click", () => {
      if (state.isGenerating || state.engineStatus !== "ready") return;
      sendPrompt({
        userText: "Continue from where you stopped.",
        attached: [],
        prompt: "Please continue directly from where you stopped.",
      });
    });
    slot.appendChild(contBtn);
  }

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "turn-act-btn";
  copyBtn.textContent = "Copy";
  copyBtn.title = "Copy response";
  copyBtn.addEventListener("click", async () => {
    const ok = await copyTextWithFallback(text || "");
    copyBtn.textContent = ok ? "Copied!" : "Failed";
    setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
  });
  slot.appendChild(copyBtn);

  const readBtn = document.createElement("button");
  readBtn.type = "button";
  readBtn.className = "turn-act-btn";
  readBtn.textContent = "Read Aloud";
  readBtn.title = "Speak response aloud";
  readBtn.addEventListener("click", () => {
    toggleReadAloud(text || "", readBtn);
  });
  slot.appendChild(readBtn);

  if (userText || (attached && attached.length > 0)) {
    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "turn-act-btn";
    regenBtn.textContent = "Regenerate";
    regenBtn.title = "Rewind and regenerate this reply";
    regenBtn.addEventListener("click", async () => {
      if (state.isGenerating || state.engineStatus !== "ready") return;
      stopActiveReadAloud();
      const targetRow = userRowEl || turn.wrap.previousElementSibling;
      const keepIdx = typeof userMsgIndex === "number"
        ? userMsgIndex
        : (targetRow?.hasAttribute("data-msg-index") ? Number(targetRow.getAttribute("data-msg-index")) : null);
      if (keepIdx !== null && !Number.isNaN(keepIdx)) {
        const ok = await rewindChatAndRemoveDOM(targetRow, keepIdx);
        if (!ok) return;
      }
      sendPrompt({
        userText,
        attached: attached.slice(),
        prompt: prompt || userText,
      });
    });
    slot.appendChild(regenBtn);
  }
}

export function configureChatCallbacks(cbs) {
  callbacks = { ...callbacks, ...cbs };
}

export function getDraftKey() {
  return state.activeChatId || "__new__";
}

export function saveCurrentDraft() {
  const promptInput = $("promptInput");
  if (!promptInput) return;
  draftsByChat.set(getDraftKey(), {
    text: promptInput.value,
    attachments: pendingAttachments.slice(),
  });
}

export function deleteDraftForChat(id) {
  if (id) draftsByChat.delete(id);
}

export function autoResizeComposer() {
  const promptInput = $("promptInput");
  if (!promptInput) return;
  promptInput.style.height = "auto";
  promptInput.style.height = `${Math.min(promptInput.scrollHeight, 180)}px`;
}

export function restoreDraftForCurrentChat() {
  const promptInput = $("promptInput");
  if (!promptInput) return;
  const saved = draftsByChat.get(getDraftKey());
  if (saved) {
    promptInput.value = saved.text || "";
    pendingAttachments = (saved.attachments || []).slice();
  } else {
    promptInput.value = "";
    pendingAttachments = [];
  }
  autoResizeComposer();
  renderAttachStrip();
}

export function updateWelcomeState(installedCount) {
  const firstRunCard = $("firstRunCard");
  const starterGrid = $("starterGrid");
  const welcomeHeading = $("welcomeHeading");
  const welcomeSub = $("welcomeSub");
  if (!firstRunCard || !starterGrid) return;

  if (installedCount === 0) {
    firstRunCard.classList.add("show");
    starterGrid.style.display = "none";
    if (welcomeHeading) welcomeHeading.textContent = "Welcome to Local MoE Studio";
    if (welcomeSub) {
      welcomeSub.textContent = "No model is installed yet. Download a laptop-sized GGUF model to run completely offline.";
    }
  } else {
    firstRunCard.classList.remove("show");
    starterGrid.style.display = "";
    if (welcomeHeading) welcomeHeading.textContent = "What can I help you build?";
    if (welcomeSub) {
      welcomeSub.textContent = "Running locally on your 3-Tier MoE Engine (Hot VRAM \u2194 Warm RAM \u2194 Cold SSD) with persistent memory and CPU expert planning.";
    }
  }
}

export function closeAttachMenu() {
  const attachMenu = $("attachMenu");
  const attachBtn = $("attachBtn");
  if (attachMenu) attachMenu.classList.remove("open");
  if (attachBtn) attachBtn.setAttribute("aria-expanded", "false");
}

export function closeLightbox() {
  const imageLightbox = $("imageLightbox");
  const lightboxImg = $("lightboxImg");
  if (imageLightbox) imageLightbox.classList.remove("open");
  if (lightboxImg) lightboxImg.src = "";
}

function isSecretFile(name) {
  const low = (name || "").toLowerCase();
  if (low === ".env" || low.startsWith(".env.")) return true;
  if (low === "credentials.json" || low === "id_rsa" || low.startsWith("id_rsa.")) return true;
  if (low === "id_ed25519" || low.startsWith("id_ed25519.")) return true;
  return /\.(pem|key|pfx|p12)$/i.test(low);
}

function isSkippedPath(relPath) {
  const parts = relPath.split(/[\\/]/);
  for (const p of parts.slice(0, -1)) {
    if (IGNORED_DIRS.has(p) || p === ".ssh") return true;
  }
  const base = parts[parts.length - 1] || "";
  if (isSecretFile(base)) return true;
  const ext = (base.split(".").pop() || "").toLowerCase();
  return BINARY_EXTS.has(ext) && base.includes(".");
}

async function readTextSafe(file) {
  try {
    const buf = await file.slice(0, 12000).arrayBuffer();
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < bytes.length; i++) {
      if (bytes[i] === 0) return null;
    }
    return new TextDecoder("utf-8", { fatal: false }).decode(bytes);
  } catch {
    return null;
  }
}

function getAttachBadge(att) {
  if (att.kind === "folder") return { label: "DIR", cls: "folder" };
  if (att.kind === "pdf") return { label: "PDF", cls: "pdf" };
  const ext = ((att.name || "").split(".").pop() || "TXT").toUpperCase().slice(0, 4);
  const codeExts = new Set(["PY", "JS", "TS", "TSX", "JSX", "C", "CPP", "H", "RS", "GO", "JAVA", "SQL", "SH", "PS1", "HTML", "CSS", "SVG"]);
  const cls = codeExts.has(ext) ? "code" : "text";
  return { label: ext || "FILE", cls };
}

function getAttachmentImageSrc(att) {
  if (!att) return "";
  if (att.url && isSafeImageSrc(att.url)) return att.url;
  if (att.dataUrl && isSafeImageSrc(att.dataUrl)) return att.dataUrl;
  return "";
}

export function updateVisionWarnBar() {
  const visionWarnBar = $("visionWarnBar");
  const visionWarnText = $("visionWarnText");
  const visionWarnSwitchBtn = $("visionWarnSwitchBtn");
  const modelNameBadge = $("modelNameBadge");
  if (!visionWarnBar || !visionWarnText) return;
  const hasImage = pendingAttachments.some((a) => a.kind === "image");
  if (hasImage && !state.supportsVision) {
    const modelName = modelNameBadge ? modelNameBadge.textContent : state.modelName;
    const bestVision = (state.visionModels || [])[0] || null;
    if (bestVision && visionWarnSwitchBtn) {
      visionWarnText.textContent = `${modelName} is text-only. Switch to ${bestVision.name} to analyze this photo.`;
      visionWarnSwitchBtn.textContent = `Switch to ${bestVision.name}`;
      visionWarnSwitchBtn.style.display = "inline-flex";
    } else {
      visionWarnText.textContent = `${modelName} is text-only and cannot see photos. Load a vision model to analyze images.`;
      if (visionWarnSwitchBtn) visionWarnSwitchBtn.style.display = "none";
    }
    visionWarnBar.classList.add("show");
  } else {
    visionWarnBar.classList.remove("show");
    if (visionWarnSwitchBtn) visionWarnSwitchBtn.style.display = "none";
  }
}

export function renderAttachStrip() {
  const attachStrip = $("attachStrip");
  if (!attachStrip) return;
  updateVisionWarnBar();
  if (pendingAttachments.length === 0) {
    attachStrip.innerHTML = "";
    attachStrip.classList.remove("has-items");
    updateContextBudgetBar();
    return;
  }
  attachStrip.classList.add("has-items");
  attachStrip.innerHTML = pendingAttachments.map((att, idx) => {
    if (att.kind === "image") {
      const src = getAttachmentImageSrc(att);
      if (!src) {
        return `
          <span class="attach-chip" title="${escapeHtml(att.name)}">
            <span class="attach-type-badge">IMG</span>
            <span class="attach-chip-name">${escapeHtml(att.name)}</span>
            <button class="attach-chip-remove" type="button" data-remove-att="${idx}" title="Remove">&times;</button>
          </span>
        `;
      }
      return `
        <span class="attach-thumb-card" title="${escapeHtml(att.name)} (click for full photo)">
          <img class="attach-thumb-img" src="${escapeHtml(src)}" alt="${escapeHtml(att.name)}" loading="lazy" data-lightbox-src="${escapeHtml(src)}" />
          <button class="attach-chip-remove" type="button" data-remove-att="${idx}" title="Remove">&times;</button>
        </span>
      `;
    }
    const badge = getAttachBadge(att);
    const tokCount = approxTokens(att.text || "");
    const tokBadge = tokCount > 0 ? `<span class="att-tok-badge">~${tokCount.toLocaleString()} tok</span>` : "";
    return `
      <span class="attach-chip" title="${escapeHtml(att.path || att.name)}">
        <span class="attach-type-badge ${badge.cls}">${escapeHtml(badge.label)}</span>
        <span class="attach-chip-name">${escapeHtml(att.name)}</span>
        ${tokBadge}
        <button class="attach-chip-remove" type="button" data-remove-att="${idx}" title="Remove">&times;</button>
      </span>
    `;
  }).join("");
  updateContextBudgetBar();
}

function readFileAsDataUrl(file) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => resolve("");
    reader.readAsDataURL(file);
  });
}

async function attachImageFile(f) {
  const filename = f.name || "pasted-image.png";
  // Block inline SVG rendering — treat SVG as text/code instead
  if (isSvgFile(filename, f.type)) {
    const text = await readTextSafe(f);
    if (text !== null) {
      pendingAttachments.push({
        name: filename,
        path: filename,
        kind: "file",
        text,
        fileCount: 1,
        truncated: f.size > 12000,
      });
      toast("SVG attached as text code (inline SVG previews are blocked for safety).", { type: "warn" });
    } else {
      toast("Inline SVG images are blocked for safety.", { type: "warn" });
    }
    return;
  }

  const dataUrl = await readFileAsDataUrl(f);
  if (!dataUrl || !isSafeImageSrc(dataUrl)) {
    toast(`Could not attach image: ${filename}`, { type: "warn" });
    return;
  }

  let uploadedId = null;
  let uploadedUrl = null;
  try {
    const res = await fetch("/api/attachments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename, data: dataUrl }),
    });
    const data = await res.json().catch(() => null);
    if (res.ok && data && data.ok && data.url) {
      uploadedId = data.id || null;
      uploadedUrl = data.url;
    } else {
      const reason = data?.error || `HTTP ${res.status}`;
      toast(`Saved image locally in this tab only (${reason}).`, { type: "warn", durationMs: 5000 });
    }
  } catch {
    toast("Could not upload attachment to disk — keeping preview in this tab only.", { type: "warn", durationMs: 5000 });
  }

  pendingAttachments.push({
    name: filename,
    path: filename,
    kind: "image",
    attachment_id: uploadedId,
    url: uploadedUrl,
    dataUrl: uploadedUrl ? "" : dataUrl,
    text: "",
    fileCount: 1,
  });
  if (!state.supportsVision) {
    updateVisionWarnBar();
  }
}

async function attachSingleFile(f) {
  const composerStatus = $("composerStatus");
  const lowName = (f.name || "").toLowerCase();
  const ext = lowName.split(".").pop() || "";

  // Treat .svg strictly as text/code, never as an inline <img>
  if (isSvgFile(f.name, f.type)) {
    const text = await readTextSafe(f);
    if (text === null) {
      if (composerStatus) composerStatus.textContent = `Unsupported SVG file skipped: ${f.name}`;
      return;
    }
    pendingAttachments.push({
      name: f.name,
      path: f.name,
      kind: "file",
      text,
      fileCount: 1,
      truncated: f.size > 12000,
    });
    toast("SVG attached as text code (inline SVG previews are blocked for safety).", { type: "warn" });
    return;
  }

  if ((f.type && f.type.startsWith("image/")) || IMAGE_EXTS.has(ext)) {
    await attachImageFile(f);
    return;
  }

  if (lowName.endsWith(".pdf")) {
    const prevStatus = composerStatus ? composerStatus.textContent : "";
    if (composerStatus) composerStatus.textContent = `Reading PDF: ${f.name}...`;
    try {
      const buf = await f.slice(0, 15 * 1024 * 1024).arrayBuffer();
      const res = await fetch("/api/extract_pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: f.name, data: arrayBufferToBase64(buf) }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        if (composerStatus) composerStatus.textContent = data.error || `Could not extract text from ${f.name}`;
        return;
      }
      pendingAttachments.push({
        name: f.name,
        path: f.name,
        kind: "pdf",
        text: data.text,
        pages: data.pages || 1,
        fileCount: 1,
        truncated: false,
      });
      if (composerStatus) composerStatus.textContent = prevStatus;
    } catch {
      if (composerStatus) composerStatus.textContent = `Failed to read PDF: ${f.name}`;
    }
    return;
  }

  if (isSkippedPath(f.name)) {
    if (composerStatus) composerStatus.textContent = `Unsupported or secret file skipped: ${f.name}`;
    return;
  }
  const text = await readTextSafe(f);
  if (text === null) {
    if (composerStatus) composerStatus.textContent = `Unsupported binary file skipped: ${f.name}`;
    return;
  }
  pendingAttachments.push({
    name: f.name,
    path: f.name,
    kind: "file",
    text,
    fileCount: 1,
    truncated: f.size > 12000,
  });
}

function isNearBottom() {
  const chatScroll = $("chatScroll");
  if (!chatScroll) return true;
  return (chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight) < 80;
}

export function scrollToBottom(force = false) {
  const chatScroll = $("chatScroll");
  const jumpBottomBtn = $("jumpBottomBtn");
  if (!chatScroll) return;
  if (force || isNearBottom()) {
    chatScroll.scrollTop = chatScroll.scrollHeight;
    if (jumpBottomBtn) jumpBottomBtn.classList.remove("show");
  } else if (state.isGenerating && jumpBottomBtn) {
    jumpBottomBtn.classList.add("show");
  }
}

export function setButtonMode(mode) {
  const sendBtn = $("sendBtn");
  if (!sendBtn) return;
  if (mode === "stop") {
    sendBtn.disabled = false;
    sendBtn.classList.add("stop");
    sendBtn.title = "Stop generating";
    sendBtn.setAttribute("aria-label", "Stop generating");
    sendBtn.innerHTML = `
      <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
        <rect x="6" y="6" width="12" height="12" rx="2"/>
      </svg>`;
  } else {
    sendBtn.classList.remove("stop");
    sendBtn.title = "Send message";
    sendBtn.setAttribute("aria-label", "Send message");
    sendBtn.innerHTML = `
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
        <path d="M5 12h14M12 5l7 7-7 7"/>
      </svg>`;
    sendBtn.disabled = state.engineStatus !== "ready";
  }
}

export function clearConversationDOM() {
  const chatContainer = $("chatContainer");
  const welcomeView = $("welcomeView");
  if (!chatContainer || !welcomeView) return;
  for (const ch of Array.from(chatContainer.children)) {
    if (ch !== welcomeView) ch.remove();
  }
  welcomeView.style.display = "flex";
}

function appendNoticeElement(text, beforeEl = null) {
  const chatContainer = $("chatContainer");
  if (!chatContainer) return;
  const isCompaction = /compact|summariz|trimmed|pruned|context.*window/i.test(String(text || ""));
  const el = document.createElement("div");
  if (isCompaction) {
    el.className = "notice-divider";
    el.innerHTML = `<span>${escapeHtml(text)}</span>`;
  } else {
    el.className = "notice-chip";
    el.textContent = text;
  }
  if (beforeEl) chatContainer.insertBefore(el, beforeEl);
  else chatContainer.appendChild(el);
}

export function appendUserBubble(text, attachments = [], opts = {}) {
  const chatContainer = $("chatContainer");
  const welcomeView = $("welcomeView");
  if (!chatContainer || !welcomeView) return null;
  welcomeView.style.display = "none";

  const row = document.createElement("div");
  row.className = "msg-user";
  if (typeof opts.msgIndex === "number") {
    row.setAttribute("data-msg-index", String(opts.msgIndex));
  }
  if (attachments.length > 0) {
    const attRow = document.createElement("div");
    attRow.className = "msg-user-attachments";
    attRow.innerHTML = attachments.map((a) => {
      if (a.kind === "image") {
        const src = getAttachmentImageSrc(a);
        if (src) {
          return `<span class="attach-thumb-card" title="Click for full photo"><img class="attach-thumb-img" src="${escapeHtml(src)}" alt="${escapeHtml(a.name || "image")}" loading="lazy" data-lightbox-src="${escapeHtml(src)}" /></span>`;
        }
        return `<span class="attach-chip" title="${escapeHtml(a.name || "image")}"><span class="attach-type-badge">IMG</span><span class="attach-chip-name">${escapeHtml(a.name || "image")}</span></span>`;
      }
      const badge = getAttachBadge(a);
      return `<span class="attach-chip" title="${escapeHtml(a.path || a.name)}"><span class="attach-type-badge ${badge.cls}">${escapeHtml(badge.label)}</span><span class="attach-chip-name">${escapeHtml(a.name)}</span></span>`;
    }).join("");
    row.appendChild(attRow);
  }
  if (text) {
    const bubble = document.createElement("div");
    bubble.className = "msg-user-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);

    const actions = document.createElement("div");
    actions.className = "msg-user-actions";
    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "msg-action-link";
    editBtn.textContent = "Edit & resend";
    editBtn.addEventListener("click", async () => {
      if (state.isGenerating) {
        toast("Stop generation before editing a prompt.", { type: "warn" });
        return;
      }
      const promptInput = $("promptInput");
      if (!promptInput) return;
      const keepIdx = row.hasAttribute("data-msg-index") ? Number(row.getAttribute("data-msg-index")) : null;
      if (state.activeChatId && keepIdx !== null && !Number.isNaN(keepIdx)) {
        const ok = await rewindChatAndRemoveDOM(row, keepIdx);
        if (!ok) return;
      }
      promptInput.value = text;
      autoResizeComposer();
      updateContextBudgetBar();
      promptInput.focus();
      const composerStatus = $("composerStatus");
      if (composerStatus) composerStatus.textContent = "Rewound for editing — press Enter to resend.";
    });
    actions.appendChild(editBtn);
    row.appendChild(actions);
  }
  chatContainer.appendChild(row);
  scrollToBottom();
  return row;
}

export function createAssistantTurn() {
  const chatContainer = $("chatContainer");
  const wrap = document.createElement("div");
  wrap.className = "msg-assistant";
  wrap.innerHTML = `
    <div class="assistant-avatar" aria-hidden="true">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2L12 2Z"/>
      </svg>
    </div>
    <div class="assistant-body">
      <div class="planner-banner" style="display:none;"></div>
      <div class="memory-chip" style="display:none;"></div>
      <div class="wait-phase-wrap">
        <div class="wait-phase-row">
          <div class="typing-dots"><span></span><span></span><span></span></div>
          <span class="wait-label">Preparing experts...</span>
          <span class="wait-timer">0:00</span>
        </div>
        <div class="wait-phase-note" style="display:none;">Still thinking — first token can take longer while loading experts from SSD.</div>
      </div>
      <div class="md-content"></div>
      <div class="turn-actions"></div>
      <div class="telemetry-slot"></div>
    </div>
  `;
  chatContainer.appendChild(wrap);
  scrollToBottom(true);
  return {
    wrap,
    body: wrap.querySelector(".assistant-body"),
    banner: wrap.querySelector(".planner-banner"),
    memChip: wrap.querySelector(".memory-chip"),
    waitWrap: wrap.querySelector(".wait-phase-wrap"),
    waitLabel: wrap.querySelector(".wait-label"),
    waitTimer: wrap.querySelector(".wait-timer"),
    waitNote: wrap.querySelector(".wait-phase-note"),
    md: wrap.querySelector(".md-content"),
    actionsSlot: wrap.querySelector(".turn-actions"),
    telemetrySlot: wrap.querySelector(".telemetry-slot"),
  };
}

export function renderTelemetryBox(slot, tel, planInfo, stopped) {
  const t = tel.tiers || {};
  const c = tel.cache || {};
  const branchStr = planInfo && planInfo.branch_weights
    ? Object.entries(planInfo.branch_weights).map(([k, v]) => `${k.toUpperCase()} ${Math.round(v * 100)}%`).join(" -> ")
    : (planInfo?.category || "general").toUpperCase();

  slot.innerHTML = `
    <details class="telemetry-box">
      <summary>
        <span>${stopped ? "Stopped" : "Done"} &bull; ${tel.tps} tok/s (${tel.decode_tokens} tok) &bull; Prefill ${tel.prefill_ms} ms &bull; VRAM ${tel.vram_peak_gb} GB</span>
      </summary>
      <div class="telemetry-grid">
        <div>Intent: ${escapeHtml(branchStr)}</div>
        <div>Ctx: ${tel.context_tokens} / 3500 tok</div>
        <div>Hot VRAM: ${t.hot_count ?? 0}/${t.total_experts ?? 0} (${(t.hot_vram_mb ?? 0).toFixed(0)} MB)</div>
        <div>Warm RAM: ${t.warm_count ?? 0} (${(t.warm_ram_mb ?? 0).toFixed(0)} MB)</div>
        <div>Cold SSD: ${t.cold_count ?? 0} (${(t.cold_ssd_mb ?? 0).toFixed(0)} MB)</div>
        <div>Hits H/W/C: ${c.hot_pct ?? 0}% / ${c.warm_pct ?? 0}% / ${c.cold_pct ?? 0}%</div>
        <div>CPU AVX2: ${c.cpu_avx_hits ?? 0} &bull; Prefetch: ${c.prefetch_hits ?? 0}</div>
        <div>Planner: ${planInfo ? planInfo.plan_ms : 0} ms</div>
      </div>
    </details>
  `;
}

export async function loadChatById(id) {
  const welcomeView = $("welcomeView");
  const composerStatus = $("composerStatus");
  saveCurrentDraft();
  if (chatLoadAbort) chatLoadAbort.abort();
  chatLoadAbort = new AbortController();
  let res;
  try {
    res = await fetch("/api/chats/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
      signal: chatLoadAbort.signal,
    });
  } catch (err) {
    if (err && err.name === "AbortError") return;
    toast("Could not load chat.", { type: "error" });
    return;
  }
  if (!res.ok) return;
  const data = await res.json();
  const chat = data.chat;
  if (!chat) return;
  state.activeChatId = data.active_chat_id || chat.id;
  clearConversationDOM();
  if (welcomeView) welcomeView.style.display = "none";

  const messages = chat.messages || [];
  let lastUserMeta = { text: "", attachments: [], index: null, rowEl: null };
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg.role === "user") {
      const rowEl = appendUserBubble(msg.text || "", msg.attachments || [], { msgIndex: i });
      lastUserMeta = { text: msg.text || "", attachments: msg.attachments || [], index: i, rowEl };
      if (msg.text) lastSentPrompt = msg.text;
    } else if (msg.role === "assistant") {
      const turn = createAssistantTurn();
      turn.wrap.setAttribute("data-msg-index", String(i));
      if (turn.waitWrap && turn.waitWrap.parentNode) turn.waitWrap.remove();
      if (msg.plan && state.uiPrefs.showPlanner) {
        turn.banner.style.display = "inline-flex";
        turn.banner.textContent =
          `CPU Planner: ${(msg.plan.sub_branch || msg.plan.category || "general").toUpperCase()} (${msg.plan.complexity || "low"}) · ` +
          `Staged ${msg.plan.staged_hot || 0} Hot + ${msg.plan.staged_warm || 0} Warm (${msg.plan.plan_ms || 0} ms)`;
      }
      if (msg.memory_saved && msg.memory_saved.length > 0) {
        renderMemorySavedChip(turn.memChip, msg.memory_saved);
      }
      const replyText = msg.text || (msg.stopped ? "_(Generation stopped)_" : "_(Empty response)_");
      turn.md.innerHTML = renderMarkdown(replyText);
      populateTurnActions(turn, {
        text: msg.text || "",
        stopped: !!msg.stopped,
        userText: lastUserMeta.text,
        attached: lastUserMeta.attachments,
        prompt: lastUserMeta.text,
        userMsgIndex: lastUserMeta.index,
        userRowEl: lastUserMeta.rowEl,
      });
      if (msg.telemetry && state.uiPrefs.showTelemetry) {
        renderTelemetryBox(turn.telemetrySlot, msg.telemetry, msg.plan || null, !!msg.stopped);
      }
    }
  }
  restoreDraftForCurrentChat();
  scrollToBottom(true);
  if (composerStatus) composerStatus.textContent = `Opened chat: ${chat.title}`;
  callbacks.fetchChats();
  callbacks.fetchStatus();
  callbacks.fetchMemory();
}

export async function sendPrompt(overrideReq = null) {
  const promptInput = $("promptInput");
  const statusPill = $("statusPill");
  const statusText = $("statusText");
  const composerStatus = $("composerStatus");
  const liveSpeedBadge = $("liveSpeedBadge");
  const jumpBottomBtn = $("jumpBottomBtn");
  const maxTokensRange = $("maxTokensRange");
  const tempRange = $("tempRange");

  if (state.isGenerating && !overrideReq) {
    await fetch("/api/stop", { method: "POST" });
    return;
  }
  const userText = overrideReq ? overrideReq.userText : promptInput.value.trim();
  const attached = overrideReq ? overrideReq.attached.slice() : pendingAttachments.slice();
  if ((!userText && attached.length === 0) || state.engineStatus !== "ready") return;

  if (!overrideReq) {
    pendingAttachments = [];
    renderAttachStrip();
    draftsByChat.delete(getDraftKey());
  }

  let prompt = overrideReq ? overrideReq.prompt : userText;
  const textAttached = attached.filter((a) => a.kind !== "image");
  const imgAttached = attached.filter((a) => a.kind === "image");
  if (!overrideReq) {
    if (textAttached.length > 0) {
      const blocks = textAttached.map((a) => {
        if (a.kind === "folder") {
          return `[Attached Folder: ${a.name} (${a.fileCount} files)]\n${a.text}`;
        }
        const ext = (a.name.split(".").pop() || "text").toLowerCase();
        return `[Attached File: ${a.name}]\n\`\`\`${ext}\n${a.text}\n\`\`\``;
      });
      const joined = blocks.join("\n\n").slice(0, MAX_ATTACH_CHARS);
      prompt = userText ? `${joined}\n\n${userText}` : `Please review the attached files:\n\n${joined}`;
    } else if (!userText && imgAttached.length > 0) {
      prompt = "Describe the attached image(s).";
    }
  }

  const requestId = `req_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  state.activeRequestId = requestId;
  const turnChatIdAtStart = state.activeChatId;

  if (!overrideReq) {
    promptInput.value = "";
    autoResizeComposer();
  }
  state.isGenerating = true;
  state.engineStatus = "generating";
  setButtonMode("stop");
  statusPill.className = "status-pill generating";
  statusText.textContent = "generating";
  composerStatus.textContent = "Preparing experts...";
  resetPhaseAnnouncement();
  announcePhase("Preparing experts");

  if (userText && !overrideReq?.fromVoice) {
    lastSentPrompt = userText;
  }
  const existingMsgCount = document.querySelectorAll("#chatContainer [data-msg-index]").length;
  const userRowEl = appendUserBubble(userText, attached, { msgIndex: existingMsgCount });
  const turn = createAssistantTurn();
  turn.wrap.setAttribute("data-msg-index", String(existingMsgCount + 1));
  let rawReply = "";
  let planInfo = null;
  let renderPending = false;
  let announcedWriting = false;
  const startMs = Date.now();
  const waitInterval = setInterval(() => {
    const sec = Math.floor((Date.now() - startMs) / 1000);
    if (turn.waitTimer) turn.waitTimer.textContent = formatElapsed(sec);
    if (sec >= 8 && turn.waitNote) turn.waitNote.style.display = "block";
  }, 1000);

  function clearWaitUI() {
    clearInterval(waitInterval);
    if (turn.waitWrap && turn.waitWrap.parentNode) turn.waitWrap.remove();
  }

  function attachRetryButton(message, detail = "") {
    clearWaitUI();
    announcePhase("Error generating response");
    const detailHtml = detail
      ? `<details class="err-details"><summary>Technical details</summary><pre>${escapeHtml(detail)}</pre></details>`
      : "";
    turn.md.innerHTML = `<div class="error-banner">${escapeHtml(message)}${detailHtml}</div>`;
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "action-pill-btn primary";
    retryBtn.textContent = "Retry";
    retryBtn.addEventListener("click", () => {
      if (state.isGenerating || state.engineStatus !== "ready") return;
      sendPrompt({ userText, attached, prompt });
    });
    turn.actionsSlot.innerHTML = "";
    turn.actionsSlot.appendChild(retryBtn);
  }

  function scheduleRender() {
    if (renderPending) return;
    renderPending = true;
    requestAnimationFrame(() => {
      renderPending = false;
      turn.md.innerHTML = renderMarkdown(rawReply);
      scrollToBottom(false);
    });
  }

  try {
    const attachmentsMeta = attached.map((a) => ({
      name: a.name,
      path: a.path || a.name,
      kind: a.kind,
      ...(a.attachment_id ? { attachment_id: a.attachment_id } : {}),
      ...(a.url ? { url: a.url } : {}),
      ...(!a.attachment_id && a.dataUrl ? { dataUrl: a.dataUrl } : {}),
    }));
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request_id: requestId,
        prompt,
        display_text: userText,
        attachments_meta: attachmentsMeta,
        max_tokens: Number(maxTokensRange.value),
        temperature: Number(tempRange.value),
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      attachRetryButton(errData.error || "Request failed", errData.technical_detail || "");
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (value) buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;

        let evt;
        try {
          evt = JSON.parse(jsonStr);
        } catch {
          continue;
        }

        // Drop stale or cross-request SSE events
        if (evt.request_id && evt.request_id !== state.activeRequestId) continue;
        if (turnChatIdAtStart && evt.chat_id && evt.type !== "done" && evt.chat_id !== turnChatIdAtStart) continue;

        if (evt.type === "notice") {
          appendNoticeElement(evt.text, turn.wrap);
        } else if (evt.type === "plan") {
          planInfo = evt;
          if (state.uiPrefs.showPlanner) {
            turn.banner.style.display = "inline-flex";
            turn.banner.textContent =
              `CPU Planner: ${(evt.sub_branch || evt.category).toUpperCase()} (${evt.complexity}) · ` +
              `Staged ${evt.staged_hot} Hot + ${evt.staged_warm} Warm (${evt.plan_ms} ms)`;
          }
        } else if (evt.type === "memory_saved") {
          renderMemorySavedChip(turn.memChip, evt.facts);
          callbacks.fetchMemory();
        } else if (evt.type === "phase") {
          if (evt.phase === "preparing_experts") {
            if (turn.waitLabel) turn.waitLabel.textContent = "Preparing experts...";
            composerStatus.textContent = "Preparing experts...";
            announcePhase("Preparing experts");
          } else if (evt.phase === "thinking_prefill") {
            if (turn.waitLabel) turn.waitLabel.textContent = "Thinking (processing prompt)...";
            composerStatus.textContent = "Thinking...";
            announcePhase("Thinking, processing prompt");
          } else if (evt.phase === "prefill") {
            liveSpeedBadge.textContent = `Prefill ${evt.prefill_ms} ms`;
            if (turn.waitLabel) turn.waitLabel.textContent = "Writing response...";
            announcePhase("Writing response");
            announcedWriting = true;
          }
        } else if (evt.type === "token") {
          clearWaitUI();
          if (!announcedWriting) {
            announcePhase("Writing response");
            announcedWriting = true;
          }
          rawReply += evt.text;
          liveSpeedBadge.textContent = `${evt.tps.toFixed(2)} tok/s`;
          composerStatus.textContent = "Generating response...";
          scheduleRender();
          if (typeof callbacks.onVoiceToken === "function") callbacks.onVoiceToken(evt.text);
        } else if (evt.type === "done") {
          clearWaitUI();
          rawReply = evt.reply || rawReply;
          turn.md.innerHTML = renderMarkdown(rawReply || (evt.stopped ? "_(Generation stopped)_" : "_(Empty response)_"));
          if (evt.chat_id) state.activeChatId = evt.chat_id;
          if (evt.telemetry) {
            liveSpeedBadge.textContent = `${evt.telemetry.tps.toFixed(2)} tok/s`;
            if (state.uiPrefs.showTelemetry) {
              renderTelemetryBox(turn.telemetrySlot, evt.telemetry, planInfo, evt.stopped);
            }
          }
          if (evt.stopped) {
            announcePhase("Generation stopped");
          } else {
            announcePhase("Response complete");
          }
          populateTurnActions(turn, {
            text: rawReply,
            stopped: !!evt.stopped,
            userText,
            attached,
            prompt,
            userMsgIndex: existingMsgCount,
            userRowEl,
          });
          callbacks.fetchChats();
          scrollToBottom(false);
          if (typeof callbacks.onVoiceDone === "function") callbacks.onVoiceDone(rawReply, !!evt.stopped);
        } else if (evt.type === "error") {
          attachRetryButton(evt.error || "Generation error", evt.technical_detail || "");
          if (typeof callbacks.onVoiceError === "function") callbacks.onVoiceError(evt.error || "Generation error");
        }
      }
      if (done) break;
    }
  } catch (err) {
    attachRetryButton(String(err), err?.stack || "");
    if (typeof callbacks.onVoiceError === "function") callbacks.onVoiceError(String(err));
  } finally {
    clearInterval(waitInterval);
    if (turn.waitWrap && turn.waitWrap.parentNode) turn.waitWrap.remove();
    state.isGenerating = false;
    if (jumpBottomBtn) jumpBottomBtn.classList.remove("show");
    await callbacks.fetchStatus();
    await callbacks.fetchMemory();
    setButtonMode("send");
    if (!overrideReq?.fromVoice) {
      promptInput.focus();
    }
  }
}

export function initChatBindings() {
  const attachWrap = $("attachWrap");
  const attachBtn = $("attachBtn");
  const attachMenu = $("attachMenu");
  const pickFilesBtn = $("pickFilesBtn");
  const pickFolderBtn = $("pickFolderBtn");
  const filePicker = $("filePicker");
  const folderPicker = $("folderPicker");
  const attachStrip = $("attachStrip");
  const composerBox = $("composerBox");
  const composerStatus = $("composerStatus");
  const promptInput = $("promptInput");
  const sendBtn = $("sendBtn");
  const chatScroll = $("chatScroll");
  const chatContainer = $("chatContainer");
  const jumpBottomBtn = $("jumpBottomBtn");
  const visionWarnRemoveBtn = $("visionWarnRemoveBtn");
  const visionWarnSwitchBtn = $("visionWarnSwitchBtn");
  const imageLightbox = $("imageLightbox");
  const lightboxImg = $("lightboxImg");
  const firstRunDownloadBtn = $("firstRunDownloadBtn");

  attachBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isOpen = attachMenu.classList.toggle("open");
    attachBtn.setAttribute("aria-expanded", String(isOpen));
  });
  document.addEventListener("click", (e) => {
    if (!attachWrap.contains(e.target)) closeAttachMenu();
  });

  pickFilesBtn.addEventListener("click", () => {
    closeAttachMenu();
    filePicker.click();
  });
  pickFolderBtn.addEventListener("click", () => {
    closeAttachMenu();
    folderPicker.click();
  });

  visionWarnRemoveBtn.addEventListener("click", () => {
    pendingAttachments = pendingAttachments.filter((a) => a.kind !== "image");
    renderAttachStrip();
  });

  if (visionWarnSwitchBtn) {
    visionWarnSwitchBtn.addEventListener("click", async () => {
      const target = (state.visionModels || [])[0];
      if (!target) return;
      visionWarnSwitchBtn.disabled = true;
      const prevTxt = visionWarnSwitchBtn.textContent;
      visionWarnSwitchBtn.textContent = "Switching…";
      composerStatus.textContent = `Switching to vision model ${target.name}…`;
      try {
        const res = await fetch("/api/models/switch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: target.path }),
        });
        const d = await res.json().catch(() => ({}));
        if (!res.ok) {
          toast(d.error || "Could not switch to vision model.", { type: "error", durationMs: 6500 });
          composerStatus.textContent = d.error || "Switch failed.";
        } else {
          toast(`Vision ready: ${target.name}`);
          composerStatus.textContent = `Vision ready (${target.name}) — press Send to analyze your photo!`;
        }
        await callbacks.fetchStatus();
      } catch (err) {
        toast(`Switch failed: ${err}`, { type: "error" });
      } finally {
        visionWarnSwitchBtn.disabled = false;
        visionWarnSwitchBtn.textContent = prevTxt;
      }
    });
  }

  // Lightbox for full-size non-SVG photo preview
  document.addEventListener("click", (e) => {
    const img = e.target.closest("[data-lightbox-src]");
    if (!img) return;
    const src = img.getAttribute("data-lightbox-src");
    if (!isSafeImageSrc(src)) return;
    lightboxImg.src = src;
    imageLightbox.classList.add("open");
  });
  imageLightbox.addEventListener("click", closeLightbox);

  // Direct Ctrl+V photo/screenshot paste into chat composer
  promptInput.addEventListener("paste", async (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imgItems = items.filter((it) => it.type && it.type.startsWith("image/"));
    if (imgItems.length === 0) return;
    e.preventDefault();
    for (const it of imgItems) {
      const file = it.getAsFile();
      if (file) await attachImageFile(file);
    }
    renderAttachStrip();
  });

  attachStrip.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-remove-att]");
    if (!btn) return;
    const idx = Number(btn.getAttribute("data-remove-att"));
    pendingAttachments.splice(idx, 1);
    renderAttachStrip();
  });

  filePicker.addEventListener("change", async () => {
    const files = Array.from(filePicker.files || []);
    for (const f of files) await attachSingleFile(f);
    filePicker.value = "";
    renderAttachStrip();
  });

  folderPicker.addEventListener("change", async () => {
    const files = Array.from(folderPicker.files || []);
    if (files.length === 0) return;
    const firstRel = files[0].webkitRelativePath || files[0].name;
    const rootName = firstRel.split(/[\\/]/)[0] || "Folder";
    const chunks = [];
    let usedChars = 0;
    let included = 0;

    for (const f of files) {
      const rel = f.webkitRelativePath || f.name;
      if (isSkippedPath(rel)) continue;
      let text = null;
      if (f.name.toLowerCase().endsWith(".pdf")) {
        try {
          const buf = await f.slice(0, 15 * 1024 * 1024).arrayBuffer();
          const res = await fetch("/api/extract_pdf", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: f.name, data: arrayBufferToBase64(buf) }),
          });
          const data = await res.json();
          if (res.ok && data.ok) text = data.text;
        } catch {
          // Ignore PDF extraction failures inside folder attach
        }
      } else {
        text = await readTextSafe(f);
      }
      if (text === null) continue;
      const snippet = text.slice(0, 4000);
      if (usedChars + snippet.length > MAX_ATTACH_CHARS) break;
      const ext = (f.name.split(".").pop() || "text").toLowerCase();
      chunks.push(`### ${rel}\n\`\`\`${ext}\n${snippet}\n\`\`\``);
      usedChars += snippet.length;
      included++;
    }

    if (included > 0) {
      pendingAttachments.push({
        name: rootName,
        path: rootName,
        kind: "folder",
        text: chunks.join("\n\n"),
        fileCount: included,
        truncated: included < files.length,
      });
    }
    folderPicker.value = "";
    renderAttachStrip();
  });

  // Drag and drop onto composer
  composerBox.addEventListener("dragover", (e) => {
    e.preventDefault();
    composerBox.classList.add("drag-over");
  });
  composerBox.addEventListener("dragleave", () => {
    composerBox.classList.remove("drag-over");
  });
  composerBox.addEventListener("drop", async (e) => {
    e.preventDefault();
    composerBox.classList.remove("drag-over");
    const items = Array.from(e.dataTransfer?.items || []);
    const files = Array.from(e.dataTransfer?.files || []);
    for (let i = 0; i < files.length; i++) {
      const entry = items[i]?.webkitGetAsEntry?.();
      if (entry && entry.isDirectory) {
        composerStatus.textContent = "To attach a folder, use + -> Folder.";
        continue;
      }
      await attachSingleFile(files[i]);
    }
    renderAttachStrip();
  });

  promptInput.addEventListener("input", () => {
    autoResizeComposer();
    updateContextBudgetBar();
  });
  promptInput.addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });
  sendBtn.addEventListener("click", () => sendPrompt());

  // Trim context budget button
  const trimContextBtn = $("trimContextBtn");
  if (trimContextBtn) {
    trimContextBtn.addEventListener("click", trimDraftToFit);
  }

  // Inline mic dictation button (#dictateBtn) -> POST /api/stt without Call overlay
  const dictateBtn = $("dictateBtn");
  if (dictateBtn) {
    const stopDictation = () => {
      if (dictateRecorder && dictateRecorder.state !== "inactive") {
        try { dictateRecorder.stop(); } catch { /* ignore */ }
      }
      if (dictateStream) {
        dictateStream.getTracks().forEach((t) => { try { t.stop(); } catch { /* ignore */ } });
        dictateStream = null;
      }
      dictateBtn.classList.remove("recording");
      dictateBtn.setAttribute("aria-pressed", "false");
    };

    dictateBtn.addEventListener("click", async () => {
      if (dictateRecorder && dictateRecorder.state === "recording") {
        stopDictation();
        if (composerStatus) composerStatus.textContent = "Transcribing audio…";
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        toast("Microphone access is not available in this browser.", { type: "warn" });
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        dictateStream = stream;
        dictateChunks = [];
        const mime = (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported("audio/webm;codecs=opus"))
          ? "audio/webm;codecs=opus"
          : (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported("audio/webm"))
            ? "audio/webm"
            : (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported("audio/ogg"))
              ? "audio/ogg"
              : "";
        const rec = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
        dictateRecorder = rec;
        rec.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) dictateChunks.push(ev.data);
        };
        rec.onstop = async () => {
          const blob = new Blob(dictateChunks, { type: mime || "audio/webm" });
          dictateChunks = [];
          dictateRecorder = null;
          if (dictateStream) {
            dictateStream.getTracks().forEach((t) => { try { t.stop(); } catch { /* ignore */ } });
            dictateStream = null;
          }
          dictateBtn.classList.remove("recording");
          dictateBtn.setAttribute("aria-pressed", "false");
          if (blob.size < 100) {
            if (composerStatus) composerStatus.textContent = "No audio recorded.";
            return;
          }
          try {
            const buf = await blob.arrayBuffer();
            const ext = (mime && mime.includes("ogg")) ? ".ogg" : ".webm";
            const model = $("voiceSttModel")?.value || "base.en";
            const res = await fetch("/api/stt", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                audio_b64: arrayBufferToBase64(buf),
                ext,
                model,
              }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
              toast(data.error || `STT failed (HTTP ${res.status})`, { type: "error" });
              if (composerStatus) composerStatus.textContent = data.error || "Dictation failed.";
              return;
            }
            const transcript = String(data.text || "").trim();
            if (transcript) {
              const cur = promptInput.value;
              promptInput.value = cur ? `${cur.trimEnd()} ${transcript}` : transcript;
              autoResizeComposer();
              updateContextBudgetBar();
              promptInput.focus();
              if (composerStatus) composerStatus.textContent = "Dictation added to prompt.";
            } else if (composerStatus) {
              composerStatus.textContent = "No speech detected.";
            }
          } catch (err) {
            toast(`Dictation error: ${err}`, { type: "error" });
          }
        };
        rec.start();
        dictateBtn.classList.add("recording");
        dictateBtn.setAttribute("aria-pressed", "true");
        if (composerStatus) composerStatus.textContent = "Listening… click mic again to transcribe.";
      } catch (err) {
        stopDictation();
        toast(`Could not start microphone: ${err}`, { type: "error" });
      }
    });
  }

  // Export chat menu (#exportChatBtn, #exportChatMdBtn, #exportChatJsonBtn)
  const exportChatWrap = $("exportChatWrap");
  const exportChatBtn = $("exportChatBtn");
  const exportChatMenu = $("exportChatMenu");
  const exportChatMdBtn = $("exportChatMdBtn");
  const exportChatJsonBtn = $("exportChatJsonBtn");
  async function runChatExport(fmt) {
    closeExportMenu();
    if (!state.activeChatId) {
      toast("No active chat to export.", { type: "warn" });
      return;
    }
    const url = `/api/chats/export?id=${encodeURIComponent(state.activeChatId)}&format=${encodeURIComponent(fmt)}`;
    try {
      const res = await fetch(url);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        toast(err.error || `Export failed (HTTP ${res.status})`, { type: "error" });
        return;
      }
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = `chat-${state.activeChatId}.${fmt}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
      toast(`Exported chat as .${fmt}`);
    } catch (err) {
      toast(`Export failed: ${err}`, { type: "error" });
    }
  }
  if (exportChatBtn && exportChatMenu) {
    exportChatBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = exportChatMenu.classList.toggle("open");
      exportChatBtn.setAttribute("aria-expanded", String(isOpen));
    });
    document.addEventListener("click", (e) => {
      if (exportChatWrap && !exportChatWrap.contains(e.target)) closeExportMenu();
    });
  }
  if (exportChatMdBtn) exportChatMdBtn.addEventListener("click", () => runChatExport("md"));
  if (exportChatJsonBtn) exportChatJsonBtn.addEventListener("click", () => runChatExport("json"));

  // Event delegation for Save/Copy buttons in code blocks + starter prompt cards
  chatContainer.addEventListener("click", async (e) => {
    const saveBtn = e.target.closest(".save-code-btn");
    if (saveBtn) {
      const block = saveBtn.closest(".code-block");
      const pre = block?.querySelector("pre");
      if (!pre) return;
      const lang = saveBtn.getAttribute("data-code-lang") || block.getAttribute("data-lang") || "text";
      const ext = getSmartCodeExt(lang);
      const blob = new Blob([pre.textContent || ""], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `snippet.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      saveBtn.textContent = "Saved!";
      setTimeout(() => { saveBtn.textContent = "Save"; }, 1400);
      return;
    }
    const copyBtn = e.target.closest(".copy-btn");
    if (copyBtn) {
      const pre = copyBtn.closest(".code-block")?.querySelector("pre");
      if (!pre) return;
      const ok = await copyTextWithFallback(pre.textContent || "");
      copyBtn.textContent = ok ? "Copied!" : "Failed";
      setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
      return;
    }
    const card = e.target.closest(".starter-card");
    if (card) {
      const p = card.getAttribute("data-prompt");
      if (p && state.engineStatus === "ready" && !state.isGenerating) {
        promptInput.value = p;
        autoResizeComposer();
        sendPrompt();
      }
    }
  });

  if (firstRunDownloadBtn) {
    firstRunDownloadBtn.addEventListener("click", () => {
      callbacks.onOpenRecommendedModels();
    });
  }

  chatScroll.addEventListener("scroll", () => {
    if (isNearBottom()) jumpBottomBtn.classList.remove("show");
  });
  jumpBottomBtn.addEventListener("click", () => scrollToBottom(true));
}
