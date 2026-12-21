// Settings modal, canonical download state machine, ETag-aware adaptive polling, HF search, and model switcher.

import {
  $,
  state,
  escapeHtml,
  toast,
  apiFetch,
  createFocusTrap,
} from "./core.js";

const ACTIVE_DL_STATES = new Set(["queued", "downloading", "pausing", "verifying", "deleting", "starting"]);
const PAUSE_ICON_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>`;
const PLAY_ICON_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><polygon points="6,4 20,12 6,20"/></svg>`;

let settingsFocusTrap = null;
let dlPollTimer = null;
let dlLastSizeGb = 0;
let lastDlStatus = "idle";
let isDlCurrentlyActive = false;
let pendingInlineDeleteId = null;
let hfSearchAbort = null;
let lastModelsData = null;

let callbacks = {
  fetchStatus: () => {},
  onSettingsLoaded: () => {},
  onModelsCountChange: () => {},
};

export function configureModelsCallbacks(cbs) {
  callbacks = { ...callbacks, ...cbs };
}

function getFocusTrap() {
  if (!settingsFocusTrap) {
    settingsFocusTrap = createFocusTrap($("settingsModal"));
  }
  return settingsFocusTrap;
}

function selectModalTab(tabName) {
  document.querySelectorAll(".modal-tab").forEach((t) => {
    const isAct = t.getAttribute("data-tab") === tabName;
    t.classList.toggle("active", isAct);
    t.setAttribute("aria-selected", String(isAct));
  });
  document.querySelectorAll(".tab-pane").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

export function openSettingsModal(triggerEl = null, initialTab = null) {
  const modal = $("settingsModal");
  if (!modal) return;
  if (initialTab) selectModalTab(initialTab);
  modal.classList.add("open");
  getFocusTrap().activate(triggerEl);
  loadSettings();
  loadModels({ forceRender: true });
  refreshVoiceStatus();
}

export function closeSettingsModal() {
  const modal = $("settingsModal");
  if (!modal || !modal.classList.contains("open")) return;
  modal.classList.remove("open");
  getFocusTrap().deactivate();
}

export function openModelsTab(opts = {}) {
  const { scrollToDownload = false, scrollToRecommended = false, runSearch = false, triggerEl = null } = opts;
  openSettingsModal(triggerEl, "models");
  if (scrollToDownload) {
    requestAnimationFrame(() => {
      const card = $("dlBarWrap");
      if (card && card.classList.contains("active")) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  } else if (scrollToRecommended) {
    requestAnimationFrame(() => {
      const rec = $("recommendedPresetsCard");
      if (rec) rec.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
  if (runSearch) searchHFModels();
}

export function closeModelSwitcherMenu() {
  const menu = $("modelSwitcherMenu");
  const btn = $("modelBadgeBtn");
  if (menu) menu.classList.remove("open");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function syncManualCapsDisabled() {
  const autoOpt = $("setAutoOpt");
  if (!autoOpt) return;
  const autoOn = autoOpt.checked;
  const hotCap = $("setHotCap");
  const warmCap = $("setWarmCap");
  if (hotCap) hotCap.disabled = autoOn;
  if (warmCap) warmCap.disabled = autoOn;
}

export async function refreshVoiceStatus() {
  const el = $("voiceStatusLine");
  if (!el) return;
  el.textContent = "Checking voice backends…";
  try {
    const res = await fetch("/api/voice/status", { cache: "no-store" });
    if (!res.ok) {
      el.textContent = `Voice status unavailable (HTTP ${res.status})`;
      return;
    }
    const data = await res.json();
    const st = data.status || {};
    const sttTxt = st.faster_whisper ? "faster-whisper ready" : "faster-whisper missing";
    const ttsParts = [];
    if (st.kokoro_ready) ttsParts.push("kokoro");
    if (st.piper_ready) ttsParts.push("piper");
    if (st.pyttsx3) ttsParts.push("pyttsx3");
    ttsParts.push("browser");
    const rec = st.recommended_tts_backend ? ` · rec: ${st.recommended_tts_backend}` : "";
    el.textContent = `STT: ${sttTxt} · TTS: ${ttsParts.join(", ")}${rec}`;
  } catch {
    el.textContent = "Voice status unavailable.";
  }
}

export async function loadSettings() {
  try {
    const res = await fetch("/api/settings", { cache: "no-store" });
    if (!res.ok) return;
    const s = await res.json();
    state.uiPrefs.showPlanner = !!s.show_planner;
    state.uiPrefs.showTelemetry = !!s.show_telemetry;
    $("optShowPlanner").checked = state.uiPrefs.showPlanner;
    $("optShowTelemetry").checked = state.uiPrefs.showTelemetry;
    $("setTopP").value = s.top_p;
    $("setTopK").value = s.top_k;
    $("setRepPen").value = s.repetition_penalty;
    $("setSystemPrompt").value = s.system_prompt || "You are a helpful AI assistant.";
    if ($("voiceSttModel")) $("voiceSttModel").value = s.voice_stt_model || "base.en";
    if ($("voiceTtsBackend")) $("voiceTtsBackend").value = s.voice_tts_backend || "auto";
    if ($("voiceTtsVoice")) $("voiceTtsVoice").value = s.voice_tts_voice || "";
    if ($("voiceTtsSpeed")) {
      const spd = typeof s.voice_tts_speed === "number" ? s.voice_tts_speed : 1.0;
      $("voiceTtsSpeed").value = String(spd);
      if ($("voiceTtsSpeedVal")) $("voiceTtsSpeedVal").textContent = `${Number(spd).toFixed(2)}\u00d7`;
    }
    if ($("voiceAutoSend")) $("voiceAutoSend").checked = s.voice_auto_send !== false;
    if ($("voiceBargeIn")) $("voiceBargeIn").checked = s.voice_barge_in !== false;
    if ($("voiceSilenceMs")) $("voiceSilenceMs").value = String(s.voice_silence_ms ?? 1100);
    $("setAutoOpt").checked = !!s.auto_optimize;
    $("setLookahead").checked = !!s.lookahead;
    $("setHotCap").value = s.max_hot_cap ?? "";
    $("setWarmCap").value = s.max_warm_cap ?? "";
    state.currentPreset = s.opt_preset || "balanced";
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-preset") === state.currentPreset);
    });
    syncManualCapsDisabled();
    if (s.recommended) {
      $("optRecommendInfo").textContent =
        `Live hardware recommendation: ${s.recommended.hot_budget} Hot VRAM + ${s.recommended.warm_budget} Warm RAM ` +
        `(Free VRAM ${s.recommended.free_vram_gb} GB, Free RAM ${s.recommended.free_ram_gb} GB)`;
    }
    callbacks.onSettingsLoaded(s);
  } catch {
    // Ignore transient settings load failure
  }
}

function friendlyFitLabel(fit) {
  if (fit === "Fits Smoothly") return { label: "Best for your PC", cls: "fit-smooth" };
  if (fit === "3-Tier Streaming") return { label: "Runs (slower · uses SSD)", cls: "fit-stream" };
  if (fit === "Too Heavy") return { label: "Too big for your PC", cls: "fit-heavy" };
  return { label: fit || "Unknown", cls: "fit-stream" };
}

function scheduleModelsPoll(delayMs) {
  if (dlPollTimer) {
    clearTimeout(dlPollTimer);
    dlPollTimer = null;
  }
  if (document.hidden) return;
  dlPollTimer = setTimeout(() => loadModels(), delayMs);
}

export function handleModelsVisibilityChange() {
  if (document.hidden) {
    if (dlPollTimer) {
      clearTimeout(dlPollTimer);
      dlPollTimer = null;
    }
  } else {
    loadModels();
  }
}

function renderModelsUI(data) {
  lastModelsData = data;
  const dl = data.download || {};
  const rawStatus = dl.status || (dl.active ? "downloading" : "idle");
  const isDlActive = !!(dl.active || ACTIVE_DL_STATES.has(rawStatus));
  const isDlPaused = rawStatus === "paused" || rawStatus === "error";
  const isDlReady = rawStatus === "ready" && !!dl.filename;
  const showDlCard = isDlActive || isDlPaused || isDlReady;
  isDlCurrentlyActive = isDlActive;

  if (rawStatus === "ready" && ACTIVE_DL_STATES.has(lastDlStatus)) {
    toast(`Model ready to load: ${dl.filename || ""}`.trim(), { durationMs: 6000 });
  }
  lastDlStatus = rawStatus;

  const installedCount = (data.installed || []).length;
  state.installedModelsCount = installedCount;
  state.visionModels = Array.isArray(data.vision_models) ? data.vision_models : [];
  callbacks.onModelsCountChange(installedCount);
  if (typeof callbacks.onVisionModelsChange === "function") {
    callbacks.onVisionModelsChange(state.visionModels);
  }

  const diskBanner = $("diskFreeBanner");
  if (diskBanner && typeof data.free_disk_gb === "number") {
    const low = data.free_disk_gb < 15;
    diskBanner.classList.toggle("low", low);
    diskBanner.textContent = low
      ? `Low disk: ${data.free_disk_gb.toFixed(1)} GB free`
      : `Free disk: ${data.free_disk_gb.toFixed(1)} GB`;
  }

  const dlWrap = $("dlBarWrap");
  const dlNote = $("dlCardNote");
  const dlTitle = $("dlTitle");
  const dlMeta = $("dlMeta");
  const dlCancelBtn = $("dlCancelBtn");
  const dlResumeBtn = $("dlResumeBtn");
  const dlDeleteBtn = $("dlDeleteBtn");
  const dlDeleteConfirm = $("dlDeleteConfirm");
  const miniDlPill = $("miniDlPill");
  const miniDlText = $("miniDlText");

  dlWrap.classList.remove("active", "paused", "error", "downloading", "ready");
  if (showDlCard) {
    dlWrap.classList.add("active");
    if (rawStatus === "error") dlWrap.classList.add("error");
    else if (rawStatus === "paused") dlWrap.classList.add("paused");
    else if (rawStatus === "ready") dlWrap.classList.add("ready");
    else dlWrap.classList.add("downloading");

    const dlGb = ((dl.downloaded_bytes || 0) / (1024 ** 3)).toFixed(2);
    const totGb = ((dl.total_bytes || 0) / (1024 ** 3)).toFixed(2);
    dlLastSizeGb = Number(dlGb);
    const hasTotal = (dl.total_bytes || 0) > 0;
    const sizeTxt = hasTotal ? `${dlGb} / ${totGb} GB` : `${dlGb} GB`;

    const canPause = rawStatus === "downloading" || rawStatus === "queued" || rawStatus === "starting";
    const isBusyTransition = rawStatus === "pausing" || rawStatus === "verifying" || rawStatus === "deleting";

    dlCancelBtn.style.display = (canPause || rawStatus === "pausing") ? "inline-flex" : "none";
    dlCancelBtn.disabled = rawStatus === "pausing";
    dlCancelBtn.innerHTML = rawStatus === "pausing" ? "Pausing…" : `${PAUSE_ICON_SVG} Pause`;

    dlResumeBtn.style.display = (isDlPaused && dl.url) ? "inline-flex" : "none";
    dlResumeBtn.disabled = false;

    dlDeleteBtn.style.display = (isDlPaused && dl.filename) ? "inline-flex" : "none";
    dlDeleteBtn.disabled = isBusyTransition;
    dlDeleteBtn.setAttribute("data-dl-filename", dl.filename || "");

    if (rawStatus === "queued" || rawStatus === "starting") {
      dlTitle.textContent = `Queued… ${dl.filename || ""}`.trim();
      dlMeta.textContent = hasTotal ? `${dl.pct || 0}% • ${sizeTxt} • Waiting to start…` : "Preparing download…";
      dlNote.style.display = "none";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "pausing") {
      dlTitle.textContent = `Pausing safely…`;
      dlMeta.textContent = `${dl.filename || ""} • ${hasTotal ? `${dl.pct || 0}% • ${sizeTxt}` : sizeTxt}`;
      dlNote.style.display = "block";
      dlNote.textContent = "Finishing the current chunk so your partial file stays intact.";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "verifying") {
      dlTitle.textContent = `Verifying GGUF file…`;
      dlMeta.textContent = `${dl.filename || ""} • ${sizeTxt}`;
      dlNote.style.display = "block";
      dlNote.textContent = "Checking GGUF header before marking this model ready.";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "deleting") {
      dlTitle.textContent = `Removing partial file…`;
      dlMeta.textContent = `${dl.filename || ""}`;
      dlNote.style.display = "none";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "ready") {
      dlTitle.textContent = `Ready to load`;
      dlMeta.textContent = `${dl.filename || ""}${hasTotal ? ` • ${totGb} GB` : ""}`;
      dlNote.style.display = "block";
      dlNote.textContent = "Download verified. Click Load in Installed Models below to start using it.";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "error") {
      dlTitle.textContent = `Download stopped: ${dl.filename || ""}`;
      dlMeta.textContent = `${dl.error || "Network error"} • ${sizeTxt}`;
      dlNote.style.display = "block";
      dlNote.textContent = dl.error_recoverable === false
        ? (dl.error_detail || "Please check the URL or free disk space before retrying.")
        : "Your progress is saved. Click Resume to continue, or Delete to remove the partial file.";
    } else if (rawStatus === "paused") {
      dlTitle.textContent = `Download paused — safe to close app and resume anytime`;
      dlMeta.textContent = `${dl.filename || ""} • ${hasTotal ? `${dl.pct || 0}% • ${sizeTxt}` : `${sizeTxt} saved`}`;
      dlNote.style.display = "none";
    } else {
      dlTitle.textContent = `Downloading ${dl.filename || ""}`;
      dlMeta.textContent = `${dl.pct || 0}% • ${sizeTxt} • ${dl.speed_mbs || 0} MB/s • ETA ${dl.eta_min || 0} min`;
      dlNote.style.display = "none";
      dlDeleteConfirm.style.display = "none";
    }

    const barWidth = rawStatus === "ready" || rawStatus === "verifying"
      ? 100
      : hasTotal ? (dl.pct || 0) : (isDlActive ? 15 : 8);
    $("dlBarFill").style.width = `${barWidth}%`;

    // Mini top-bar status pill
    miniDlPill.classList.add("show");
    miniDlPill.classList.toggle("paused", isDlPaused);
    miniDlPill.classList.toggle("ready", rawStatus === "ready");
    if (rawStatus === "pausing") miniDlText.textContent = "Pausing…";
    else if (rawStatus === "verifying") miniDlText.textContent = "Verifying…";
    else if (rawStatus === "deleting") miniDlText.textContent = "Removing…";
    else if (rawStatus === "queued" || rawStatus === "starting") miniDlText.textContent = "Queued…";
    else if (rawStatus === "ready") miniDlText.textContent = "Ready to load";
    else if (isDlPaused) miniDlText.textContent = `Paused ${hasTotal ? `${dl.pct || 0}%` : `${dlGb} GB`}`;
    else miniDlText.textContent = `DL ${dl.pct || 0}%`;
  } else {
    miniDlPill.classList.remove("show", "paused", "ready");
    dlDeleteConfirm.style.display = "none";
    dlNote.style.display = "none";
  }

  const instEl = $("installedModelsList");
  const installedHtml = (data.installed || []).map((m) => {
    const confirmId = `model:${m.path}`;
    const showConfirm = pendingInlineDeleteId === confirmId;
    const isOllama = m.backend === "ollama";
    const isLlamaCpp = m.backend === "llamacpp";
    const isVision = Boolean(m.vision);
    const isMmproj = Boolean(m.is_mmproj || /mmproj/i.test(m.filename || "") || m.arch === "clip");
    const isUnsupported = !isMmproj && m.supported === false;
    const badgeHtml = isMmproj
      ? ` <span class="fit-badge fit-stream">Vision projector</span>`
      : isVision
        ? ` <span class="fit-badge fit-smooth">Vision</span>`
        : isUnsupported
          ? ` <span class="fit-badge fit-heavy">Unsupported: ${escapeHtml(m.arch || "unknown")}</span>`
          : "";
    const runtimeBadge = isOllama
      ? ` <span class="fit-badge fit-stream">Ollama</span>`
      : isLlamaCpp
        ? ` <span class="fit-badge fit-stream">llama.cpp</span>`
        : "";
    const metaExtra = isMmproj
      ? " · Helper file (paired automatically with matching vision model)"
      : isLlamaCpp && isVision
        ? ` · Vision + Chat via llama.cpp (paired: ${escapeHtml(m.mmproj_name || "mmproj")})`
        : isLlamaCpp
          ? ` · Text chat via llama.cpp (${escapeHtml(m.arch || "gguf")})`
          : isOllama && isVision
            ? " · Local Vision + Chat (supports photos directly)"
            : isOllama
              ? " · Local Ollama model"
              : isUnsupported
                ? " · Unsupported architecture"
                : "";
    return `
      <div class="model-item" style="flex-direction:column; align-items:stretch; gap:6px;">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
          <div style="min-width:0;">
            <div class="setting-label">${escapeHtml(m.filename)}${badgeHtml}${runtimeBadge}</div>
            <div class="model-meta">${m.size_gb} GB${metaExtra}</div>
          </div>
          <div style="display:flex; gap:6px; flex-shrink:0;">
            ${m.active
              ? `<span class="status-pill ready"><span class="status-dot"></span>Active</span>`
              : `${(isMmproj || isUnsupported) ? "" : `<button class="btn-mini" type="button" data-switch-model="${escapeHtml(m.path)}">Load</button>`}
                 ${isOllama ? "" : `<button class="dl-icon-btn danger" type="button" data-ask-del-model="${escapeHtml(m.path)}" title="Delete model file">Delete</button>`}`}
          </div>
        </div>
        ${showConfirm ? `
          <div class="inline-confirm">
            <span>Delete ${escapeHtml(m.filename)} and free ${m.size_gb} GB?</span>
            <div style="display:flex; gap:6px; flex-shrink:0;">
              <button class="dl-icon-btn" type="button" data-cancel-inline-del="1">Cancel</button>
              <button class="dl-icon-btn danger" type="button" data-confirm-del-model="${escapeHtml(m.path)}">Confirm Delete</button>
            </div>
          </div>` : ""}
      </div>
    `;
  }).join("");

  const extraPartials = (data.partials || []).filter((p) => !showDlCard || p.filename !== dl.filename);
  const partialsHtml = extraPartials.map((p) => {
    const pSizeTxt = p.total_gb > 0 ? `${p.size_gb} / ${p.total_gb} GB (${p.pct}%)` : `${p.size_gb} GB downloaded`;
    const confirmId = `part:${p.filename}`;
    const showConfirm = pendingInlineDeleteId === confirmId;
    return `
      <div class="model-item" style="flex-direction:column; align-items:stretch; gap:8px; border-color:rgba(251,191,36,0.3);">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
          <div style="min-width:0;">
            <div class="setting-label">${escapeHtml(p.filename)} <span class="fit-badge fit-stream">Paused</span></div>
            <div class="model-meta">${escapeHtml(pSizeTxt)}</div>
          </div>
          <div style="display:flex; gap:6px; flex-shrink:0;">
            ${(p.quant || p.url) ? `<button class="dl-icon-btn primary" type="button" data-resume-part="${escapeHtml(p.quant || p.url)}" data-resume-is-quant="${p.quant ? "1" : "0"}" data-resume-name="${escapeHtml(p.filename)}">${PLAY_ICON_SVG} Resume</button>` : ""}
            <button class="dl-icon-btn danger" type="button" data-ask-del-part="${escapeHtml(p.filename)}" title="Delete incomplete download" aria-label="Delete incomplete download">Delete</button>
          </div>
        </div>
        <div class="meter-track"><div class="meter-fill" style="width:${p.total_gb > 0 ? p.pct : 10}%; background:linear-gradient(90deg,#f59e0b,#fbbf24);"></div></div>
        ${showConfirm ? `
          <div class="inline-confirm">
            <span>Delete partial download and free ${p.size_gb} GB?</span>
            <div style="display:flex; gap:6px; flex-shrink:0;">
              <button class="dl-icon-btn" type="button" data-cancel-inline-del="1">Cancel</button>
              <button class="dl-icon-btn danger" type="button" data-delete-part="${escapeHtml(p.filename)}">Confirm Delete</button>
            </div>
          </div>` : ""}
      </div>
    `;
  }).join("");

  if (!installedHtml && !partialsHtml) {
    instEl.innerHTML = `<div class="mem-empty">No GGUF models found in models_gguf/</div>`;
  } else {
    instEl.innerHTML = installedHtml + partialsHtml;
  }

  const catEl = $("catalogModelsList");
  catEl.innerHTML = (data.catalog || []).map((c) => {
    const isThisDl = isDlActive && dl.filename === c.filename;
    const actionHtml = c.installed
      ? `<span class="status-pill ready"><span class="status-dot"></span>Installed</span>`
      : isThisDl
        ? `<button class="dl-icon-btn" type="button" disabled>${rawStatus === "verifying" ? "Verifying…" : rawStatus === "pausing" ? "Pausing…" : `Downloading ${dl.pct || 0}%`}</button>`
        : `<button class="btn-primary" type="button" data-install-quant="${escapeHtml(c.id)}" ${isDlActive ? "disabled" : ""}>${c.partial_gb > 0 ? `Resume (${c.partial_gb} GB)` : "Install"}</button>`;
    return `
      <div class="model-item">
        <div style="min-width:0;">
          <div class="setting-label">${escapeHtml(c.id)} &bull; ${escapeHtml(c.size_hint)}</div>
          <div class="model-meta">${escapeHtml(c.desc)}</div>
        </div>
        ${actionHtml}
      </div>
    `;
  }).join("");
}

export async function loadModels(opts = {}) {
  const { forceRender = false } = opts;
  try {
    const result = await apiFetch("/api/models", { etagKey: "models" });
    if (!result.ok || !result.data) {
      scheduleModelsPoll(isDlCurrentlyActive ? 1500 : 5000);
      return;
    }
    if (!result.notModified || forceRender || !lastModelsData) {
      renderModelsUI(result.data);
    }
    scheduleModelsPoll(isDlCurrentlyActive ? 1000 : 5000);
  } catch {
    scheduleModelsPoll(5000);
  }
}

async function startModelInstall(payload, btn = null) {
  const prevText = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Starting…";
  }
  try {
    const res = await fetch("/api/models/install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false) {
      toast(data.message || data.error || "Could not start download.", { type: "error", durationMs: 6500 });
      return false;
    }
    await loadModels({ forceRender: true });
    return true;
  } catch (err) {
    toast(`Download request failed: ${err}`, { type: "error" });
    return false;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = prevText;
    }
  }
}

async function populateQuickModels() {
  const quickModelList = $("quickModelList");
  try {
    const result = await apiFetch("/api/models", { etagKey: "models" });
    if (!result.ok || !result.data) return;
    const inst = (result.data.installed || []).filter((m) => !m.is_mmproj && !/mmproj/i.test(m.filename || "") && m.supported !== false);
    if (inst.length === 0) {
      quickModelList.innerHTML = `<div class="mem-empty" style="padding:6px 8px;">No chat models installed yet.</div>`;
      return;
    }
    quickModelList.innerHTML = inst.map((m) => `
      <button class="model-switcher-item" type="button" data-quick-switch="${escapeHtml(m.path)}">
        <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(m.filename)}${m.vision ? ` <span class="fit-badge fit-smooth" style="font-size:10px; padding:1px 5px; margin-left:4px;">Vision</span>` : ""}</span>
        <span class="model-meta">${m.active ? "Active" : `${m.size_gb} GB`}</span>
      </button>
    `).join("");
  } catch {
    // Ignore quick-model load errors
  }
}

export async function searchHFModels() {
  const q = $("hfSearchInput").value.trim() || "Qwen3-30B-A3B";
  const tier = $("laptopTierSelect").value;
  const box = $("hfSearchResults");
  if (hfSearchAbort) hfSearchAbort.abort();
  hfSearchAbort = new AbortController();
  box.innerHTML = `<div class="mem-empty">Searching HuggingFace for "${escapeHtml(q)}"...</div>`;
  try {
    const res = await fetch(
      `/api/models/search?q=${encodeURIComponent(q)}&tier=${encodeURIComponent(tier)}`,
      { signal: hfSearchAbort.signal }
    );
    const data = await res.json();
    if (!res.ok) {
      box.innerHTML = `<div class="error-banner">${escapeHtml(data.error || "Search failed")}</div>`;
      return;
    }
    if (!data.results || data.results.length === 0) {
      box.innerHTML = `<div class="mem-empty">No GGUF repositories found.</div>`;
      return;
    }
    box.innerHTML = data.results.map((r) => `
      <div class="model-item" style="flex-direction:column; align-items:stretch; gap:6px;">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
          <div style="min-width:0;">
            <div class="setting-label">${escapeHtml(r.id)} ${r.vision ? `<span class="fit-badge fit-stream">Vision</span>` : ""}</div>
            <div class="model-meta">Downloads: ${r.downloads.toLocaleString()} &bull; Target: ${data.vram_gb} GB VRAM / ${data.ram_gb} GB RAM</div>
          </div>
          <button class="btn-mini" type="button" data-hf-repo="${escapeHtml(r.id)}">View Files</button>
        </div>
        <div class="hf-repo-files" data-files-for="${escapeHtml(r.id)}"></div>
      </div>
    `).join("");
  } catch (err) {
    if (err && err.name === "AbortError") return;
    box.innerHTML = `<div class="error-banner">${escapeHtml(String(err))}</div>`;
  }
}

export function initModelsBindings() {
  const settingsModal = $("settingsModal");
  const openSettingsBtn = $("openSettingsBtn");
  const closeSettingsBtn = $("closeSettingsBtn");
  const miniDlPill = $("miniDlPill");
  const modelSwitcherWrap = $("modelSwitcherWrap");
  const modelBadgeBtn = $("modelBadgeBtn");
  const modelSwitcherMenu = $("modelSwitcherMenu");
  const quickModelList = $("quickModelList");
  const composerStatus = $("composerStatus");

  openSettingsBtn.addEventListener("click", () => openSettingsModal(openSettingsBtn));
  closeSettingsBtn.addEventListener("click", closeSettingsModal);
  settingsModal.addEventListener("click", (e) => {
    if (e.target === settingsModal) closeSettingsModal();
  });

  document.querySelectorAll(".modal-tab").forEach((tab) => {
    tab.addEventListener("click", () => selectModalTab(tab.getAttribute("data-tab")));
  });

  $("presetGrid").addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    state.currentPreset = btn.getAttribute("data-preset");
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  });

  $("setAutoOpt").addEventListener("change", syncManualCapsDisabled);

  if ($("voiceTtsSpeed")) {
    $("voiceTtsSpeed").addEventListener("input", () => {
      if ($("voiceTtsSpeedVal")) {
        $("voiceTtsSpeedVal").textContent = `${Number($("voiceTtsSpeed").value).toFixed(2)}\u00d7`;
      }
    });
  }
  if ($("refreshVoiceStatusBtn")) {
    $("refreshVoiceStatusBtn").addEventListener("click", () => refreshVoiceStatus());
  }

  $("saveFeaturesBtn").addEventListener("click", async () => {
    state.uiPrefs.showPlanner = $("optShowPlanner").checked;
    state.uiPrefs.showTelemetry = $("optShowTelemetry").checked;
    const payload = {
      show_planner: state.uiPrefs.showPlanner,
      show_telemetry: state.uiPrefs.showTelemetry,
      top_p: Number($("setTopP").value),
      top_k: Number($("setTopK").value),
      repetition_penalty: Number($("setRepPen").value),
      system_prompt: $("setSystemPrompt").value,
      voice_stt_model: $("voiceSttModel") ? $("voiceSttModel").value : "base.en",
      voice_tts_backend: $("voiceTtsBackend") ? $("voiceTtsBackend").value : "auto",
      voice_tts_voice: $("voiceTtsVoice") ? $("voiceTtsVoice").value.trim() : "",
      voice_tts_speed: $("voiceTtsSpeed") ? Number($("voiceTtsSpeed").value) : 1.0,
      voice_auto_send: $("voiceAutoSend") ? $("voiceAutoSend").checked : true,
      voice_barge_in: $("voiceBargeIn") ? $("voiceBargeIn").checked : true,
      voice_silence_ms: $("voiceSilenceMs") ? Math.min(4000, Math.max(400, Number($("voiceSilenceMs").value) || 1100)) : 1100,
    };
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      callbacks.onSettingsLoaded(payload);
      composerStatus.textContent = "Settings saved.";
      toast("Settings saved.");
      closeSettingsModal();
    }
  });

  $("saveOptBtn").addEventListener("click", async () => {
    const autoOn = $("setAutoOpt").checked;
    const payload = {
      auto_optimize: autoOn,
      opt_preset: state.currentPreset,
      lookahead: $("setLookahead").checked,
    };
    if (!autoOn) {
      payload.max_hot_cap = $("setHotCap").value ? Number($("setHotCap").value) : null;
      payload.max_warm_cap = $("setWarmCap").value ? Number($("setWarmCap").value) : null;
    }
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      await loadSettings();
      composerStatus.textContent = `Optimization applied (${state.currentPreset}).`;
      toast(`Optimization applied (${state.currentPreset}).`);
    }
  });

  miniDlPill.addEventListener("click", () => openModelsTab({ scrollToDownload: true, triggerEl: miniDlPill }));

  $("installedModelsList").addEventListener("click", async (e) => {
    if (e.target.closest("[data-cancel-inline-del]")) {
      pendingInlineDeleteId = null;
      if (lastModelsData) renderModelsUI(lastModelsData);
      return;
    }
    const askDelModel = e.target.closest("[data-ask-del-model]");
    if (askDelModel) {
      pendingInlineDeleteId = `model:${askDelModel.getAttribute("data-ask-del-model")}`;
      if (lastModelsData) renderModelsUI(lastModelsData);
      return;
    }
    const confirmDelModel = e.target.closest("[data-confirm-del-model]");
    if (confirmDelModel) {
      const mpath = confirmDelModel.getAttribute("data-confirm-del-model");
      confirmDelModel.disabled = true;
      confirmDelModel.textContent = "Deleting…";
      const res = await fetch("/api/models/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: mpath }),
      });
      const d = await res.json().catch(() => ({}));
      pendingInlineDeleteId = null;
      toast(d.message || (res.ok ? "Model deleted." : "Could not delete model."), { type: res.ok ? "info" : "error" });
      loadModels({ forceRender: true });
      return;
    }
    const askDelPart = e.target.closest("[data-ask-del-part]");
    if (askDelPart) {
      pendingInlineDeleteId = `part:${askDelPart.getAttribute("data-ask-del-part")}`;
      if (lastModelsData) renderModelsUI(lastModelsData);
      return;
    }
    const resBtn = e.target.closest("[data-resume-part]");
    if (resBtn) {
      const val = resBtn.getAttribute("data-resume-part");
      const isQuant = resBtn.getAttribute("data-resume-is-quant") === "1";
      const fname = resBtn.getAttribute("data-resume-name");
      await startModelInstall(isQuant ? { quant: val } : { url: val, filename: fname }, resBtn);
      return;
    }
    const delBtn = e.target.closest("[data-delete-part]");
    if (delBtn) {
      const fname = delBtn.getAttribute("data-delete-part");
      delBtn.disabled = true;
      delBtn.textContent = "Deleting…";
      await fetch("/api/models/delete_part", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: fname }),
      });
      pendingInlineDeleteId = null;
      toast(`Deleted partial file ${fname}.`);
      loadModels({ forceRender: true });
      return;
    }
    const btn = e.target.closest("[data-switch-model]");
    if (!btn) return;
    const path = btn.getAttribute("data-switch-model");
    btn.disabled = true;
    btn.textContent = "Loading...";
    const res = await fetch("/api/models/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const d = await res.json().catch(() => ({}));
    await callbacks.fetchStatus();
    await loadModels({ forceRender: true });
    if (res.ok) {
      composerStatus.textContent = "Model switched!";
      toast("Model switched!");
    } else {
      const msg = d.error || "Could not switch model.";
      composerStatus.textContent = msg;
      toast(msg, { type: "error", durationMs: 6500 });
    }
  });

  $("catalogModelsList").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-install-quant]");
    if (!btn) return;
    const quant = btn.getAttribute("data-install-quant");
    const ok = await startModelInstall({ quant }, btn);
    if (ok) {
      const card = $("dlBarWrap");
      if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });

  $("installCustomBtn").addEventListener("click", async () => {
    const url = $("customModelUrl").value.trim();
    if (!url) return;
    const ok = await startModelInstall({ url }, $("installCustomBtn"));
    if (ok) {
      $("customModelUrl").value = "";
      const card = $("dlBarWrap");
      if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });

  modelBadgeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = modelSwitcherMenu.classList.toggle("open");
    modelBadgeBtn.setAttribute("aria-expanded", String(open));
    if (open) populateQuickModels();
  });
  document.addEventListener("click", (e) => {
    if (!modelSwitcherWrap.contains(e.target)) closeModelSwitcherMenu();
  });
  quickModelList.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-quick-switch]");
    if (!btn) return;
    const path = btn.getAttribute("data-quick-switch");
    closeModelSwitcherMenu();
    composerStatus.textContent = "Switching model...";
    const res = await fetch("/api/models/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const d = await res.json().catch(() => ({}));
    await callbacks.fetchStatus();
    if (res.ok) {
      composerStatus.textContent = "Model switched!";
      toast("Model switched!");
    } else {
      const msg = d.error || "Could not switch model.";
      composerStatus.textContent = msg;
      toast(msg, { type: "error", durationMs: 6500 });
    }
  });
  $("quickBrowseModelsBtn").addEventListener("click", () => {
    closeModelSwitcherMenu();
    openModelsTab({ runSearch: true, triggerEl: modelBadgeBtn });
  });

  $("hfSearchBtn").addEventListener("click", searchHFModels);
  $("laptopTierSelect").addEventListener("change", searchHFModels);
  $("hfSearchInput").addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter") {
      e.preventDefault();
      searchHFModels();
    }
  });

  $("hfSearchResults").addEventListener("click", async (e) => {
    const repoBtn = e.target.closest("[data-hf-repo]");
    if (repoBtn) {
      const repo = repoBtn.getAttribute("data-hf-repo");
      const slot = document.querySelector(`[data-files-for="${CSS.escape(repo)}"]`);
      if (!slot) return;
      if (slot.style.display === "flex") {
        slot.style.display = "none";
        return;
      }
      slot.style.display = "flex";
      slot.innerHTML = `<div class="mem-empty">Loading GGUF files...</div>`;
      const tier = $("laptopTierSelect").value;
      const res = await fetch(`/api/models/files?repo=${encodeURIComponent(repo)}&tier=${encodeURIComponent(tier)}`);
      const data = await res.json();
      if (!res.ok || !data.files || data.files.length === 0) {
        slot.innerHTML = `<div class="mem-empty">${escapeHtml(data.error || "No .gguf files found in this repo.")}</div>`;
        return;
      }
      slot.innerHTML = data.files.map((f) => {
        const fit = friendlyFitLabel(f.fit);
        return `
          <div class="hf-file-row">
            <span class="hf-file-name">${escapeHtml(f.filename)} (${f.size_gb} GB)</span>
            <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
              <span class="fit-badge ${fit.cls}">${escapeHtml(fit.label)}</span>
              <button class="btn-primary" style="padding:4px 10px; font-size:11px;" type="button" data-hf-install-url="${escapeHtml(f.url)}" data-hf-install-name="${escapeHtml(f.filename)}">Install</button>
            </div>
          </div>
        `;
      }).join("");
      return;
    }

    const instBtn = e.target.closest("[data-hf-install-url]");
    if (instBtn) {
      const url = instBtn.getAttribute("data-hf-install-url");
      const filename = instBtn.getAttribute("data-hf-install-name");
      const ok = await startModelInstall({ url, filename }, instBtn);
      if (ok) {
        const card = $("dlBarWrap");
        if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  });

  $("dlCancelBtn").addEventListener("click", async () => {
    const btn = $("dlCancelBtn");
    btn.disabled = true;
    btn.textContent = "Pausing…";
    try {
      await fetch("/api/models/cancel", { method: "POST" });
    } finally {
      btn.innerHTML = `${PAUSE_ICON_SVG} Pause`;
      loadModels({ forceRender: true });
    }
  });

  $("dlResumeBtn").addEventListener("click", async () => {
    const btn = $("dlResumeBtn");
    btn.disabled = true;
    btn.textContent = "Resuming…";
    try {
      const res = await fetch("/api/models/resume", { method: "POST" });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        toast(d.message || d.error || "Could not resume download.", { type: "error" });
      }
    } finally {
      btn.innerHTML = `${PLAY_ICON_SVG} Resume`;
      loadModels({ forceRender: true });
    }
  });

  $("dlDeleteBtn").addEventListener("click", () => {
    const fname = $("dlDeleteBtn").getAttribute("data-dl-filename");
    if (!fname) return;
    $("dlDeleteConfirmText").textContent = `Delete partial ${fname} and free ${dlLastSizeGb.toFixed(2)} GB?`;
    $("dlDeleteConfirm").style.display = "flex";
  });

  $("dlDeleteNoBtn").addEventListener("click", () => {
    $("dlDeleteConfirm").style.display = "none";
  });

  $("dlDeleteYesBtn").addEventListener("click", async () => {
    const fname = $("dlDeleteBtn").getAttribute("data-dl-filename");
    if (!fname) return;
    const btn = $("dlDeleteYesBtn");
    btn.disabled = true;
    btn.textContent = "Deleting…";
    try {
      await fetch("/api/models/delete_part", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: fname }),
      });
      toast(`Deleted partial download (${dlLastSizeGb.toFixed(2)} GB freed).`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Delete";
      $("dlDeleteConfirm").style.display = "none";
      loadModels({ forceRender: true });
    }
  });
}
