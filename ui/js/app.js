// App entrypoint: startup wiring, sidebar overhaul, Recent Chats search/grouping/rename,
// bottom health strip drawer, ETag-aware status polling, visibility handling, and Escape stack.

import {
  $,
  state,
  escapeHtml,
  toast,
  apiFetch,
  saveUiPrefsPartial,
  installGlobalErrorHandlers,
} from "./core.js";
import {
  configureChatCallbacks,
  initChatBindings,
  saveCurrentDraft,
  deleteDraftForChat,
  restoreDraftForCurrentChat,
  clearConversationDOM,
  loadChatById,
  sendPrompt,
  setButtonMode,
  closeAttachMenu,
  closeExportMenu,
  closeLightbox,
  getLastSentPrompt,
  autoResizeComposer,
  updateVisionWarnBar,
  updateWelcomeState,
} from "./chat.js";
import {
  configureVoiceCallbacks,
  initVoiceBindings,
  updateVoiceSettings,
  onAssistantToken,
  onAssistantDone,
  onAssistantError,
  isCallActive,
  hangUp,
} from "./voice.js";
import {
  configureModelsCallbacks,
  initModelsBindings,
  loadSettings,
  loadModels,
  openModelsTab,
  closeSettingsModal,
  closeModelSwitcherMenu,
  handleModelsVisibilityChange,
} from "./models.js";

const PARAM_PRESETS = {
  precise: { temperature: 0.2, max_tokens: 400 },
  balanced: { temperature: 0.7, max_tokens: 600 },
  creative: { temperature: 1.0, max_tokens: 800 },
};

const PENCIL_SVG = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4 12.5-12.5z"/></svg>`;

let statusTimer = null;
let sliderSaveTimer = null;
let latestChatsCache = [];
let pendingDelete = null;
let chatSearchQuery = "";
let renamingChatId = null;

function scheduleSliderSave() {
  if (sliderSaveTimer) clearTimeout(sliderSaveTimer);
  sliderSaveTimer = setTimeout(() => {
    saveUiPrefsPartial({
      max_tokens: Number($("maxTokensRange").value),
      temperature: Number($("tempRange").value),
    });
  }, 450);
}

function syncActiveParamPreset() {
  const temp = Number($("tempRange").value);
  let matched = null;
  if (Math.abs(temp - PARAM_PRESETS.precise.temperature) <= 0.1) matched = "precise";
  else if (Math.abs(temp - PARAM_PRESETS.balanced.temperature) <= 0.15) matched = "balanced";
  else if (Math.abs(temp - PARAM_PRESETS.creative.temperature) <= 0.15) matched = "creative";
  document.querySelectorAll("[data-param-preset]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-param-preset") === matched);
  });
}

function updateStatusUI(data) {
  state.engineStatus = data.status || "loading";
  const statusPill = $("statusPill");
  const statusText = $("statusText");
  const modelNameBadge = $("modelNameBadge");
  const deviceBadge = $("deviceBadge");
  const composerStatus = $("composerStatus");
  const liveSpeedBadge = $("liveSpeedBadge");

  statusPill.className = `status-pill ${state.engineStatus}`;
  statusText.textContent = state.engineStatus;

  if (data.model_name) {
    state.modelName = data.model_name;
    modelNameBadge.textContent = data.model_name;
    const promptInput = $("promptInput");
    if (promptInput) {
      promptInput.placeholder = data.supports_vision
        ? `Message ${data.model_name} (supports photos)... (Enter to send, Shift+Enter for new line)`
        : `Message ${data.model_name}... (Enter to send, Shift+Enter for new line)`;
    }
  }
  if (data.supports_vision === true) {
    deviceBadge.textContent = "VISION";
  } else if (data.device) {
    deviceBadge.textContent = String(data.device).toUpperCase();
  }
  if (typeof data.supports_vision === "boolean") {
    state.supportsVision = data.supports_vision;
    updateVisionWarnBar();
  } else if (typeof data.vision === "boolean") {
    state.supportsVision = data.vision;
    updateVisionWarnBar();
  }

  if (state.engineStatus === "loading") {
    composerStatus.textContent = "Loading 3-Tier model & shared trunk onto GPU...";
    liveSpeedBadge.textContent = "Loading...";
    if (!state.isGenerating) $("sendBtn").disabled = true;
  } else if (state.engineStatus === "error") {
    composerStatus.textContent = data.error || "Failed to load model.";
    liveSpeedBadge.textContent = "Error";
    if (!state.isGenerating) $("sendBtn").disabled = true;
  } else if (state.engineStatus === "generating") {
    composerStatus.textContent = "Generating response...";
  } else {
    composerStatus.textContent = "Model ready • Shift+Enter for new line";
    if (!state.isGenerating) {
      setButtonMode("send");
      if (liveSpeedBadge.textContent === "Loading...") {
        liveSpeedBadge.textContent = "Ready";
      }
    }
  }

  const hw = data.hardware || {};
  let stripVramText = "VRAM —";
  if (typeof hw.total_vram_gb === "number" && hw.total_vram_gb > 0) {
    const usedVram = Math.max(0, hw.total_vram_gb - (hw.free_vram_gb ?? 0));
    const allocVram = typeof hw.vram_alloc_gb === "number" ? hw.vram_alloc_gb : usedVram;
    $("vramStat").textContent = `${allocVram.toFixed(2)} / ${hw.total_vram_gb.toFixed(1)} GB`;
    const pct = Math.min(100, (usedVram / hw.total_vram_gb) * 100);
    $("vramBar").style.width = `${pct.toFixed(1)}%`;
    stripVramText = `VRAM ${allocVram.toFixed(1)}G`;
  } else {
    $("vramStat").textContent = "CPU Mode";
    $("vramBar").style.width = "0%";
    stripVramText = "CPU";
  }

  const ctx = data.context_tokens || 0;
  const maxCtx = data.max_context_tokens || 3500;
  $("ctxStat").textContent = `${ctx} / ${maxCtx} tok`;
  $("ctxBar").style.width = `${Math.min(100, (ctx / maxCtx) * 100).toFixed(1)}%`;

  let stripRamText = "RAM —";
  if (data.tiers) {
    const t = data.tiers;
    const total = Math.max(1, t.total_experts || 1);
    $("totalExpertsLabel").textContent = `${t.total_experts} exp`;
    $("hotStat").textContent = `${t.hot_count} (${t.hot_vram_mb.toFixed(0)} MB)`;
    $("warmStat").textContent = `${t.warm_count} (${t.warm_ram_mb.toFixed(0)} MB)`;
    $("coldStat").textContent = `${t.cold_count} (${t.cold_ssd_mb.toFixed(0)} MB)`;
    $("segHot").style.width = `${(t.hot_count / total * 100).toFixed(1)}%`;
    $("segWarm").style.width = `${(t.warm_count / total * 100).toFixed(1)}%`;
    $("segCold").style.width = `${(t.cold_count / total * 100).toFixed(1)}%`;
    stripRamText = `RAM ${(t.warm_ram_mb / 1024).toFixed(1)}G`;
  } else if (typeof hw.free_ram_gb === "number") {
    stripRamText = `RAM ${hw.free_ram_gb.toFixed(1)}G free`;
  }

  $("stripVram").textContent = stripVramText;
  $("stripRam").textContent = stripRamText;
  $("stripCtx").textContent = `Ctx ${ctx}`;

  const profileWrap = $("profileWrap");
  const profs = data.profiles || {};
  const keys = Object.keys(profs);
  if (keys.length === 0) {
    profileWrap.innerHTML = `<span class="mem-empty">No learned profiles yet.</span>`;
  } else {
    profileWrap.innerHTML = keys.map((cat) => {
      const p = profs[cat];
      return `<span class="profile-chip">${escapeHtml(cat.toUpperCase())} · ${p.samples}s (${p.active_experts})</span>`;
    }).join("");
  }
}

function scheduleStatusPoll(delayMs) {
  if (statusTimer) {
    clearTimeout(statusTimer);
    statusTimer = null;
  }
  if (document.hidden) return;
  statusTimer = setTimeout(fetchStatus, delayMs);
}

async function fetchStatus() {
  try {
    const result = await apiFetch("/api/status", { etagKey: "status" });
    if (!result.ok || !result.data) {
      scheduleStatusPoll(4000);
      return;
    }
    if (!result.notModified) {
      updateStatusUI(result.data);
    }
    scheduleStatusPoll(result.data.status === "loading" ? 1500 : 5000);
  } catch {
    scheduleStatusPoll(4000);
  }
}

function renderMemory(facts) {
  const memList = $("memList");
  if (!facts || facts.length === 0) {
    memList.innerHTML = `<div class="mem-empty">No saved memories yet.</div>`;
    return;
  }
  memList.innerHTML = facts.map((f) => `
    <div class="mem-item">
      <span class="mem-cat">${escapeHtml(f.category || "note")}</span>
      <span class="mem-text">${escapeHtml(f.text || "")}</span>
      <button class="mem-del" type="button" data-forget="${escapeHtml(f.text || "")}" title="Forget">&times;</button>
    </div>
  `).join("");
}

async function fetchMemory() {
  try {
    const res = await fetch("/api/memory", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    renderMemory(data.facts || []);
  } catch {
    // Ignore transient memory fetch failure
  }
}

function parseChatTimestamp(updatedAt) {
  if (!updatedAt) return null;
  const isoLike = String(updatedAt).replace(" ", "T");
  const d = new Date(isoLike);
  if (!Number.isNaN(d.getTime())) return d;
  return null;
}

function getDateBucket(updatedAt) {
  const d = parseChatTimestamp(updatedAt);
  if (!d) return "Older";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfChatDay = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const diffDays = Math.round((startOfToday - startOfChatDay) / 86400000);
  if (diffDays <= 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  if (diffDays <= 7) return "Previous 7 days";
  return "Older";
}

function renderRecentChats(chats, currentId) {
  latestChatsCache = (chats || []).slice();
  state.activeChatId = currentId || null;

  const recentChatsList = $("recentChatsList");
  const recentChatsCount = $("recentChatsCount");

  let visible = pendingDelete
    ? latestChatsCache.filter((c) => c.id !== pendingDelete.id)
    : latestChatsCache;

  const q = chatSearchQuery.trim().toLowerCase();
  if (q) {
    visible = visible.filter((c) => {
      const hay = `${c.title || ""} ${c.preview || ""}`.toLowerCase();
      return hay.includes(q);
    });
  }

  recentChatsCount.textContent = String(visible.length);
  if (visible.length === 0) {
    recentChatsList.innerHTML = q
      ? `<div class="mem-empty" style="padding:6px;">No chats match "${escapeHtml(chatSearchQuery.trim())}".</div>`
      : `<div class="mem-empty" style="padding:6px;">No recent chats yet.</div>`;
    return;
  }

  const bucketOrder = ["Today", "Yesterday", "Previous 7 days", "Older"];
  const groups = new Map(bucketOrder.map((b) => [b, []]));
  for (const c of visible) {
    const b = getDateBucket(c.updated_at);
    groups.get(b).push(c);
  }

  let html = "";
  for (const bucket of bucketOrder) {
    const items = groups.get(bucket);
    if (!items || items.length === 0) continue;
    html += `<div class="chat-group-label">${bucket}</div>`;
    html += items.map((c) => {
      const isAct = c.id === state.activeChatId;
      const isRenaming = c.id === renamingChatId;
      const shortDate = (c.updated_at || "").slice(5, 16).replace(" ", " · ");
      const turns = Math.max(1, Math.round((c.message_count || 0) / 2));
      const titleHtml = isRenaming
        ? `<input class="chat-rename-input" type="text" maxlength="120" data-rename-input="${escapeHtml(c.id)}" value="${escapeHtml(c.title || "Untitled Chat")}" aria-label="Rename chat" />`
        : `<span class="chat-item-title" data-chat-title="${escapeHtml(c.id)}">${escapeHtml(c.title || "Untitled Chat")}</span>`;
      return `
        <div class="chat-item ${isAct ? "active" : ""}" data-load-chat="${escapeHtml(c.id)}" title="${escapeHtml(c.preview || c.title || "Chat")}">
          <div class="chat-item-main">
            ${titleHtml}
            <span class="chat-item-meta">${turns} turn${turns === 1 ? "" : "s"}${shortDate ? ` · ${escapeHtml(shortDate)}` : ""}</span>
          </div>
          <div class="chat-item-actions">
            <button class="chat-item-act" type="button" data-rename-chat="${escapeHtml(c.id)}" title="Rename chat" aria-label="Rename chat">${PENCIL_SVG}</button>
            <button class="chat-item-act del" type="button" data-del-chat="${escapeHtml(c.id)}" title="Delete chat" aria-label="Delete chat">&times;</button>
          </div>
        </div>
      `;
    }).join("");
  }

  recentChatsList.innerHTML = html;

  if (renamingChatId) {
    const input = recentChatsList.querySelector(`[data-rename-input="${CSS.escape(renamingChatId)}"]`);
    if (input) {
      input.focus();
      input.select();
    }
  }
}

async function finishInlineRename(chatId, newTitle) {
  if (!renamingChatId || renamingChatId !== chatId) return;
  const trimmed = String(newTitle || "").trim();
  const original = latestChatsCache.find((c) => c.id === chatId)?.title || "";
  renamingChatId = null;
  if (!trimmed || trimmed === original) {
    renderRecentChats(latestChatsCache, state.activeChatId);
    return;
  }
  try {
    const res = await fetch("/api/chats/rename", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: chatId, title: trimmed }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false) {
      toast(data.error || "Could not rename chat.", { type: "error" });
      renderRecentChats(latestChatsCache, state.activeChatId);
      return;
    }
    renderRecentChats(data.chats || latestChatsCache, data.active_chat_id || state.activeChatId);
  } catch {
    toast("Could not rename chat.", { type: "error" });
    renderRecentChats(latestChatsCache, state.activeChatId);
  }
}

async function commitPendingDelete() {
  if (!pendingDelete) return;
  const { id, timer, dismissToast } = pendingDelete;
  pendingDelete = null;
  if (timer) clearTimeout(timer);
  if (typeof dismissToast === "function") dismissToast();
  try {
    const res = await fetch("/api/chats/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.reset_active) {
        clearConversationDOM();
        $("liveSpeedBadge").textContent = "Ready";
        deleteDraftForChat(id);
      }
      renderRecentChats(data.chats || [], data.active_chat_id);
      fetchStatus();
    }
  } catch {
    // Ignore transient delete failure
  }
}

async function fetchChats() {
  try {
    const res = await fetch("/api/chats", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    renderRecentChats(data.chats || [], data.active_chat_id);
  } catch {
    // Ignore transient chats fetch failure
  }
}

function initSidebarAndControls() {
  const sidebar = $("sidebar");
  const toggleSidebarBtn = $("toggleSidebarBtn");
  const sidebarBottom = $("sidebarBottom");
  const healthStripBtn = $("healthStripBtn");
  const chatSearchInput = $("chatSearchInput");
  const chatSearchClearBtn = $("chatSearchClearBtn");
  const recentChatsList = $("recentChatsList");
  const newChatBtn = $("newChatBtn");
  const maxTokensRange = $("maxTokensRange");
  const maxTokensVal = $("maxTokensVal");
  const tempRange = $("tempRange");
  const tempVal = $("tempVal");
  const memForm = $("memForm");
  const memInput = $("memInput");
  const memList = $("memList");
  const clearMemBtn = $("clearMemBtn");

  toggleSidebarBtn.addEventListener("click", () => {
    const collapsed = sidebar.classList.toggle("collapsed");
    saveUiPrefsPartial({ sidebar_collapsed: collapsed });
  });

  // Compact bottom health strip drawer toggle (collapsed by default)
  healthStripBtn.addEventListener("click", () => {
    const isOpen = sidebarBottom.classList.toggle("open");
    healthStripBtn.setAttribute("aria-expanded", String(isOpen));
  });

  document.querySelectorAll(".drawer-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const name = tab.getAttribute("data-drawer-tab");
      document.querySelectorAll(".drawer-tab").forEach((t) => {
        const isAct = t === tab;
        t.classList.toggle("active", isAct);
        t.setAttribute("aria-selected", String(isAct));
      });
      document.querySelectorAll(".drawer-pane").forEach((p) => {
        p.classList.toggle("active", p.id === `drawer-${name}`);
      });
    });
  });

  // Parameter presets & sliders
  $("paramPresetGrid").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-param-preset]");
    if (!btn) return;
    const presetKey = btn.getAttribute("data-param-preset");
    const preset = PARAM_PRESETS[presetKey];
    if (!preset) return;
    tempRange.value = String(preset.temperature);
    tempVal.textContent = preset.temperature.toFixed(2);
    maxTokensRange.value = String(preset.max_tokens);
    maxTokensVal.textContent = String(preset.max_tokens);
    syncActiveParamPreset();
    scheduleSliderSave();
  });

  maxTokensRange.addEventListener("input", () => {
    maxTokensVal.textContent = maxTokensRange.value;
    scheduleSliderSave();
  });
  tempRange.addEventListener("input", () => {
    tempVal.textContent = Number(tempRange.value).toFixed(2);
    syncActiveParamPreset();
    scheduleSliderSave();
  });

  // Instant chat search
  chatSearchInput.addEventListener("input", () => {
    chatSearchQuery = chatSearchInput.value;
    chatSearchClearBtn.classList.toggle("show", chatSearchQuery.length > 0);
    renderRecentChats(latestChatsCache, state.activeChatId);
  });
  chatSearchClearBtn.addEventListener("click", () => {
    chatSearchQuery = "";
    chatSearchInput.value = "";
    chatSearchClearBtn.classList.remove("show");
    renderRecentChats(latestChatsCache, state.activeChatId);
    chatSearchInput.focus();
  });

  // Recent chats interactions: click load, rename (pencil or dblclick), delete with Undo
  recentChatsList.addEventListener("dblclick", (e) => {
    const titleEl = e.target.closest("[data-chat-title]");
    if (!titleEl) return;
    e.stopPropagation();
    renamingChatId = titleEl.getAttribute("data-chat-title");
    renderRecentChats(latestChatsCache, state.activeChatId);
  });

  recentChatsList.addEventListener("keydown", (e) => {
    const input = e.target.closest("[data-rename-input]");
    if (!input) return;
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter") {
      e.preventDefault();
      finishInlineRename(input.getAttribute("data-rename-input"), input.value);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      renamingChatId = null;
      renderRecentChats(latestChatsCache, state.activeChatId);
    }
  });

  recentChatsList.addEventListener("focusout", (e) => {
    const input = e.target.closest("[data-rename-input]");
    if (!input) return;
    finishInlineRename(input.getAttribute("data-rename-input"), input.value);
  });

  recentChatsList.addEventListener("click", async (e) => {
    if (e.target.closest("[data-rename-input]")) {
      e.stopPropagation();
      return;
    }
    const renameBtn = e.target.closest("[data-rename-chat]");
    if (renameBtn) {
      e.stopPropagation();
      renamingChatId = renameBtn.getAttribute("data-rename-chat");
      renderRecentChats(latestChatsCache, state.activeChatId);
      return;
    }
    if (state.isGenerating) {
      toast("Stop generation before switching or deleting chats.", { type: "warn" });
      return;
    }
    const delBtn = e.target.closest("[data-del-chat]");
    if (delBtn) {
      e.stopPropagation();
      const id = delBtn.getAttribute("data-del-chat");
      const targetChat = latestChatsCache.find((c) => c.id === id);
      if (pendingDelete) await commitPendingDelete();
      const wasActive = id === state.activeChatId;
      const dismissToast = toast(
        `Deleted "${targetChat?.title || "Chat"}"`,
        {
          actionLabel: "Undo",
          durationMs: 8500,
          onAction: () => {
            if (pendingDelete && pendingDelete.id === id) {
              clearTimeout(pendingDelete.timer);
              pendingDelete = null;
              renderRecentChats(latestChatsCache, state.activeChatId);
            }
          },
        }
      );
      const timer = setTimeout(() => { commitPendingDelete(); }, 8500);
      pendingDelete = { id, timer, dismissToast, wasActive };
      renderRecentChats(latestChatsCache, state.activeChatId);
      return;
    }
    const row = e.target.closest("[data-load-chat]");
    if (!row) return;
    await loadChatById(row.getAttribute("data-load-chat"));
  });

  newChatBtn.addEventListener("click", async () => {
    if (state.isGenerating) return;
    saveCurrentDraft();
    await fetch("/api/clear", { method: "POST" });
    state.activeChatId = null;
    clearConversationDOM();
    restoreDraftForCurrentChat();
    $("liveSpeedBadge").textContent = "Ready";
    fetchChats();
    fetchStatus();
  });

  // Long-Term Memory CRUD
  memForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = memInput.value.trim();
    if (!text || state.isGenerating) return;
    const res = await fetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, category: "note" }),
    });
    if (res.ok) {
      const data = await res.json();
      memInput.value = "";
      renderMemory(data.facts || []);
      fetchStatus();
    }
  });

  memList.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-forget]");
    if (!btn || state.isGenerating) return;
    const target = btn.getAttribute("data-forget");
    const res = await fetch("/api/memory/forget", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target }),
    });
    if (res.ok) {
      const data = await res.json();
      renderMemory(data.facts || []);
      fetchStatus();
    }
  });

  clearMemBtn.addEventListener("click", async () => {
    if (state.isGenerating) return;
    const res = await fetch("/api/memory/forget", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target: "all" }),
    });
    if (res.ok) {
      const data = await res.json();
      renderMemory(data.facts || []);
      fetchStatus();
    }
  });

  window.addEventListener("beforeunload", () => {
    if (pendingDelete && navigator.sendBeacon) {
      const blob = new Blob([JSON.stringify({ id: pendingDelete.id })], { type: "application/json" });
      navigator.sendBeacon("/api/chats/delete", blob);
    }
  });
}

function initGlobalEscapeAndVisibility() {
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
    const inEditable = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || !!(e.target && e.target.isContentEditable);

    // ArrowUp when #promptInput is focused and empty: recall last sent user prompt
    if (e.key === "ArrowUp" && e.target === $("promptInput") && !$("promptInput").value) {
      const prev = getLastSentPrompt();
      if (prev) {
        e.preventDefault();
        const pi = $("promptInput");
        pi.value = prev;
        autoResizeComposer();
        try { pi.setSelectionRange(prev.length, prev.length); } catch { /* ignore */ }
      }
      return;
    }

    // Global Ctrl/Meta shortcuts
    if ((e.ctrlKey || e.metaKey) && !e.altKey) {
      const key = (e.key || "").toLowerCase();
      if (key === "k") {
        e.preventDefault();
        const sidebar = $("sidebar");
        if (sidebar && sidebar.classList.contains("collapsed")) {
          sidebar.classList.remove("collapsed");
          saveUiPrefsPartial({ sidebar_collapsed: false });
        }
        const searchEl = $("chatSearchInput");
        if (searchEl) {
          searchEl.focus();
          searchEl.select();
        }
        return;
      }
      if (!inEditable) {
        if (key === "n") {
          e.preventDefault();
          $("newChatBtn")?.click();
          return;
        }
        if (key === "b") {
          e.preventDefault();
          $("toggleSidebarBtn")?.click();
          return;
        }
        if (key === "m") {
          e.preventDefault();
          $("callBtn")?.click();
          return;
        }
      }
    }

    if (e.key !== "Escape") return;
    // Unified Escape priority stack: lightbox -> popovers -> inline rename -> settings modal -> stop generation
    if ($("imageLightbox").classList.contains("open")) {
      closeLightbox();
      return;
    }
    if ($("modelSwitcherMenu").classList.contains("open")) {
      closeModelSwitcherMenu();
      return;
    }
    if ($("exportChatMenu")?.classList.contains("open")) {
      closeExportMenu();
      return;
    }
    if ($("attachMenu").classList.contains("open")) {
      closeAttachMenu();
      return;
    }
    if (renamingChatId) {
      renamingChatId = null;
      renderRecentChats(latestChatsCache, state.activeChatId);
      return;
    }
    if ($("settingsModal").classList.contains("open")) {
      closeSettingsModal();
      return;
    }
    if (isCallActive()) {
      hangUp();
      return;
    }
    if (state.isGenerating) {
      fetch("/api/stop", { method: "POST" }).catch(() => {});
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (statusTimer) {
        clearTimeout(statusTimer);
        statusTimer = null;
      }
    } else {
      fetchStatus();
    }
    handleModelsVisibilityChange();
  });
}

function bootstrap() {
  installGlobalErrorHandlers();

  configureChatCallbacks({
    fetchStatus,
    fetchMemory,
    fetchChats,
    onOpenRecommendedModels: () => openModelsTab({ scrollToRecommended: true, triggerEl: $("firstRunDownloadBtn") }),
    onVoiceToken: (delta) => onAssistantToken(delta),
    onVoiceDone: (reply, stopped) => onAssistantDone(reply, stopped),
    onVoiceError: (msg) => onAssistantError(msg),
  });

  configureVoiceCallbacks({
    onSubmitTranscript: (text) => sendPrompt({ userText: text, attached: [], prompt: text, fromVoice: true }),
    onStopGeneration: () => fetch("/api/stop", { method: "POST" }).catch(() => {}),
    isGenerating: () => state.isGenerating,
    isModelReady: () => state.engineStatus === "ready",
  });

  configureModelsCallbacks({
    fetchStatus,
    onVisionModelsChange: () => updateVisionWarnBar(),
    onSettingsLoaded: (s) => {
      updateVoiceSettings(s);
      if (typeof s.sidebar_collapsed === "boolean") {
        $("sidebar").classList.toggle("collapsed", s.sidebar_collapsed);
      }
      if (typeof s.max_tokens === "number") {
        $("maxTokensRange").value = String(s.max_tokens);
        $("maxTokensVal").textContent = String(s.max_tokens);
      }
      if (typeof s.temperature === "number") {
        $("tempRange").value = String(s.temperature);
        $("tempVal").textContent = Number(s.temperature).toFixed(2);
      }
      syncActiveParamPreset();
    },
    onModelsCountChange: (count) => {
      updateWelcomeState(count);
    },
  });

  initSidebarAndControls();
  initChatBindings();
  initModelsBindings();
  initVoiceBindings();
  initGlobalEscapeAndVisibility();

  loadSettings();
  fetchStatus();
  fetchMemory();
  fetchChats();
  loadModels();
}

bootstrap();
