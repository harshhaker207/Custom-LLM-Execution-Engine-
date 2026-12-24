// Voice / Call LLM controller: mic capture (MediaRecorder), Web Audio AnalyserNode VAD,
// STT via POST /api/stt, sentence-by-sentence TTS queue via POST /api/tts with browser
// Web Speech API fallback, barge-in interruption, mute, and clean resource teardown.

import { $, toast, arrayBufferToBase64 } from "./core.js";

const DEFAULT_VOICE_SETTINGS = {
  voice_stt_model: "base.en",
  voice_tts_backend: "auto",
  voice_tts_voice: "",
  voice_tts_speed: 1.0,
  voice_auto_send: true,
  voice_barge_in: true,
  voice_silence_ms: 1100,
};

const VAD_MIN_SPEECH_RMS = 0.022;
const VAD_MAX_SPEECH_RMS = 0.08;
const VAD_MIN_SILENCE_RMS = 0.012;
const VAD_MAX_SILENCE_RMS = 0.05;
const VAD_BARGE_IN_RMS = 0.06;
const VAD_MIN_SPEECH_MS = 220;
const VAD_BARGE_IN_HOLD_MS = 280;
const VAD_NOISE_EMA_ALPHA = 0.04;
const VAD_NOISE_FLOOR_INIT = 0.008;
const VAD_NOISE_FLOOR_MIN = 0.002;
const VAD_NOISE_FLOOR_MAX = 0.03;
const MAX_RECORD_MS = 90000;
const FIRST_CLAUSE_MIN_CHARS = 40;

const EMOJI_SPEECH_MAP = [
  [/[\u{1F602}\u{1F923}]/gu, " haha "],
  [/\u{1F60A}/gu, " warm smile "],
  [/\u2764\uFE0F?/gu, " love "],
  [/\u{1F914}/gu, " hmm "],
  [/[\u{1F622}\u{1F62D}]/gu, " sad "],
  [/\u{1F621}/gu, " frustrated "],
  [/\u{1F644}/gu, " sighs "],
  [/\u{1F631}/gu, " oh no "],
  [/\u{1F44D}/gu, " nice "],
  [/\u{1F525}/gu, " awesome "],
  [/[\u{1F389}\u{1F973}]/gu, " yay "],
  [/\u{1F44B}/gu, " hey "],
  [/\u{1F64F}/gu, " thanks "],
  [/\u{1F480}/gu, " dead "],
  [/\u{1F92F}/gu, " mind blown "],
  [/\u{1F605}/gu, " awkward laugh "],
];

let voiceSettings = { ...DEFAULT_VOICE_SETTINGS };
let callbacks = {
  onSubmitTranscript: () => {},
  onStopGeneration: () => {},
  isGenerating: () => false,
  isModelReady: () => false,
};

let callActive = false;
let callState = "idle"; // idle | listening | transcribing | thinking | speaking | muted | error
let isMuted = false;
let mediaStream = null;
let audioCtx = null;
let analyser = null;
let vadRafId = null;
let vadBuffer = null;
let mediaRecorder = null;
let recordedChunks = [];
let chosenMimeType = "";
let chosenExt = ".webm";
let isRecording = false;
let speechDetected = false;
let speechStartMs = 0;
let silenceStartMs = 0;
let bargeInStartMs = 0;
let noiseFloorRms = VAD_NOISE_FLOOR_INIT;
let maxRecordTimer = null;
let discardNextRecording = false;

let sttAbort = null;
let ttsAbort = null;
let prefetchedTts = null;
let currentAudio = null;
let currentAudioUrl = null;
let isPlayingTts = false;
let ttsQueue = [];
let streamFinished = false;
let isFirstTtsChunk = true;
let sentenceBuffer = "";
let assistantPreviewText = "";
let fallbackNotified = false;
let resumeAfterStt = false;
let callSessionId = 0;

export function configureVoiceCallbacks(cbs) {
  callbacks = { ...callbacks, ...cbs };
}

export function updateVoiceSettings(partial) {
  if (!partial || typeof partial !== "object") return;
  const next = { ...voiceSettings };
  if (typeof partial.voice_stt_model === "string") next.voice_stt_model = partial.voice_stt_model;
  if (typeof partial.voice_tts_backend === "string") next.voice_tts_backend = partial.voice_tts_backend;
  if (typeof partial.voice_tts_voice === "string") next.voice_tts_voice = partial.voice_tts_voice;
  if (typeof partial.voice_tts_speed === "number" && Number.isFinite(partial.voice_tts_speed)) {
    next.voice_tts_speed = Math.min(2.0, Math.max(0.5, partial.voice_tts_speed));
  }
  if (typeof partial.voice_auto_send === "boolean") next.voice_auto_send = partial.voice_auto_send;
  if (typeof partial.voice_barge_in === "boolean") next.voice_barge_in = partial.voice_barge_in;
  if (typeof partial.voice_silence_ms === "number" && Number.isFinite(partial.voice_silence_ms)) {
    next.voice_silence_ms = Math.min(4000, Math.max(400, Math.round(partial.voice_silence_ms)));
  }
  voiceSettings = next;
}

export function getVoiceSettings() {
  return { ...voiceSettings };
}

export function isCallActive() {
  return callActive;
}

export async function fetchVoiceStatus() {
  try {
    const res = await fetch("/api/voice/status", { cache: "no-store" });
    if (!res.ok) return null;
    const data = await res.json();
    if (data && data.settings) {
      updateVoiceSettings(data.settings);
    }
    return data;
  } catch {
    return null;
  }
}

function setOverlayState(nextState, subText = "") {
  callState = nextState;
  const overlay = $("voice-call-overlay");
  const orb = $("voiceOrb");
  const label = $("voiceStateLabel");
  const sub = $("voiceStateSub");
  const sendBtn = $("voiceSendNowBtn");
  const interruptBtn = $("voiceInterruptBtn");

  if (overlay) {
    overlay.setAttribute("data-voice-state", nextState);
  }
  if (orb) {
    orb.className = `voice-orb ${nextState}`;
    if (nextState !== "listening" && nextState !== "speaking") {
      orb.style.setProperty("--voice-level", "0");
    }
  }
  const labels = {
    idle: "Ready",
    listening: "Listening",
    transcribing: "Transcribing",
    thinking: "Thinking",
    speaking: "Speaking",
    muted: "Muted",
    error: "Error",
  };
  if (label) label.textContent = labels[nextState] || nextState;
  if (sub && subText !== null) sub.textContent = subText;

  if (sendBtn) {
    sendBtn.disabled = !(nextState === "listening" && isRecording);
  }
  if (interruptBtn) {
    interruptBtn.disabled = !(nextState === "speaking" || nextState === "thinking" || isPlayingTts || callbacks.isGenerating());
  }
}

function setTranscriptPreview(userText, assistantText) {
  const userEl = $("voiceUserTranscript");
  const asstEl = $("voiceAssistantTranscript");
  if (userEl && userText !== undefined) {
    userEl.textContent = userText || "Speak naturally — I'm listening…";
    userEl.classList.toggle("placeholder", !userText);
  }
  if (asstEl && assistantText !== undefined) {
    asstEl.textContent = assistantText || "—";
    asstEl.classList.toggle("placeholder", !assistantText);
  }
}

function setBackendBadge(text) {
  const badge = $("voiceBackendBadge");
  if (!badge) return;
  badge.textContent = text || "AUTO";
}

function detectRecorderFormat() {
  if (typeof MediaRecorder === "undefined") {
    return { mimeType: "", ext: ".webm" };
  }
  const candidates = [
    { mimeType: "audio/webm;codecs=opus", ext: ".webm" },
    { mimeType: "audio/webm", ext: ".webm" },
    { mimeType: "audio/ogg;codecs=opus", ext: ".ogg" },
    { mimeType: "audio/ogg", ext: ".ogg" },
  ];
  for (const c of candidates) {
    if (typeof MediaRecorder.isTypeSupported === "function" && MediaRecorder.isTypeSupported(c.mimeType)) {
      return c;
    }
  }
  return { mimeType: "", ext: ".webm" };
}

function stripMarkdownForSpeech(text) {
  if (!text) return "";
  let cleaned = String(text)
    .replace(/```[\s\S]*?```/g, " Code block omitted. ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/[*_~]+/g, "");
  for (const [pattern, replacement] of EMOJI_SPEECH_MAP) {
    cleaned = cleaned.replace(pattern, replacement);
  }
  return cleaned
    .replace(/[\p{Extended_Pictographic}\p{Emoji_Presentation}\u200D\uFE0E\uFE0F]/gu, "")
    .replace(/\s+/g, " ")
    .trim();
}

function extractSentences(buffer) {
  const sentences = [];
  let rest = buffer;
  const regex = /([\s\S]*?[.!?])(?:\s+|$)/;
  while (true) {
    const match = regex.exec(rest);
    if (!match) break;
    const candidate = match[1].trim();
    const after = rest.slice(match[0].length);
    // Avoid splitting on common abbreviations or decimals when more text is coming
    if (/\b(?:e\.g|i\.e|Mr|Mrs|Ms|Dr|Prof|St|vs|etc)\.$/i.test(candidate) && after.length < 4) {
      break;
    }
    if (candidate.length >= 12) {
      sentences.push(candidate);
      isFirstTtsChunk = false;
      rest = after;
    } else if (after.length > 0 && sentences.length > 0) {
      sentences[sentences.length - 1] += " " + candidate;
      rest = after;
    } else {
      break;
    }
  }
  // Split long newline-delimited paragraphs too
  const nlIdx = rest.indexOf("\n\n");
  if (nlIdx !== -1 && nlIdx >= 12) {
    sentences.push(rest.slice(0, nlIdx).trim());
    isFirstTtsChunk = false;
    rest = rest.slice(nlIdx + 2);
  }
  // For faster TTFA, split the very first chunk of a turn on a clause boundary once >= 40 chars
  if (isFirstTtsChunk && sentences.length === 0 && rest.length >= FIRST_CLAUSE_MIN_CHARS) {
    const clauseMatch = /^([\s\S]{40,}?[,;:])\s+([\s\S]*)$/.exec(rest);
    if (clauseMatch) {
      const clause = clauseMatch[1].trim();
      if (clause.length >= FIRST_CLAUSE_MIN_CHARS) {
        sentences.push(clause);
        isFirstTtsChunk = false;
        rest = clauseMatch[2];
      }
    }
  }
  return { sentences, rest };
}

function getVadThresholds() {
  const speechThreshold = Math.min(
    VAD_MAX_SPEECH_RMS,
    Math.max(VAD_MIN_SPEECH_RMS, noiseFloorRms * 2.8 + 0.008)
  );
  const silenceThreshold = Math.min(
    VAD_MAX_SILENCE_RMS,
    Math.max(VAD_MIN_SILENCE_RMS, noiseFloorRms * 1.6 + 0.004)
  );
  const bargeInThreshold = Math.min(
    0.12,
    Math.max(VAD_BARGE_IN_RMS, speechThreshold * 1.9)
  );
  return { speechThreshold, silenceThreshold, bargeInThreshold };
}

function sendServerVoiceCancel() {
  try {
    fetch("/api/voice/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }).catch(() => {});
  } catch {
    // Ignore cancel errors
  }
}

function computeRms() {
  if (!analyser || !vadBuffer) return 0;
  analyser.getByteTimeDomainData(vadBuffer);
  let sumSq = 0;
  for (let i = 0; i < vadBuffer.length; i++) {
    const v = (vadBuffer[i] - 128) / 128;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq / vadBuffer.length);
}

function clearMaxRecordTimer() {
  if (maxRecordTimer) {
    clearTimeout(maxRecordTimer);
    maxRecordTimer = null;
  }
}

function startRecording() {
  if (!callActive || isMuted || !mediaStream || isRecording) return;
  if (typeof MediaRecorder === "undefined") {
    setOverlayState("error", "MediaRecorder is not supported in this browser.");
    toast("Voice recording is not supported in this browser.", { type: "error" });
    return;
  }

  recordedChunks = [];
  speechDetected = false;
  speechStartMs = 0;
  silenceStartMs = 0;
  discardNextRecording = false;

  try {
    const opts = chosenMimeType ? { mimeType: chosenMimeType } : undefined;
    mediaRecorder = new MediaRecorder(mediaStream, opts);
  } catch {
    try {
      mediaRecorder = new MediaRecorder(mediaStream);
    } catch (err) {
      setOverlayState("error", "Could not start microphone recorder.");
      toast(`Could not start recorder: ${err}`, { type: "error" });
      return;
    }
  }

  const sessionAtStart = callSessionId;
  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) {
      recordedChunks.push(e.data);
    }
  };

  mediaRecorder.onstop = () => {
    clearMaxRecordTimer();
    isRecording = false;
    const shouldDiscard = discardNextRecording || sessionAtStart !== callSessionId || !callActive;
    discardNextRecording = false;
    const chunks = recordedChunks.slice();
    recordedChunks = [];
    if (shouldDiscard || chunks.length === 0) {
      return;
    }
    const blob = new Blob(chunks, { type: chosenMimeType || chunks[0].type || "audio/webm" });
    if (blob.size < 400) {
      setOverlayState("listening", "Audio too short — listening again…");
      if (callActive && !isMuted) startRecording();
      return;
    }
    transcribeBlob(blob, sessionAtStart);
  };

  try {
    mediaRecorder.start(200);
    isRecording = true;
    const hint = voiceSettings.voice_auto_send
      ? "Speak now — auto-sends on silence"
      : "Speak now — click Send Now when done";
    setOverlayState("listening", hint);
    maxRecordTimer = setTimeout(() => {
      if (isRecording && callActive) {
        stopRecordingAndSend();
      }
    }, MAX_RECORD_MS);
  } catch (err) {
    isRecording = false;
    setOverlayState("error", "Failed to start recording.");
    toast(`Recording error: ${err}`, { type: "error" });
  }
}

function stopRecordingAndSend() {
  clearMaxRecordTimer();
  if (!mediaRecorder || mediaRecorder.state === "inactive") {
    isRecording = false;
    return;
  }
  discardNextRecording = false;
  try {
    mediaRecorder.stop();
  } catch {
    isRecording = false;
  }
}

function cancelActiveRecording() {
  clearMaxRecordTimer();
  discardNextRecording = true;
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    try {
      mediaRecorder.stop();
    } catch {
      // Ignore recorder stop errors
    }
  }
  isRecording = false;
  recordedChunks = [];
}

async function transcribeBlob(blob, sessionAtStart) {
  if (!callActive || sessionAtStart !== callSessionId) return;
  if (!callbacks.isModelReady() && !callbacks.isGenerating()) {
    setOverlayState("error", "Model is not ready yet. Please wait for it to load.");
    toast("Wait for the model to finish loading before speaking.", { type: "warn" });
    return;
  }

  setOverlayState("transcribing", `Transcribing with ${voiceSettings.voice_stt_model}…`);
  if (sttAbort) sttAbort.abort();
  sttAbort = new AbortController();

  try {
    const buf = await blob.arrayBuffer();
    if (!callActive || sessionAtStart !== callSessionId) return;
    const audio_b64 = arrayBufferToBase64(buf);
    const res = await fetch("/api/stt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        audio_b64,
        ext: chosenExt,
        model: voiceSettings.voice_stt_model,
      }),
      signal: sttAbort.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!callActive || sessionAtStart !== callSessionId) return;

    if (!res.ok || data.ok === false) {
      const msg = data.error || `Speech-to-text failed (HTTP ${res.status})`;
      setOverlayState("error", msg);
      toast(msg, { type: "error", durationMs: 6500 });
      return;
    }

    const text = String(data.text || "").trim();
    if (!text) {
      setOverlayState("listening", "Didn't catch that — listening again…");
      if (callActive && !isMuted) startRecording();
      return;
    }

    assistantPreviewText = "";
    sentenceBuffer = "";
    isFirstTtsChunk = true;
    streamFinished = false;
    clearPrefetchedTts();
    setTranscriptPreview(text, "");
    setOverlayState("thinking", `Heard in ${Math.round(data.duration_ms || 0)} ms — thinking…`);
    callbacks.onSubmitTranscript(text);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (!callActive || sessionAtStart !== callSessionId) return;
    const msg = `STT request failed: ${err?.message || err}`;
    setOverlayState("error", msg);
    toast(msg, { type: "error", durationMs: 6000 });
  }
}

function clearPrefetchedTts() {
  if (prefetchedTts) {
    try {
      prefetchedTts.abortController.abort();
    } catch {
      // Ignore abort errors
    }
    prefetchedTts = null;
  }
}

function startTtsFetch(cleanText, sessionAtStart) {
  const abortController = new AbortController();
  const promise = (async () => {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: cleanText,
        backend: voiceSettings.voice_tts_backend,
        voice: voiceSettings.voice_tts_voice,
        speed: voiceSettings.voice_tts_speed,
      }),
      signal: abortController.signal,
    });
    const ctype = (res.headers.get("Content-Type") || "").toLowerCase();
    if (res.ok && (ctype.includes("audio/") || ctype.includes("octet-stream"))) {
      const usedBackend = res.headers.get("X-TTS-Backend") || voiceSettings.voice_tts_backend;
      const blob = await res.blob();
      return { ok: true, blob, usedBackend };
    }
    return { ok: false };
  })();
  promise.catch(() => {});
  return { cleanText, sessionId: sessionAtStart, abortController, promise };
}

function maybePrefetchNextTts(sessionAtStart) {
  if (prefetchedTts || !callActive || sessionAtStart !== callSessionId) return;
  if (voiceSettings.voice_tts_backend === "browser") return;
  while (ttsQueue.length > 0) {
    const raw = ttsQueue.shift();
    const clean = stripMarkdownForSpeech(raw);
    if (!clean) continue;
    prefetchedTts = startTtsFetch(clean, sessionAtStart);
    break;
  }
}

function stopCurrentPlayback() {
  clearPrefetchedTts();
  if (ttsAbort) {
    ttsAbort.abort();
    ttsAbort = null;
  }
  if (currentAudio) {
    try {
      currentAudio.pause();
      currentAudio.src = "";
    } catch {
      // Ignore pause errors
    }
    currentAudio = null;
  }
  if (currentAudioUrl) {
    URL.revokeObjectURL(currentAudioUrl);
    currentAudioUrl = null;
  }
  if (typeof window !== "undefined" && window.speechSynthesis) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore cancel errors
    }
  }
  isPlayingTts = false;
}

function speakWithBrowser(text, sessionAtStart) {
  return new Promise((resolve) => {
    if (
      !callActive ||
      sessionAtStart !== callSessionId ||
      typeof window === "undefined" ||
      !window.speechSynthesis
    ) {
      resolve();
      return;
    }
    try {
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = voiceSettings.voice_tts_speed || 1.0;
      if (voiceSettings.voice_tts_voice) {
        const voices = window.speechSynthesis.getVoices() || [];
        const match = voices.find((v) =>
          v.name.toLowerCase().includes(voiceSettings.voice_tts_voice.toLowerCase())
        );
        if (match) utter.voice = match;
      }
      utter.onend = () => resolve();
      utter.onerror = () => resolve();
      setBackendBadge("BROWSER");
      window.speechSynthesis.speak(utter);
    } catch {
      resolve();
    }
  });
}

async function processTtsQueue() {
  if (isPlayingTts || !callActive) return;
  if (!prefetchedTts && ttsQueue.length === 0) {
    if (streamFinished && callActive) {
      if (isMuted) {
        setOverlayState("muted", "Microphone muted — click Unmute to talk");
      } else {
        setOverlayState("listening", "Your turn — listening…");
        startRecording();
      }
    }
    return;
  }

  const sessionAtStart = callSessionId;
  let activeFetch = null;
  let cleanText = "";

  if (prefetchedTts && prefetchedTts.sessionId === sessionAtStart) {
    activeFetch = prefetchedTts;
    prefetchedTts = null;
    cleanText = activeFetch.cleanText;
  } else {
    if (prefetchedTts) clearPrefetchedTts();
    while (ttsQueue.length > 0) {
      const nextSentence = ttsQueue.shift();
      cleanText = stripMarkdownForSpeech(nextSentence);
      if (cleanText) break;
    }
    if (!cleanText) {
      processTtsQueue();
      return;
    }
  }

  isPlayingTts = true;
  if (callState !== "speaking") {
    setOverlayState("speaking", voiceSettings.voice_barge_in ? "Speaking — speak or tap Interrupt to barge in" : "Speaking…");
  }

  try {
    const useBrowserOnly = voiceSettings.voice_tts_backend === "browser";
    if (useBrowserOnly) {
      await speakWithBrowser(cleanText, sessionAtStart);
    } else {
      if (!activeFetch) {
        activeFetch = startTtsFetch(cleanText, sessionAtStart);
      }
      ttsAbort = activeFetch.abortController;
      const result = await activeFetch.promise;
      if (ttsAbort === activeFetch.abortController) {
        ttsAbort = null;
      }

      if (!callActive || sessionAtStart !== callSessionId) {
        isPlayingTts = false;
        return;
      }

      if (result.ok) {
        setBackendBadge(String(result.usedBackend).toUpperCase());
        // Double-buffer: kick off /api/tts for sentence N+1 while sentence N plays
        maybePrefetchNextTts(sessionAtStart);
        await playAudioBlob(result.blob, sessionAtStart);
      } else {
        if (!fallbackNotified) {
          fallbackNotified = true;
          toast("Local TTS unavailable — using browser voice fallback.", { type: "warn", durationMs: 4500 });
        }
        await speakWithBrowser(cleanText, sessionAtStart);
      }
    }
  } catch (err) {
    if (activeFetch && ttsAbort === activeFetch.abortController) {
      ttsAbort = null;
    }
    if (err && err.name === "AbortError") {
      isPlayingTts = false;
      return;
    }
    if (!fallbackNotified) {
      fallbackNotified = true;
      toast("TTS request failed — using browser voice fallback.", { type: "warn", durationMs: 4500 });
    }
    await speakWithBrowser(cleanText, sessionAtStart);
  }

  isPlayingTts = false;
  if (callActive && sessionAtStart === callSessionId) {
    processTtsQueue();
  }
}

function playAudioBlob(blob, sessionAtStart) {
  return new Promise((resolve) => {
    if (!callActive || sessionAtStart !== callSessionId) {
      resolve();
      return;
    }
    const url = URL.createObjectURL(blob);
    currentAudioUrl = url;
    const audio = new Audio(url);
    currentAudio = audio;

    const cleanup = () => {
      if (currentAudio === audio) currentAudio = null;
      if (currentAudioUrl === url) {
        URL.revokeObjectURL(url);
        currentAudioUrl = null;
      }
      resolve();
    };

    audio.onended = cleanup;
    audio.onerror = cleanup;
    audio.play().catch(cleanup);
  });
}

export function onAssistantToken(deltaText) {
  if (!callActive || !deltaText) return;
  assistantPreviewText += deltaText;
  sentenceBuffer += deltaText;
  const trimmedPreview = assistantPreviewText.length > 260
    ? "…" + assistantPreviewText.slice(-260)
    : assistantPreviewText;
  setTranscriptPreview(undefined, trimmedPreview);

  const { sentences, rest } = extractSentences(sentenceBuffer);
  sentenceBuffer = rest;
  if (sentences.length > 0) {
    ttsQueue.push(...sentences);
    if (isPlayingTts) {
      maybePrefetchNextTts(callSessionId);
    } else {
      processTtsQueue();
    }
  }
}

export function onAssistantDone(finalReply = "", stopped = false) {
  if (!callActive) return;
  if (finalReply && !assistantPreviewText) {
    assistantPreviewText = finalReply;
  }
  const trimmedPreview = assistantPreviewText.length > 260
    ? "…" + assistantPreviewText.slice(-260)
    : assistantPreviewText;
  setTranscriptPreview(undefined, trimmedPreview || (stopped ? "(Stopped)" : ""));

  streamFinished = true;
  if (!stopped && sentenceBuffer.trim().length > 0) {
    ttsQueue.push(sentenceBuffer.trim());
    sentenceBuffer = "";
  } else {
    sentenceBuffer = "";
  }

  if (ttsQueue.length > 0 || prefetchedTts || isPlayingTts) {
    if (isPlayingTts) {
      maybePrefetchNextTts(callSessionId);
    } else {
      processTtsQueue();
    }
  } else if (isMuted) {
    setOverlayState("muted", "Microphone muted — click Unmute to talk");
  } else {
    setOverlayState("listening", "Your turn — listening…");
    startRecording();
  }
}

export function onAssistantError(message) {
  if (!callActive) return;
  stopCurrentPlayback();
  ttsQueue = [];
  sentenceBuffer = "";
  isFirstTtsChunk = true;
  streamFinished = true;
  setOverlayState("error", message || "Assistant error");
}

function startVadLoop() {
  if (vadRafId) cancelAnimationFrame(vadRafId);
  const tick = () => {
    if (!callActive) return;
    const orb = $("voiceOrb");
    const rms = isMuted ? 0 : computeRms();
    if (orb && (callState === "listening" || callState === "speaking")) {
      const level = Math.min(1, rms * 10);
      orb.style.setProperty("--voice-level", level.toFixed(2));
    }

    const now = performance.now();
    const { speechThreshold, silenceThreshold, bargeInThreshold } = getVadThresholds();
    if (callState === "listening" && isRecording && !isMuted && voiceSettings.voice_auto_send) {
      if (rms >= speechThreshold) {
        if (!speechDetected) {
          speechStartMs = now;
          speechDetected = true;
        }
        silenceStartMs = 0;
      } else {
        if (!speechDetected) {
          noiseFloorRms = Math.min(
            VAD_NOISE_FLOOR_MAX,
            Math.max(
              VAD_NOISE_FLOOR_MIN,
              noiseFloorRms * (1 - VAD_NOISE_EMA_ALPHA) + rms * VAD_NOISE_EMA_ALPHA
            )
          );
        }
        if (speechDetected && rms < silenceThreshold) {
          const spokeLongEnough = (now - speechStartMs) >= VAD_MIN_SPEECH_MS;
          if (spokeLongEnough) {
            if (!silenceStartMs) {
              silenceStartMs = now;
            } else if ((now - silenceStartMs) >= voiceSettings.voice_silence_ms) {
              speechDetected = false;
              silenceStartMs = 0;
              stopRecordingAndSend();
            }
          }
        }
      }
    } else if (callState === "speaking" && !isMuted && voiceSettings.voice_barge_in) {
      if (rms >= bargeInThreshold) {
        if (!bargeInStartMs) {
          bargeInStartMs = now;
        } else if ((now - bargeInStartMs) >= VAD_BARGE_IN_HOLD_MS) {
          bargeInStartMs = 0;
          interruptSpeaking(true);
        }
      } else {
        bargeInStartMs = 0;
      }
    } else {
      bargeInStartMs = 0;
    }

    vadRafId = requestAnimationFrame(tick);
  };
  vadRafId = requestAnimationFrame(tick);
}

export function interruptSpeaking(resumeListening = true) {
  if (!callActive) return;
  callSessionId++;
  stopCurrentPlayback();
  sendServerVoiceCancel();
  ttsQueue = [];
  sentenceBuffer = "";
  isFirstTtsChunk = true;
  streamFinished = true;
  if (callbacks.isGenerating()) {
    callbacks.onStopGeneration();
  }
  if (resumeListening) {
    if (isMuted) {
      setOverlayState("muted", "Microphone muted — click Unmute to talk");
    } else {
      setOverlayState("listening", "Interrupted — listening…");
      startRecording();
    }
  }
}

export function toggleMute() {
  if (!callActive) return;
  isMuted = !isMuted;
  const muteBtn = $("voiceMuteBtn");
  const muteLabel = $("voiceMuteLabel");
  if (muteBtn) {
    muteBtn.classList.toggle("active", isMuted);
    muteBtn.setAttribute("aria-pressed", String(isMuted));
  }
  if (muteLabel) {
    muteLabel.textContent = isMuted ? "Unmute" : "Mute";
  }
  if (mediaStream) {
    mediaStream.getAudioTracks().forEach((t) => {
      t.enabled = !isMuted;
    });
  }
  if (isMuted) {
    if (isRecording) cancelActiveRecording();
    if (callState === "listening") {
      setOverlayState("muted", "Microphone muted — click Unmute to talk");
    }
  } else {
    if (callState === "muted" || callState === "error") {
      setOverlayState("listening", "Listening…");
      startRecording();
    }
  }
}

function onCallKeyDown(e) {
  if (!callActive) return;
  if (e.code !== "Space" && e.key !== " ") return;
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const active = document.activeElement;
  const tag = (active && active.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (active && active.isContentEditable) return;

  e.preventDefault();
  if (callState === "listening" && isRecording) {
    stopRecordingAndSend();
  } else if (callState === "speaking" || callState === "thinking" || isPlayingTts || callbacks.isGenerating()) {
    interruptSpeaking(true);
  }
}

export async function startCall() {
  if (callActive) {
    hangUp();
    return;
  }
  const overlay = $("voice-call-overlay");
  const callBtn = $("callBtn");
  if (!overlay) return;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("Microphone access is not available in this browser.", { type: "error" });
    return;
  }

  overlay.classList.add("open");
  overlay.setAttribute("aria-hidden", "false");
  if (callBtn) callBtn.classList.add("active");
  setTranscriptPreview("", "");
  setBackendBadge(String(voiceSettings.voice_tts_backend || "auto").toUpperCase());
  setOverlayState("idle", "Requesting microphone access…");
  fallbackNotified = false;
  isMuted = false;
  const muteBtn = $("voiceMuteBtn");
  const muteLabel = $("voiceMuteLabel");
  if (muteBtn) {
    muteBtn.classList.remove("active");
    muteBtn.setAttribute("aria-pressed", "false");
  }
  if (muteLabel) muteLabel.textContent = "Mute";

  // Refresh backend status opportunistically in background
  fetchVoiceStatus().then((data) => {
    if (data && data.status && callActive) {
      const rec = data.status.recommended_tts_backend || voiceSettings.voice_tts_backend;
      const chosen = voiceSettings.voice_tts_backend === "auto" ? rec : voiceSettings.voice_tts_backend;
      if (chosen) setBackendBadge(String(chosen).toUpperCase());
    }
  });

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (err) {
    const isDenied = err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError");
    const msg = isDenied
      ? "Microphone permission denied. Please allow mic access and try again."
      : `Could not access microphone: ${err?.message || err}`;
    callActive = false;
    setOverlayState("error", msg);
    toast(msg, { type: "error", durationMs: 6500 });
    return;
  }

  callActive = true;
  callSessionId++;
  noiseFloorRms = VAD_NOISE_FLOOR_INIT;
  isFirstTtsChunk = true;
  window.removeEventListener("keydown", onCallKeyDown);
  window.addEventListener("keydown", onCallKeyDown);
  const fmt = detectRecorderFormat();
  chosenMimeType = fmt.mimeType;
  chosenExt = fmt.ext;

  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      audioCtx = new AudioCtx();
      const source = audioCtx.createMediaStreamSource(mediaStream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.2;
      source.connect(analyser);
      vadBuffer = new Uint8Array(analyser.fftSize);
    }
  } catch {
    audioCtx = null;
    analyser = null;
    vadBuffer = null;
  }

  startVadLoop();
  startRecording();
}

export function hangUp() {
  callSessionId++;
  callActive = false;
  isMuted = false;
  streamFinished = true;
  ttsQueue = [];
  sentenceBuffer = "";
  isFirstTtsChunk = true;
  assistantPreviewText = "";
  noiseFloorRms = VAD_NOISE_FLOOR_INIT;
  resumeAfterStt = false;
  window.removeEventListener("keydown", onCallKeyDown);

  if (vadRafId) {
    cancelAnimationFrame(vadRafId);
    vadRafId = null;
  }
  cancelActiveRecording();
  if (sttAbort) {
    sttAbort.abort();
    sttAbort = null;
  }
  stopCurrentPlayback();
  sendServerVoiceCancel();

  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => {
      try {
        t.stop();
      } catch {
        // Ignore stop errors
      }
    });
    mediaStream = null;
  }
  if (audioCtx) {
    try {
      audioCtx.close();
    } catch {
      // Ignore close errors
    }
    audioCtx = null;
    analyser = null;
    vadBuffer = null;
  }

  const overlay = $("voice-call-overlay");
  const callBtn = $("callBtn");
  if (overlay) {
    overlay.classList.remove("open");
    overlay.setAttribute("aria-hidden", "true");
  }
  if (callBtn) callBtn.classList.remove("active");
  setOverlayState("idle", "");
}

export function initVoiceBindings() {
  const callBtn = $("callBtn");
  const sendNowBtn = $("voiceSendNowBtn");
  const muteBtn = $("voiceMuteBtn");
  const interruptBtn = $("voiceInterruptBtn");
  const hangupBtn = $("voiceHangupBtn");

  if (callBtn) {
    callBtn.addEventListener("click", () => {
      if (callActive) hangUp();
      else startCall();
    });
  }
  if (sendNowBtn) {
    sendNowBtn.addEventListener("click", () => {
      if (isRecording) stopRecordingAndSend();
    });
  }
  if (muteBtn) {
    muteBtn.addEventListener("click", toggleMute);
  }
  if (interruptBtn) {
    interruptBtn.addEventListener("click", () => interruptSpeaking(true));
  }
  if (hangupBtn) {
    hangupBtn.addEventListener("click", hangUp);
  }
}
