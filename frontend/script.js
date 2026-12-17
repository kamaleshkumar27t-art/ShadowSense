/* ShadowSense dashboard - talks only to the real Flask API (no simulated data). */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const CAMERA_LABELS = {
  connected: ["Connected", "ok"], connecting: ["Connecting", "warn"], stalled: ["No frames", "bad"],
  disconnected: ["Disconnected", "bad"], not_configured: ["No URL set", "warn"], stopped: ["Stopped", "warn"],
};
const AI_LABELS = {
  ready: ["Ready", "ok"], loading: ["Loading model", "warn"], error: ["Error", "bad"],
  disabled: ["Off", "warn"], unloaded: ["Not loaded", "warn"],
};

let settingsLoaded = false;
let lastEventTotal = null;
let currentView = "dashboard";
const samples = { fps: [], latency: [] };   // filled from /api/status, used by the chart

// ------------------------------------------------------------------ helpers
async function api(path, options = {}) {
  const init = { method: options.method || "GET", headers: {} };
  if (options.body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(options.body);
  }
  const res = await fetch(path, init);
  let data = null;
  try { data = await res.json(); } catch (e) { /* empty body */ }
  if (!res.ok) {
    const detail = data && data.details ? " " + Object.entries(data.details).map(([k, v]) => `${k}: ${v}`).join("; ") : "";
    const err = new Error(((data && data.error) || `Request failed (${res.status})`) + detail);
    err.status = res.status;
    throw err;
  }
  return data;
}

let toastTimer = null;
function toast(message) {
  const box = $("#toast");
  box.textContent = message;
  box.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.add("hidden"), 3500);
}

function setPill(id, label, level) {
  const pill = $(id);
  pill.className = "pill " + level;
  $("span", pill).textContent = label;
}

function setText(id, text) { $(id).textContent = text; }
function fmt(value, digits = 1, suffix = "") { return value === null || value === undefined ? "-" : Number(value).toFixed(digits) + suffix; }
function formatTime(iso) { const d = new Date(iso); return isNaN(d) ? iso : d.toLocaleString(); }
function show(el, visible) { el.classList.toggle("hidden", !visible); }

// --------------------------------------------------------------- navigation
const TITLES = { dashboard: "Dashboard", events: "Event history", snapshots: "Snapshots", performance: "Performance", settings: "Settings" };
function showView(name) {
  currentView = name;
  $$(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
  $$(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  setText("#page-title", TITLES[name]);
  if (name === "events") loadEvents();
  if (name === "snapshots") loadSnapshots();
  if (name === "performance") { loadPerformance(); drawChart(); }
  if (name === "settings") loadSettings();
}
$$(".nav-btn").forEach(b => b.addEventListener("click", () => showView(b.dataset.view)));
$$("[data-goto]").forEach(b => b.addEventListener("click", () => showView(b.dataset.goto)));

// ------------------------------------------------------------------- status
async function refreshStatus() {
  let s;
  try {
    s = await api("/api/status");
  } catch (e) {
    show($("#backend-banner"), true);
    setPill("#pill-backend", "Backend offline", "bad");
    setPill("#pill-camera", "Camera unknown", "warn");
    setPill("#pill-ai", "AI unknown", "warn");
    return;
  }
  show($("#backend-banner"), false);
  setPill("#pill-backend", "Backend online", "ok");

  // Camera connection and AI status are separate on purpose.
  const [camLabel, camLevel] = CAMERA_LABELS[s.camera.state] || [s.camera.state, "warn"];
  const [aiLabel, aiLevel] = AI_LABELS[s.ai.state] || [s.ai.state, "warn"];
  setPill("#pill-camera", "Camera: " + camLabel, camLevel);
  setPill("#pill-ai", "AI: " + aiLabel, aiLevel);

  const tc = $("#t-camera"); tc.textContent = camLabel; tc.className = "tile-value " + camLevel;
  setText("#t-camera-sub", s.camera.frame_size ? `${s.camera.frame_size[0]}x${s.camera.frame_size[1]}` : "\u00a0");
  const ta = $("#t-ai"); ta.textContent = aiLabel; ta.className = "tile-value " + aiLevel;
  setText("#t-ai-sub", s.ai.model + " on " + s.ai.device);

  const p = s.processing;
  setText("#t-persons", p.persons_now);
  setText("#t-events", `${s.events.total} event${s.events.total === 1 ? "" : "s"} logged`);
  setText("#t-conf", p.last_confidence === null ? "-" : Math.round(p.last_confidence * 100) + "%");
  setText("#t-fps", fmt(p.fps));
  setText("#t-camfps", `camera sends ${fmt(s.camera.fps)}`);
  setText("#t-latency", p.running ? fmt(p.latency_ms, 0, " ms") : "-");
  setText("#t-latency-sub", `enhance ${fmt(p.enhance_ms, 0)} + AI ${fmt(p.inference_ms, 0)} ms`);

  // Mode and run buttons mirror the backend, not local guesses.
  $$(".seg").forEach(b => b.classList.toggle("active", b.dataset.mode === p.mode));
  setText("#btn-run", p.running ? "Stop processing" : "Start processing");

  // Clear error messages
  const camProblem = p.running && s.camera.state !== "connected";
  const cb = $("#camera-banner");
  show(cb, camProblem);
  if (camProblem) {
    const hints = {
      not_configured: "No camera URL is set. Enter the stream URL in Settings.",
      connecting: "Connecting to the camera...",
      stalled: "The camera connected but stopped sending frames.",
      disconnected: "Camera connection failed. Check the ESP32-CAM power, the Wi-Fi and the URL in Settings.",
      stopped: "The camera reader is stopped.",
    };
    cb.textContent = (hints[s.camera.state] || "Camera not connected.") + (s.camera.error ? " Details: " + s.camera.error : "");
    cb.className = "banner " + (s.camera.state === "connecting" ? "warn" : "bad");
  }
  const aiBanner = $("#ai-banner");
  const aiProblem = s.ai.state === "error" || p.error;
  show(aiBanner, !!aiProblem);
  if (aiProblem) aiBanner.textContent = "AI problem: " + (s.ai.error || p.error) + " (Settings changes do not fix this; see the README troubleshooting section.)";
  show($("#dark-banner"), !!p.very_dark && s.camera.state === "connected");

  // Light meter
  if (p.scene_brightness !== null && s.camera.state === "connected") {
    $("#light-fill").style.width = Math.min(100, p.scene_brightness / 255 * 100 * 1.6) + "%";
    setText("#light-text", `Average brightness ${Math.round(p.scene_brightness)} of 255` + (p.very_dark ? " (very dark)" : ""));
  } else {
    $("#light-fill").style.width = "0";
    setText("#light-text", "Waiting for video");
  }

  // Chart samples come straight from the API.
  if (p.running && s.camera.state === "connected") {
    samples.fps.push(p.fps); samples.latency.push(p.latency_ms);
    if (samples.fps.length > 120) { samples.fps.shift(); samples.latency.shift(); }
    if (currentView === "performance") drawChart();
  }

  if (lastEventTotal !== s.events.total) {
    lastEventTotal = s.events.total;
    loadEvents(); loadSnapshots();
  }
}

// --------------------------------------------------------------- controls
$$(".seg").forEach(b => b.addEventListener("click", async () => {
  try { await api("/api/mode", { method: "POST", body: { mode: b.dataset.mode } }); refreshStatus(); }
  catch (e) { toast(e.message); }
}));

$("#btn-run").addEventListener("click", async () => {
  const running = $("#btn-run").textContent.startsWith("Stop");
  try { await api("/api/control", { method: "POST", body: { action: running ? "stop" : "start" } }); refreshStatus(); }
  catch (e) { toast(e.message); }
});

$("#btn-snapshot").addEventListener("click", async () => {
  try { const r = await api("/api/snapshot", { method: "POST", body: {} }); toast("Snapshot saved: " + r.snapshot); loadSnapshots(); }
  catch (e) { toast(e.message); }
});

const feed = $("#feed");
feed.addEventListener("error", () => setTimeout(() => { feed.src = "/api/video_feed?t=" + Date.now(); }, 2000));

// ------------------------------------------------------------------ events
function cell(text) { const td = document.createElement("td"); td.textContent = text; return td; }

async function loadEvents() {
  let data;
  try { data = await api("/api/events?limit=100"); } catch (e) { return; }
  const body = $("#events-body");
  body.replaceChildren();
  data.events.forEach(ev => {
    const tr = document.createElement("tr");
    tr.append(cell(formatTime(ev.timestamp)), cell(ev.persons), cell(Math.round(ev.max_confidence * 100) + "%"), cell(ev.mode));
    const td = document.createElement("td");
    if (ev.snapshot) {
      const a = document.createElement("a");
      a.href = "/api/snapshots/" + encodeURIComponent(ev.snapshot); a.target = "_blank"; a.rel = "noopener"; a.textContent = "View";
      td.append(a);
    } else { td.textContent = "-"; }
    tr.append(td);
    body.append(tr);
  });
  show($("#events-empty"), data.events.length === 0);

  const mini = $("#mini-events");
  mini.replaceChildren();
  if (data.events.length === 0) {
    const li = document.createElement("li"); li.textContent = "No events yet"; mini.append(li);
  }
  data.events.slice(0, 5).forEach(ev => {
    const li = document.createElement("li");
    const left = document.createElement("span"); left.textContent = `${ev.persons} ${ev.persons === 1 ? "person" : "people"}, ${Math.round(ev.max_confidence * 100)}%`;
    const right = document.createElement("span"); right.className = "when"; right.textContent = new Date(ev.timestamp).toLocaleTimeString();
    li.append(left, right); mini.append(li);
  });
}

$("#btn-clear-events").addEventListener("click", async () => {
  if (!confirm("Delete the whole event history? This cannot be undone.")) return;
  try { const r = await api("/api/events", { method: "DELETE" }); toast(`Deleted ${r.deleted} events`); lastEventTotal = null; refreshStatus(); }
  catch (e) { toast(e.message); }
});

// --------------------------------------------------------------- snapshots
async function loadSnapshots() {
  let data;
  try { data = await api("/api/snapshots"); } catch (e) { return; }
  const gallery = $("#gallery");
  gallery.replaceChildren();
  data.snapshots.forEach(s => {
    const a = document.createElement("a");
    a.href = "/api/snapshots/" + encodeURIComponent(s.name); a.target = "_blank"; a.rel = "noopener";
    const img = document.createElement("img"); img.loading = "lazy"; img.alt = "Snapshot taken " + s.time; img.src = a.href;
    const cap = document.createElement("span"); cap.textContent = formatTime(s.time);
    a.append(img, cap); gallery.append(a);
  });
  show($("#gallery-empty"), data.snapshots.length === 0);
}

$("#btn-clear-snaps").addEventListener("click", async () => {
  if (!confirm("Delete all saved snapshots from this computer? This cannot be undone.")) return;
  try { const r = await api("/api/snapshots", { method: "DELETE" }); toast(`Deleted ${r.deleted} snapshots`); loadSnapshots(); }
  catch (e) { toast(e.message); }
});

// ------------------------------------------------------------- performance
const PERF_FIELDS = [
  ["Frames measured", s => s.frames],
  ["Frames per second", s => fmt(s.fps, 2)],
  ["Enhancement time", s => fmt(s.avg_enhance_ms, 1, " ms")],
  ["AI inference time", s => fmt(s.avg_inference_ms, 1, " ms")],
  ["Average confidence", s => s.avg_confidence === null ? "-" : Math.round(s.avg_confidence * 100) + "%"],
  ["Detections", s => s.detections],
];

async function loadPerformance() {
  let data;
  try { data = await api("/api/performance"); } catch (e) { return; }
  $$(".perf").forEach(card => {
    const stats = data[card.dataset.perf];
    const dl = $(".stats", card);
    dl.replaceChildren();
    PERF_FIELDS.forEach(([label, get]) => {
      const wrap = document.createElement("div");
      const dt = document.createElement("dt"); dt.textContent = label;
      const dd = document.createElement("dd"); dd.textContent = get(stats);
      wrap.append(dt, dd); dl.append(wrap);
    });
  });
}
setInterval(() => { if (currentView === "performance") loadPerformance(); }, 2000);

$$("[data-record]").forEach(b => b.addEventListener("click", async () => {
  try { await api("/api/performance/record", { method: "POST", body: { mode: b.dataset.record } }); toast("Measurement added to results/performance_comparison.csv"); }
  catch (e) { toast(e.message); }
}));
$$("[data-reset]").forEach(b => b.addEventListener("click", async () => {
  try { await api("/api/performance/reset", { method: "POST", body: { mode: b.dataset.reset } }); loadPerformance(); toast("Measurements reset"); }
  catch (e) { toast(e.message); }
}));

function drawChart() {
  const canvas = $("#chart");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = 160;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#17306a"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) { const y = 10 + i * (h - 20) / 4; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
  if (samples.fps.length < 2) {
    ctx.fillStyle = "#8aa0c8"; ctx.font = "14px sans-serif";
    ctx.fillText("Waiting for live measurements from the camera...", 12, h / 2);
    return;
  }
  const line = (data, color) => {
    const max = Math.max(...data, 1) * 1.15;
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.shadowColor = color; ctx.shadowBlur = 6;
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = i / (120 - 1) * w, y = h - 10 - (v / max) * (h - 20);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.shadowBlur = 0;
  };
  line(samples.fps, "#22d3ee");
  line(samples.latency, "#3b82f6");
}
window.addEventListener("resize", () => { if (currentView === "performance") drawChart(); });

// ---------------------------------------------------------------- settings
let limits = {};
const inputs = () => $$("[data-setting]");

async function loadSettings() {
  let data;
  try { data = await api("/api/settings"); } catch (e) { return; }
  limits = data.limits;
  inputs().forEach(input => {
    const key = input.dataset.setting, value = data.settings[key], lim = limits[key];
    if (input.type === "range" && lim && lim.range) { input.min = lim.range[0]; input.max = lim.range[1]; }
    if (input.type === "number" && lim && lim.range) { input.min = lim.range[0]; input.max = lim.range[1]; }
    if (input.type === "checkbox") input.checked = !!value; else input.value = value;
    const out = $(`[data-out="${key}"]`); if (out) out.textContent = value;
  });
  settingsLoaded = true;
}
$$('input[type=range]').forEach(r => r.addEventListener("input", () => {
  const out = $(`[data-out="${r.dataset.setting}"]`); if (out) out.textContent = r.value;
}));

$("#settings-form").addEventListener("submit", async ev => {
  ev.preventDefault();
  const body = {};
  inputs().forEach(input => {
    const key = input.dataset.setting;
    if (input.type === "checkbox") body[key] = input.checked;
    else if (input.type === "text") body[key] = input.value.trim();
    else body[key] = Number(input.value);
  });
  const msg = $("#settings-msg");
  try { await api("/api/settings", { method: "POST", body }); msg.textContent = "Settings saved."; toast("Settings saved"); refreshStatus(); }
  catch (e) { msg.textContent = e.message; toast("Settings not saved"); }
});

// -------------------------------------------------------------------- start
refreshStatus();
setInterval(refreshStatus, 1000);
loadEvents();
loadSnapshots();
loadSettings();
