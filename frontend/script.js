const $ = (id) => document.getElementById(id);
const feed = $("video-feed");
const placeholder = $("video-placeholder");
let lastFrameSeen = 0;

function updateClock(){ $("clock").textContent = new Date().toLocaleTimeString(); }
setInterval(updateClock, 1000); updateClock();

feed.addEventListener("load", () => { placeholder.hidden = true; lastFrameSeen = Date.now(); });
feed.addEventListener("error", () => { placeholder.hidden = false; });

async function refreshStatus(){
  try {
    const response = await fetch("/api/status", {cache:"no-store"});
    if(!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    const connected = Boolean(data.camera_connected);
    $("camera-status").textContent = connected ? "Connected" : "Offline";
    $("system-status").classList.toggle("offline", !connected);
    $("system-status").lastElementChild.textContent = connected ? "SYSTEM ONLINE" : "CAMERA OFFLINE";
    $("detection-status").textContent = data.person_detected ? "Person detected" : "Clear";
    $("person-count").textContent = (data.detections || []).length;
    $("model-confidence").textContent = `Confidence ≥ ${Number(data.confidence || 0.4).toFixed(2)}`;
    $("enhancement-state").textContent = data.enhancement_enabled ? "Enabled · CLAHE + gamma correction" : "Disabled";
    const detections = data.detections || [];
    $("detection-message").hidden = detections.length > 0;
    $("detection-list").innerHTML = detections.map((item, i) => `<div class="detection-item"><span>Person ${i+1}</span><span>${(Number(item.confidence)*100).toFixed(1)}% confidence</span></div>`).join("");
    if(data.last_frame_time){
      const date = new Date(data.last_frame_time*1000);
      $("last-update").textContent = `Last frame: ${date.toLocaleTimeString()}`;
      placeholder.hidden = true;
    }
    if(data.error && !connected) $("last-update").textContent = data.error;
  } catch(error){ $("last-update").textContent = "Backend status unavailable"; }
}

async function refreshSnapshots(){
  const target = $("snapshots");
  try {
    const response = await fetch("/api/snapshots", {cache:"no-store"});
    const data = await response.json();
    const files = data.snapshots || [];
    target.innerHTML = files.length ? files.map(name => `<a class="snapshot-card" href="/snapshots/${encodeURIComponent(name)}" target="_blank" rel="noopener"><img src="/snapshots/${encodeURIComponent(name)}" alt="Person detection snapshot" loading="lazy"><span>${name}</span></a>`).join("") : '<p class="muted">No snapshots saved yet.</p>';
  } catch(error){ target.innerHTML = '<p class="muted">Unable to load snapshots.</p>'; }
}
$("refresh-snapshots").addEventListener("click", refreshSnapshots);
setInterval(refreshStatus, 1500); refreshStatus(); refreshSnapshots();
