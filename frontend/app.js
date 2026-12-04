/* Frontend controller for Live Camera Detection, Image Upload, Offline Queue, and Live Map */

const OFFLINE_QUEUE_KEY = "beram_offline_reports_v1";

const state = {
  stream: null,
  running: false,
  inFlight: false,
  timerId: null,
  gpsWatchId: null,
  coords: { lat: null, lon: null, accuracy: null },
  lastReportSentAt: 0,
  reportsSent: 0,
  duplicatesSkipped: 0,
  fpsWindow: [],
  latestUploadResult: null,
  map: null,
  mapLayer: null,
};

// Offscreen canvases for frame capture & compositing annotated report photos
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");
const exportCanvas = document.createElement("canvas");
const exportCtx = exportCanvas.getContext("2d");

const els = {
  modelBanner: document.getElementById("modelBanner"),
  modelBannerText: document.getElementById("modelBannerText"),
  networkStatusPill: document.getElementById("networkStatusPill"),
  httpsBanner: document.getElementById("httpsBanner"),
  statFps: document.getElementById("statFps"),
  statReports: document.getElementById("statReports"),
  statDuplicates: document.getElementById("statDuplicates"),
  statOffline: document.getElementById("statOffline"),
  statGps: document.getElementById("statGps"),
  latencyLabel: document.getElementById("latencyLabel"),
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  syncQueueBtn: document.getElementById("syncQueueBtn"),
  autoReportToggle: document.getElementById("autoReportToggle"),
  privacyBlurToggle: document.getElementById("privacyBlurToggle"),
  targetFpsSelect: document.getElementById("targetFpsSelect"),
  video: document.getElementById("cameraVideo"),
  overlayCanvas: document.getElementById("overlayCanvas"),
  hudDetection: document.getElementById("hudDetection"),
  hudCoords: document.getElementById("hudCoords"),
  eventLog: document.getElementById("eventLog"),
  clearLogBtn: document.getElementById("clearLogBtn"),
  uploadInput: document.getElementById("uploadInput"),
  analyzeUploadBtn: document.getElementById("analyzeUploadBtn"),
  saveUploadReportBtn: document.getElementById("saveUploadReportBtn"),
  uploadStatus: document.getElementById("uploadStatus"),
  uploadResults: document.getElementById("uploadResults"),
  originalPreview: document.getElementById("originalPreview"),
  annotatedPreview: document.getElementById("annotatedPreview"),
  uploadDetectionsBody: document.getElementById("uploadDetectionsBody"),
  refreshMapBtn: document.getElementById("refreshMapBtn"),
};

function logEvent(message, badgeText = null, badgeClass = "") {
  const li = document.createElement("li");
  const left = document.createElement("span");
  left.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
  li.appendChild(left);

  if (badgeText) {
    const badge = document.createElement("span");
    badge.className = `badge ${badgeClass}`;
    badge.textContent = badgeText;
    li.appendChild(badge);
  }
  els.eventLog.prepend(li);
  while (els.eventLog.children.length > 40) {
    els.eventLog.removeChild(els.eventLog.lastChild);
  }
}

/* -------------------- Health & Environment Checks -------------------- */

async function checkHealth() {
  try {
    const resp = await fetch("/health");
    const data = await resp.json();
    if (data.trained_model_loaded) {
      els.modelBanner.className = "banner banner-ok";
      els.modelBannerText.textContent = `Trained YOLOv8-seg model loaded (${data.classes.join(", ")}). Saved reports: ${data.total_reports}.`;
    } else {
      els.modelBanner.className = "banner banner-warn";
      els.modelBannerText.textContent =
        "UNTRAINED PLACEHOLDER MODE: best.pt not found yet. Train training/train.ipynb on Colab/Kaggle and place best.pt in training/artifacts/best.pt.";
    }
  } catch {
    els.modelBanner.className = "banner banner-error";
    els.modelBannerText.textContent = "Cannot reach backend /health endpoint.";
  }
}

function checkSecureContext() {
  const isLocalhost = ["localhost", "127.0.0.1"].includes(window.location.hostname);
  if (!window.isSecureContext && !isLocalhost) {
    els.httpsBanner.classList.remove("hidden");
  }
}

/* -------------------- Offline Queue (Bonus) -------------------- */

function loadOfflineQueue() {
  try {
    return JSON.parse(localStorage.getItem(OFFLINE_QUEUE_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveOfflineQueue(queue) {
  localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify(queue.slice(0, 25)));
  updateOfflineCount();
}

function updateOfflineCount() {
  const count = loadOfflineQueue().length;
  els.statOffline.textContent = String(count);
  els.syncQueueBtn.disabled = count === 0;
}

function enqueueOfflineReport(payload) {
  const queue = loadOfflineQueue();
  queue.push(payload);
  saveOfflineQueue(queue);
  logEvent("Network offline — report queued locally.", "QUEUED", "badge-moderate");
}

async function syncOfflineQueue() {
  const queue = loadOfflineQueue();
  if (!queue.length) return;

  const remaining = [];
  let synced = 0;
  for (const item of queue) {
    try {
      const result = await postReportPayload(item);
      if (result.saved) {
        synced += 1;
        state.reportsSent += 1;
      } else if (result.duplicate) {
        state.duplicatesSkipped += 1;
      }
    } catch {
      remaining.push(item);
    }
  }
  saveOfflineQueue(remaining);
  els.statReports.textContent = String(state.reportsSent);
  els.statDuplicates.textContent = String(state.duplicatesSkipped);
  if (synced > 0) {
    logEvent(`Synced ${synced} queued offline report(s).`, "SYNCED", "badge-minor");
  }
}

function updateNetworkStatus() {
  const online = navigator.onLine;
  els.networkStatusPill.textContent = online ? "Online" : "Offline";
  els.networkStatusPill.className = `badge ${online ? "badge-minor" : "badge-severe"}`;
  if (online) {
    syncOfflineQueue();
  }
}

/* -------------------- GPS Tracking -------------------- */

function startGpsWatch() {
  if (!("geolocation" in navigator)) {
    els.statGps.textContent = "Unsupported";
    return;
  }
  if (state.gpsWatchId !== null) return;

  state.gpsWatchId = navigator.geolocation.watchPosition(
    (pos) => {
      state.coords.lat = pos.coords.latitude;
      state.coords.lon = pos.coords.longitude;
      state.coords.accuracy = pos.coords.accuracy;
      els.statGps.textContent = `±${Math.round(pos.coords.accuracy)}m`;
      els.hudCoords.textContent = `GPS: ${pos.coords.latitude.toFixed(5)}, ${pos.coords.longitude.toFixed(5)}`;
    },
    (err) => {
      els.statGps.textContent = "Unavailable";
      els.hudCoords.textContent = `GPS error: ${err.message}`;
    },
    { enableHighAccuracy: true, maximumAge: 3000, timeout: 10000 }
  );
}

/* -------------------- Live Camera & Segmentation -------------------- */

async function startDetection() {
  if (state.running) return;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
    els.video.srcObject = state.stream;
    await els.video.play();

    startGpsWatch();
    state.running = true;
    state.fpsWindow = [];
    els.startBtn.disabled = true;
    els.stopBtn.disabled = false;
    logEvent("Live rear camera detection started.");
    scheduleNextFrame();
  } catch (err) {
    logEvent(`Camera access failed: ${err.message}`, "ERROR", "badge-severe");
    alert(`Unable to open camera: ${err.message}`);
  }
}

function stopDetection() {
  state.running = false;
  if (state.timerId) {
    clearTimeout(state.timerId);
    state.timerId = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  const ctx = els.overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, els.overlayCanvas.width, els.overlayCanvas.height);
  els.startBtn.disabled = false;
  els.stopBtn.disabled = true;
  els.hudDetection.textContent = "Stopped";
  logEvent("Live camera detection stopped.");
}

function scheduleNextFrame() {
  if (!state.running) return;
  const targetFps = Number(els.targetFpsSelect.value || 7);
  const intervalMs = Math.max(80, Math.round(1000 / targetFps));
  state.timerId = setTimeout(processFrame, intervalMs);
}

async function processFrame() {
  if (!state.running) return;
  if (state.inFlight || els.video.readyState < 2) {
    scheduleNextFrame();
    return;
  }

  state.inFlight = true;
  const width = 480;
  const aspect = els.video.videoHeight && els.video.videoWidth
    ? els.video.videoHeight / els.video.videoWidth
    : 0.75;
  const height = Math.round(width * aspect);

  captureCanvas.width = width;
  captureCanvas.height = height;
  captureCtx.drawImage(els.video, 0, 0, width, height);

  try {
    const blob = await new Promise((resolve) =>
      captureCanvas.toBlob(resolve, "image/jpeg", 0.72)
    );
    const form = new FormData();
    form.append("file", blob, "frame.jpg");
    if (state.coords.lat !== null && state.coords.lon !== null) {
      form.append("latitude", String(state.coords.lat));
      form.append("longitude", String(state.coords.lon));
    }
    form.append("privacy_blur", els.privacyBlurToggle.checked ? "true" : "false");

    const resp = await fetch("/predict", { method: "POST", body: form });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const result = await resp.json();

    drawOverlayMasks(result);
    updateLiveTelemetry(result);

    if (els.autoReportToggle.checked && result.detection_count > 0) {
      await maybeAutoReport(result);
    }
  } catch (err) {
    els.hudDetection.textContent = "Frame error";
    console.warn("Frame prediction error:", err);
  } finally {
    state.inFlight = false;
    scheduleNextFrame();
  }
}

function drawOverlayMasks(result) {
  const canvas = els.overlayCanvas;
  const w = els.video.clientWidth || 480;
  const h = els.video.clientHeight || 360;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  for (const det of result.detections || []) {
    const isCrack = det.class_name === "crack";
    const fill = isCrack ? "rgba(245, 180, 24, 0.35)" : "rgba(239, 69, 48, 0.35)";
    const stroke = isCrack ? "#f5b418" : "#ef4530";

    if (det.polygon && det.polygon.length >= 3) {
      ctx.beginPath();
      det.polygon.forEach(([nx, ny], idx) => {
        const px = nx * w;
        const py = ny * h;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }

    const [bx1, by1] = det.bbox || [10, 20];
    const scaleX = w / (result.image_width || w);
    const scaleY = h / (result.image_height || h);
    const lx = bx1 * scaleX;
    const ly = Math.max(22, by1 * scaleY);
    const prefix = result.is_placeholder ? "[PLACEHOLDER] " : "";
    const label = `${prefix}${det.class_name.toUpperCase()} ${(det.confidence * 100).toFixed(0)}% (${det.severity})`;

    ctx.font = "bold 13px Inter, sans-serif";
    const textWidth = ctx.measureText(label).width;
    ctx.fillStyle = stroke;
    ctx.fillRect(lx, ly - 20, textWidth + 10, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, lx + 5, ly - 5);
  }
}

function updateLiveTelemetry(result) {
  const now = performance.now();
  state.fpsWindow.push(now);
  while (state.fpsWindow.length > 0 && now - state.fpsWindow[0] > 2000) {
    state.fpsWindow.shift();
  }
  const fps = state.fpsWindow.length > 1
    ? ((state.fpsWindow.length - 1) * 1000) / (now - state.fpsWindow[0])
    : 0;

  els.statFps.textContent = fps.toFixed(1);
  els.latencyLabel.textContent = `Latency: ${result.inference_time_ms} ms`;

  if (result.detection_count > 0) {
    const top = result.detections[0];
    els.hudDetection.textContent = `${top.class_name.toUpperCase()} ${(top.confidence * 100).toFixed(0)}% • ${top.severity}`;
  } else {
    els.hudDetection.textContent = result.is_placeholder
      ? "Scanning (Placeholder)"
      : "Road Clear";
  }
}

async function maybeAutoReport(result) {
  const now = Date.now();
  // Local throttle (1.5s) before hitting backend GPS/time duplicate check
  if (now - state.lastReportSentAt < 1500) return;
  state.lastReportSentAt = now;

  const top = result.detections.reduce((a, b) =>
    b.confidence > a.confidence ? b : a
  );

  // Composite video + mask overlay OR use annotated_image_base64 from /predict
  const payload = {
    annotated_image_base64: result.annotated_image_base64,
    damage_type: top.class_name,
    severity: top.severity,
    confidence: top.confidence,
    mask_area_ratio: top.mask_area_ratio,
    latitude: state.coords.lat,
    longitude: state.coords.lon,
    timestamp: new Date().toISOString(),
    is_placeholder_model: result.is_placeholder,
  };

  if (!navigator.onLine) {
    enqueueOfflineReport(payload);
    return;
  }

  try {
    const res = await postReportPayload(payload);
    if (res.saved) {
      state.reportsSent += 1;
      els.statReports.textContent = String(state.reportsSent);
      logEvent(
        `Saved ${top.class_name} report #${res.report.id} (${top.severity}, ${(top.confidence * 100).toFixed(0)}%)`,
        top.severity,
        `badge-${top.severity}`
      );
    } else if (res.duplicate) {
      state.duplicatesSkipped += 1;
      els.statDuplicates.textContent = String(state.duplicatesSkipped);
      logEvent(
        `Duplicate ${top.class_name} skipped (near #${res.matched_report_id})`,
        "SKIPPED",
        "badge-moderate"
      );
    }
  } catch {
    enqueueOfflineReport(payload);
  }
}

async function postReportPayload(payload) {
  const form = new FormData();
  form.append("annotated_image_base64", payload.annotated_image_base64);
  form.append("damage_type", payload.damage_type);
  form.append("severity", payload.severity);
  form.append("confidence", String(payload.confidence));
  form.append("mask_area_ratio", String(payload.mask_area_ratio || 0));
  if (payload.latitude !== null && payload.latitude !== undefined) {
    form.append("latitude", String(payload.latitude));
  }
  if (payload.longitude !== null && payload.longitude !== undefined) {
    form.append("longitude", String(payload.longitude));
  }
  form.append("timestamp", payload.timestamp || new Date().toISOString());
  form.append("is_placeholder_model", String(Boolean(payload.is_placeholder_model)));

  const resp = await fetch("/reports", { method: "POST", body: form });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

/* -------------------- Image Upload Tab -------------------- */

async function analyzeUploadedImage() {
  const file = els.uploadInput.files?.[0];
  if (!file) {
    alert("Please select a road image first.");
    return;
  }

  els.uploadStatus.textContent = "Running segmentation model...";
  els.saveUploadReportBtn.disabled = true;

  const reader = new FileReader();
  reader.onload = () => {
    els.originalPreview.src = reader.result;
  };
  reader.readAsDataURL(file);

  const form = new FormData();
  form.append("file", file);
  if (state.coords.lat !== null && state.coords.lon !== null) {
    form.append("latitude", String(state.coords.lat));
    form.append("longitude", String(state.coords.lon));
  }

  try {
    const resp = await fetch("/predict", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Prediction failed");

    state.latestUploadResult = data;
    els.annotatedPreview.src = data.annotated_image_base64;
    els.uploadResults.classList.remove("hidden");

    const tbody = els.uploadDetectionsBody;
    tbody.innerHTML = "";
    if (!data.detections.length) {
      tbody.innerHTML = `<tr><td colspan="4">No potholes or cracks detected above confidence threshold.</td></tr>`;
      els.saveUploadReportBtn.disabled = true;
    } else {
      for (const det of data.detections) {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><span class="badge badge-${det.class_name}">${det.class_name}</span></td>
          <td>${(det.confidence * 100).toFixed(1)}%</td>
          <td>${(det.mask_area_ratio * 100).toFixed(2)}%</td>
          <td><span class="badge badge-${det.severity}">${det.severity}</span></td>
        `;
        tbody.appendChild(tr);
      }
      els.saveUploadReportBtn.disabled = false;
    }

    els.uploadStatus.textContent = data.is_placeholder
      ? `Completed in ${data.inference_time_ms} ms using UNTRAINED PLACEHOLDER mode.`
      : `Completed in ${data.inference_time_ms} ms (${data.detection_count} detection(s)).`;
  } catch (err) {
    els.uploadStatus.textContent = `Error: ${err.message}`;
  }
}

async function saveUploadedReport() {
  const res = state.latestUploadResult;
  if (!res || !res.detections?.length) return;

  const top = res.detections.reduce((a, b) =>
    b.confidence > a.confidence ? b : a
  );
  const payload = {
    annotated_image_base64: res.annotated_image_base64,
    damage_type: top.class_name,
    severity: top.severity,
    confidence: top.confidence,
    mask_area_ratio: top.mask_area_ratio,
    latitude: state.coords.lat,
    longitude: state.coords.lon,
    timestamp: new Date().toISOString(),
    is_placeholder_model: res.is_placeholder,
  };

  try {
    const out = await postReportPayload(payload);
    if (out.saved) {
      state.reportsSent += 1;
      els.statReports.textContent = String(state.reportsSent);
      els.uploadStatus.textContent = `Saved as Report #${out.report.id}.`;
      els.saveUploadReportBtn.disabled = true;
    } else if (out.duplicate) {
      els.uploadStatus.textContent = `Skipped duplicate of Report #${out.matched_report_id}.`;
    }
  } catch (err) {
    els.uploadStatus.textContent = `Failed to save report: ${err.message}`;
  }
}

/* -------------------- Embedded Live Leaflet Map Tab -------------------- */

function ensureMapInitialized() {
  if (state.map) return;
  state.map = L.map("quickMap").setView([18.5204, 73.8567], 13);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(state.map);
  state.mapLayer = L.layerGroup().addTo(state.map);
}

async function refreshQuickMap() {
  if (!state.map) return;
  try {
    const resp = await fetch("/reports?limit=300");
    const data = await resp.json();
    state.mapLayer.clearLayers();

    const coordsList = [];
    for (const r of data.reports || []) {
      if (r.latitude === null || r.longitude === null) continue;
      coordsList.push([r.latitude, r.longitude]);
      const color = r.damage_type === "pothole" ? "#ef4530" : "#f5b418";
      const marker = L.circleMarker([r.latitude, r.longitude], {
        radius: r.severity === "severe" ? 10 : r.severity === "moderate" ? 8 : 6,
        color: "#113c2b",
        weight: 1.5,
        fillColor: color,
        fillOpacity: 0.9,
      });
      marker.bindPopup(`
        <div style="min-width: 200px;">
          <strong>#${r.id} ${r.damage_type.toUpperCase()}</strong> (${r.severity})<br/>
          Confidence: ${(r.confidence * 100).toFixed(1)}%<br/>
          Time: ${new Date(r.timestamp).toLocaleString()}<br/>
          GPS: ${r.latitude.toFixed(5)}, ${r.longitude.toFixed(5)}<br/>
          <img src="${r.photo_url}" alt="Damage photo" style="width:100%;margin-top:6px;border-radius:6px;" />
        </div>
      `);
      marker.addTo(state.mapLayer);
    }

    if (coordsList.length > 0 && !state.map._fittedOnce) {
      state.map.fitBounds(coordsList, { padding: [30, 30], maxZoom: 17 });
      state.map._fittedOnce = true;
    }
  } catch (err) {
    console.warn("Map refresh error:", err);
  }
}

/* -------------------- Navigation & Init -------------------- */

document.querySelectorAll(".nav-btn[data-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn[data-tab]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.getAttribute("data-tab");
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
    document.getElementById(target).classList.remove("hidden");

    if (target === "mapTab") {
      ensureMapInitialized();
      setTimeout(() => {
        state.map.invalidateSize();
        refreshQuickMap();
      }, 150);
    }
  });
});

els.startBtn.addEventListener("click", startDetection);
els.stopBtn.addEventListener("click", stopDetection);
els.syncQueueBtn.addEventListener("click", syncOfflineQueue);
els.clearLogBtn.addEventListener("click", () => {
  els.eventLog.innerHTML = "";
});
els.analyzeUploadBtn.addEventListener("click", analyzeUploadedImage);
els.saveUploadReportBtn.addEventListener("click", saveUploadedReport);
els.refreshMapBtn.addEventListener("click", refreshQuickMap);

window.addEventListener("online", updateNetworkStatus);
window.addEventListener("offline", updateNetworkStatus);

// Auto-refresh embedded live map every 3 seconds when visible
setInterval(() => {
  if (!document.getElementById("mapTab").classList.contains("hidden")) {
    refreshQuickMap();
  }
}, 3000);

checkSecureContext();
checkHealth();
updateOfflineCount();
updateNetworkStatus();
startGpsWatch();

const streamlitAnchor = document.getElementById("streamlitLink");
if (streamlitAnchor && (window.location.port === "8000" || window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1")) {
  streamlitAnchor.href = `${window.location.protocol}//${window.location.hostname}:8501`;
}

