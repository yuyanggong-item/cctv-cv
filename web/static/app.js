const sourceState = document.getElementById("sourceState");
const modelState = document.getElementById("modelState");
const sourceUrl = document.getElementById("sourceUrl");
const cameraIp = document.getElementById("cameraIp");
const serverHost = document.getElementById("serverHost");
const fpsValue = document.getElementById("fpsValue");
const inferValue = document.getElementById("inferValue");
const inferFpsValue = document.getElementById("inferFpsValue");
const motionValue = document.getElementById("motionValue");
const framesValue = document.getElementById("framesValue");
const errorText = document.getElementById("errorText");
const tracksList = document.getElementById("tracksList");
const eventsList = document.getElementById("eventsList");
const trackCount = document.getElementById("trackCount");
const segmentationToggle = document.getElementById("segmentationToggle");
const motionToggle = document.getElementById("motionToggle");
const maskValue = document.getElementById("maskValue");
const motionBoxesValue = document.getElementById("motionBoxesValue");
const motionCellSizeValue = document.getElementById("motionCellSizeValue");

let pendingToggle = false;
let lastEventsFingerprint = "";
const loadedClipIds = new Set();

function fmt(value, digits = 1) {
  return Number(value || 0).toFixed(digits);
}

function formatTime(value) {
  if (!value) {
    return "-";
  }
  return new Date(value * 1000).toLocaleTimeString();
}

function renderTracks(tracks) {
  trackCount.textContent = String(tracks.length);
  if (!tracks.length) {
    tracksList.innerHTML = '<div class="track-card"><strong>No active tracks</strong><div class="track-meta"><span>Waiting for detections</span></div></div>';
    return;
  }

  tracksList.innerHTML = tracks
    .map((track) => {
      return `
        <div class="track-card">
          <strong>${track.label} #${track.track_id}</strong>
          <div class="track-meta">
            <span>score ${fmt(track.score * 100, 0)}%</span>
            <span>age ${fmt(track.age_s, 1)}s</span>
            <span>speed ${fmt(track.speed_px_s, 0)} px/s</span>
            <span>distance ${fmt(track.distance_px, 0)} px</span>
            <span>${track.segmented ? "mask ready" : "box only"}</span>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderEvents(items) {
  if (!items.length) {
    eventsList.innerHTML = '<div class="event-row"><strong>No events yet</strong><div class="event-meta"><span>Track start and end events will appear here.</span></div></div>';
    return;
  }

  eventsList.innerHTML = items
    .map((event) => {
      const images = event.metadata?.image_paths || (event.snapshot_path ? [event.snapshot_path] : []);
      const gallery = images.length
        ? `<div class="evidence-grid">${images.map((path) => `<img src="${path}" alt="Evidence for track ${event.track_id}" />`).join("")}</div>`
        : "";
      const clipId = `clip-${event.id}`;
      const clipPoster = images.length ? images[images.length - 1] : "";
      const clip = event.metadata?.clip_path
        ? loadedClipIds.has(event.id)
          ? `<video controls preload="metadata" ${clipPoster ? `poster="${clipPoster}"` : ""} src="${event.metadata.clip_path}"></video>`
          : `<button class="clip-load-button" data-event-id="${event.id}" data-clip-src="${event.metadata.clip_path}" data-poster="${clipPoster}">Load clip</button><div id="${clipId}"></div>`
        : "";
      const nvrUpload = event.metadata?.nvr_upload
        ? `<span>NVR ${event.metadata.nvr_upload.success ? "uploaded" : event.metadata.nvr_upload.message}</span>`
        : "";
      return `
        <div class="event-row">
          <strong>${event.event_type} · ${event.label} #${event.track_id}</strong>
          <div class="event-meta">
            <span>${new Date(event.created_at).toLocaleString()}</span>
            <span>score ${fmt(event.score * 100, 0)}%</span>
            <span>duration ${fmt(event.duration_s, 1)}s</span>
            <span>speed ${fmt(event.speed_px_s, 0)} px/s</span>
            ${nvrUpload}
          </div>
          ${clip}
          ${gallery}
        </div>
      `;
    })
    .join("");
}

function eventFingerprint(items) {
  return items
    .map((event) => `${event.id}:${event.event_type}:${event.snapshot_path || ""}:${event.metadata?.clip_path || ""}`)
    .join("|");
}

function mountClipButton(button) {
  button.addEventListener("click", () => {
    const eventId = Number(button.dataset.eventId);
    const clipSrc = button.dataset.clipSrc;
    const poster = button.dataset.poster;
    const video = document.createElement("video");
    video.controls = true;
    video.preload = "metadata";
    if (poster) {
      video.poster = poster;
    }
    video.src = clipSrc;
    button.replaceWith(video);
    loadedClipIds.add(eventId);
  });
}

async function loadStatus() {
  const response = await fetch("/api/status", { cache: "no-store" });
  const payload = await response.json();

  sourceState.textContent = payload.source_state;
  modelState.textContent = payload.model_state;
  sourceUrl.textContent = payload.source_url;
  cameraIp.textContent = payload.camera_ip;
  serverHost.textContent = payload.server_host;
  fpsValue.textContent = fmt(payload.fps, 1);
  inferValue.textContent = `${fmt(payload.inference_ms, 1)} ms`;
  inferFpsValue.textContent = fmt(payload.inference_fps, 2);
  motionValue.textContent = fmt(payload.motion_ratio, 3);
  framesValue.textContent = String(payload.frames_processed);
  maskValue.textContent = payload.segmentation_enabled ? "On" : "Off";
  motionBoxesValue.textContent = String(payload.motion_box_count || 0);
  motionCellSizeValue.textContent = `${payload.motion_cell_size || 0}px`;
  errorText.textContent = payload.last_error || "";
  if (!pendingToggle) {
    segmentationToggle.checked = Boolean(payload.segmentation_enabled);
    motionToggle.checked = Boolean(payload.motion_boxes_enabled);
  }

  renderTracks(payload.active_tracks || []);
}

async function loadEvents() {
  const response = await fetch("/api/events?limit=20", { cache: "no-store" });
  const payload = await response.json();
  const items = payload.items || [];
  const fingerprint = eventFingerprint(items);
  if (fingerprint === lastEventsFingerprint) {
    return;
  }
  lastEventsFingerprint = fingerprint;
  renderEvents(items);
  document.querySelectorAll(".clip-load-button").forEach(mountClipButton);
}

async function refresh() {
  try {
    await Promise.all([loadStatus(), loadEvents()]);
  } catch (error) {
    errorText.textContent = String(error);
  }
}

async function updateSettings(changes) {
  pendingToggle = true;
  try {
    const response = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(changes),
    });
    const payload = await response.json();
    segmentationToggle.checked = Boolean(payload.segmentation_enabled);
    motionToggle.checked = Boolean(payload.motion_boxes_enabled);
    maskValue.textContent = payload.segmentation_enabled ? "On" : "Off";
    motionBoxesValue.textContent = String(payload.motion_box_count || 0);
    motionCellSizeValue.textContent = `${payload.motion_cell_size || 0}px`;
    renderTracks(payload.active_tracks || []);
  } catch (error) {
    errorText.textContent = String(error);
    await loadStatus();
  } finally {
    pendingToggle = false;
  }
}

segmentationToggle.addEventListener("change", (event) => {
  updateSettings({ segmentation_enabled: event.target.checked });
});

motionToggle.addEventListener("change", (event) => {
  updateSettings({ motion_boxes_enabled: event.target.checked });
});

refresh();
setInterval(loadStatus, 1000);
setInterval(loadEvents, 15000);
