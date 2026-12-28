import * as THREE from "three";
import * as GaussianSplats3D from "https://unpkg.com/@mkkellogg/gaussian-splats-3d@0.4.6/build/gaussian-splats-3d.module.js";

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const dropText = document.getElementById("dropText");
const previewImg = document.getElementById("previewImg");
const btnGenerate = document.getElementById("btnGenerate");
const statusWrap = document.getElementById("statusWrap");
const statusBar = document.getElementById("statusBar");
const viewerShell = document.querySelector(".viewer-shell");
const viewerHost = document.getElementById("viewerHost");
const viewerPlaceholder = document.getElementById("viewerPlaceholder");
const sceneSelect = document.getElementById("sceneSelect");
const btnFullscreen = document.getElementById("btnFullscreen");
const btnResetView = document.getElementById("btnResetView");
const splatScale = document.getElementById("splatScale");
const limitSplatsCheck = document.getElementById("limitSplatsCheck");
const decimateSelect = document.getElementById("decimateSelect");
const fastNote = document.getElementById("fastNote");
/** Whether the server has a GPU for Fast; assumed until /api/health answers. */
let fastAvailable = true;
const maxSplatsInput = document.getElementById("maxSplatsInput");
const exportSpzCheck = document.getElementById("exportSpzCheck");
const spzVersionSelect = document.getElementById("spzVersionSelect");
const sharpSizeSelect = document.getElementById("sharpSizeSelect");
const splatInfo = document.getElementById("splatInfo");
const modelBanner = document.getElementById("modelBanner");
const modelBannerMessage = document.getElementById("modelBannerMessage");
const modelBannerProgressWrap = document.getElementById("modelBannerProgressWrap");
const modelBannerProgressBar = document.getElementById("modelBannerProgressBar");
const modelBannerProgressLabel = document.getElementById("modelBannerProgressLabel");
const btnModelDownload = document.getElementById("btnModelDownload");
const btnModelCancel = document.getElementById("btnModelCancel");
const btnModelRemove = document.getElementById("btnModelRemove");
const modelGateOverlay = document.getElementById("modelGateOverlay");

/** World units per arrow key press. */
const KEY_STEP = 0.1;
/** World units for a scroll of 1 px; longer scrolls go further, up to the maximum per event. */
const WHEEL_STEP = 0.012;
const WHEEL_MAX_STEP = 0.15;

const _move = new THREE.Vector3();

let viewer = null;
let currentFile = null;
/** @type {"idle"|"downloading"|"ready"|"error"|null} */
let modelState = null;
let modelStatusPollTimer = null;
let generateInFlight = false;

function formatBytes(n) {
  if (!n || n <= 0) return "-";
  const mb = n / (1024 * 1024);
  if (mb >= 1024) {
    const gb = mb / 1024;
    return `${gb >= 10 ? Math.round(gb) : gb.toFixed(1)} GB`;
  }
  if (mb < 100) return `${mb.toFixed(1)} MB`;
  return `${Math.round(mb)} MB`;
}

const ML_SHARP_URL = "https://github.com/apple/ml-sharp";
const GAUSSIAN_SPLAT_WIKI_URL = "https://en.wikipedia.org/wiki/Gaussian_splatting";

function externalLink(href, label) {
  const a = document.createElement("a");
  a.href = href;
  a.target = "_blank";
  a.rel = "noopener";
  a.textContent = label;
  return a;
}

/** Explain the one-time Apple SHARP download for first-time users. */
function setModelExplainMessage(el, sizeLabel) {
  if (!el) return;
  el.replaceChildren();
  el.append("Download the ");
  el.appendChild(externalLink(ML_SHARP_URL, "Apple SHARP"));
  el.append(
    ` model once (${sizeLabel}). It runs on this computer to turn a photo into 3D `
  );
  el.appendChild(externalLink(GAUSSIAN_SPLAT_WIKI_URL, "Gaussian splats"));
  el.append(".");
}

function setModelGateHint(el, state) {
  if (!el) return;
  el.replaceChildren();
  // Idle: banner already explains - keep overlay silent so text is not repeated.
  if (state === "loading") {
    el.append("Loading…");
    return;
  }
  if (state === "downloading") {
    el.append("Download in progress - workspace unlocks when it finishes.");
    return;
  }
  if (state === "error") {
    el.append("Download failed. Use Retry in the banner above.");
  }
}

function syncGenerateEnabled() {
  if (!btnGenerate) return;
  const ready = modelState === "ready" && !!currentFile && !generateInFlight;
  btnGenerate.disabled = !ready;
}

/** While a splat is made, a spinner takes the place of the viewer's empty state. */
function setGenerating(on) {
  generateInFlight = on;
  viewerShell.classList.toggle("is-generating", on);
}

function syncModelGate(state) {
  const blocked = state !== "ready";
  document.body.classList.toggle("model-gate-active", blocked);
  document.querySelector(".page-header").inert = blocked;
  document.querySelector(".layout").inert = blocked;
  if (!modelGateOverlay) return;
  modelGateOverlay.hidden = !blocked;
  modelGateOverlay.setAttribute("aria-hidden", blocked ? "false" : "true");
  const hint = modelGateOverlay.querySelector(".model-gate-hint");
  if (!hint || !blocked) return;
  setModelGateHint(hint, state);
  hint.hidden = !hint.textContent;
}

function renderModelStatus(data) {
  if (!modelBanner || !modelBannerMessage) return;
  window.__sharpModelUiReady = true;
  const state = (data && data.state) || "idle";
  const wasDownloading = modelState === "downloading";
  modelState = state;
  modelBanner.hidden = false;
  modelBanner.classList.remove("is-ready", "is-error", "is-downloading");
  const total = typeof data.bytes_total === "number" ? data.bytes_total : 0;
  const done = typeof data.bytes_downloaded === "number" ? data.bytes_downloaded : 0;
  const percent = typeof data.percent === "number" ? data.percent : 0;
  const sizeLabel = total > 0
    ? (data.size_exact ? formatBytes(total) : `~${formatBytes(total)}`)
    : "~2.6 GB";

  if (btnModelDownload) btnModelDownload.hidden = true;
  if (btnModelCancel) btnModelCancel.hidden = true;
  if (btnModelRemove) btnModelRemove.hidden = true;
  if (modelBannerProgressWrap) modelBannerProgressWrap.classList.add("hidden");

  if (state === "ready") {
    modelBanner.classList.add("is-ready");
    modelBannerMessage.replaceChildren();
    modelBannerMessage.appendChild(externalLink(ML_SHARP_URL, "Apple SHARP"));
    modelBannerMessage.append(` model ready · ${sizeLabel}`);
    if (btnModelRemove) {
      btnModelRemove.hidden = false;
      btnModelRemove.disabled = false;
    }
  } else if (state === "downloading") {
    modelBanner.classList.add("is-downloading");
    const cancelling = /cancel/i.test(String((data && data.message) || ""));
    modelBannerMessage.replaceChildren();
    if (cancelling) {
      modelBannerMessage.append(String(data.message));
    } else {
      modelBannerMessage.append("Downloading ");
      modelBannerMessage.appendChild(externalLink(ML_SHARP_URL, "Apple SHARP"));
      modelBannerMessage.append(" model…");
    }
    if (modelBannerProgressWrap) {
      modelBannerProgressWrap.classList.remove("hidden");
      if (modelBannerProgressBar) {
        modelBannerProgressBar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
      }
      if (modelBannerProgressLabel) {
        const left = total > 0 ? `${formatBytes(done)} / ${formatBytes(total)}` : formatBytes(done);
        modelBannerProgressLabel.textContent = `${percent}% · ${left}`;
      }
    }
    if (btnModelCancel) {
      btnModelCancel.hidden = false;
      btnModelCancel.disabled = cancelling;
    }
  } else if (state === "error") {
    modelBanner.classList.add("is-error");
    modelBannerMessage.textContent =
      data.error
        ? `Download failed: ${data.error}`
        : "Download failed. Try again.";
    if (btnModelDownload) {
      btnModelDownload.hidden = false;
      btnModelDownload.disabled = false;
      btnModelDownload.textContent = "Retry";
    }
  } else {
    setModelExplainMessage(modelBannerMessage, sizeLabel);
    if (btnModelDownload) {
      btnModelDownload.hidden = false;
      btnModelDownload.disabled = false;
      btnModelDownload.textContent = "Download";
    }
    if (wasDownloading) {
      setStatus("Download cancelled.");
    }
  }

  if (state === "downloading") {
    if (modelStatusPollTimer == null) {
      modelStatusPollTimer = setInterval(() => {
        loadModelStatus();
      }, 1500);
    }
  } else if (modelStatusPollTimer != null) {
    clearInterval(modelStatusPollTimer);
    modelStatusPollTimer = null;
  }

  syncModelGate(state);
  syncGenerateEnabled();
}

async function loadModelStatus() {
  try {
    const early = window.__sharpModelStatusEarly;
    if (early && !window.__sharpModelUiReady) {
      renderModelStatus(early);
    }
    const res = await fetch("/api/model/status");
    if (!res.ok) return;
    const data = await res.json();
    renderModelStatus(data);
  } catch (err) {
    console.error("Failed to load model status:", err);
  }
}

async function startModelDownload() {
  if (btnModelDownload) btnModelDownload.disabled = true;
  try {
    const res = await fetch("/api/model/download", { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setStatus(data.error || `Download failed (${res.status})`, "error");
      if (btnModelDownload) btnModelDownload.disabled = false;
      return;
    }
    renderModelStatus(data);
  } catch (err) {
    console.error(err);
    setStatus("Network error starting download", "error");
    if (btnModelDownload) btnModelDownload.disabled = false;
  }
}

async function cancelModelDownload() {
  if (btnModelCancel) btnModelCancel.disabled = true;
  try {
    const res = await fetch("/api/model/cancel", { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setStatus(data.error || `Cancel failed (${res.status})`, "error");
      if (btnModelCancel) btnModelCancel.disabled = false;
      return;
    }
    setStatus("Cancelling download - progress will be discarded.");
    renderModelStatus(data);
  } catch (err) {
    console.error(err);
    setStatus("Network error cancelling download", "error");
    if (btnModelCancel) btnModelCancel.disabled = false;
  }
}

async function removeModel() {
  const ok = window.confirm(
    "Remove the downloaded Apple SHARP model from this computer?\n\n" +
      "You can download it again later. Generation will be blocked until then."
  );
  if (!ok) return;
  if (btnModelRemove) btnModelRemove.disabled = true;
  try {
    const res = await fetch("/api/model/delete", { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setStatus(data.error || `Remove failed (${res.status})`, "error");
      if (btnModelRemove) btnModelRemove.disabled = false;
      return;
    }
    const freed =
      typeof data.deleted_bytes === "number" && data.deleted_bytes > 0
        ? ` Freed ${formatBytes(data.deleted_bytes)}.`
        : "";
    setStatus(`SHARP model removed.${freed}`);
    renderModelStatus(data);
  } catch (err) {
    console.error(err);
    setStatus("Network error removing model", "error");
    if (btnModelRemove) btnModelRemove.disabled = false;
  }
}

if (btnModelDownload) {
  btnModelDownload.addEventListener("click", () => {
    startModelDownload();
  });
}
if (btnModelCancel) {
  btnModelCancel.addEventListener("click", () => {
    cancelModelDownload();
  });
}
if (btnModelRemove) {
  btnModelRemove.addEventListener("click", () => {
    removeModel();
  });
}

function setStatus(text, kind = "") {
  if (!statusBar) return;
  statusBar.replaceChildren(document.createTextNode(text));
  statusBar.classList.remove("error", "working");
  if (kind) statusBar.classList.add(kind);
  const busy = kind === "working";
  if (statusWrap) {
    statusWrap.classList.toggle("is-busy", busy);
    statusWrap.setAttribute("aria-busy", busy ? "true" : "false");
  }
}

function setStatusError(message, logUrl) {
  if (!statusBar) return;
  statusBar.replaceChildren();
  statusBar.appendChild(document.createTextNode(message));
  if (logUrl) {
    statusBar.appendChild(document.createTextNode(" "));
    const a = document.createElement("a");
    a.href = logUrl;
    a.download = "sharp-web.log";
    a.textContent = "Download logs";
    a.className = "status-log-link";
    statusBar.appendChild(a);
  }
  statusBar.classList.remove("working");
  statusBar.classList.add("error");
  if (statusWrap) {
    statusWrap.classList.remove("is-busy");
    statusWrap.setAttribute("aria-busy", "false");
  }
}

function formatSplatLine(count, full, limited) {
  const c = Number(count).toLocaleString();
  if (limited && full != null && Number(full) > Number(count)) {
    return `Splats: ${c} (capped from ${Number(full).toLocaleString()})`;
  }
  return `Splats: ${c}`;
}

function formatElapsed(sec) {
  if (sec == null || !Number.isFinite(Number(sec))) return "";
  const n = Number(sec);
  if (n < 60) return `${n.toFixed(2)}s`;
  const m = Math.floor(n / 60);
  const s = n - m * 60;
  return `${m}m ${s.toFixed(1)}s`;
}

// Only a size other than the stock 1536 is worth a word on the splat line.
function sharpSizeNote(size) {
  const n = Number(size);
  return Number.isFinite(n) && n > 0 && n !== 1536 ? ` · SHARP ${n}` : "";
}

function setSplatInfoFromApi(data) {
  if (!splatInfo || data.splat_count == null) return;
  let text = formatSplatLine(
    data.splat_count,
    data.splat_count_full,
    Boolean(data.splat_limit_applied)
  );
  if (data.decimate_error) {
    text += ` - ${data.decimate_error}`;
  }
  text += sharpSizeNote(data.sharp_size);
  if (data.elapsed_seconds != null && Number.isFinite(Number(data.elapsed_seconds))) {
    text += ` · ${formatElapsed(data.elapsed_seconds)}`;
  }
  splatInfo.innerHTML = "";
  splatInfo.appendChild(document.createTextNode(text));
  if (data.spz_url) {
    const dl = document.createElement("a");
    dl.href = data.spz_url;
    dl.download = "";
    dl.textContent = "(download .spz)";
    dl.className = "spz-link";
    splatInfo.append(" ", dl);
  }
}

function setSplatInfoFromSelect() {
  if (!splatInfo) return;
  const opt = sceneSelect.selectedOptions[0];
  if (!opt || !opt.value) {
    splatInfo.textContent = "Splats: -";
    return;
  }
  const c = opt.dataset.splatCount;
  if (c === undefined || c === "") {
    splatInfo.textContent = "Splats: -";
    return;
  }
  let text = formatSplatLine(
    Number(c),
    opt.dataset.splatCountFull ? Number(opt.dataset.splatCountFull) : null,
    opt.dataset.splatLimited === "1"
  );
  if (opt.dataset.decimateError) {
    text += ` - ${opt.dataset.decimateError}`;
  }
  text += sharpSizeNote(opt.dataset.sharpSize);
  if (opt.dataset.elapsedSeconds) {
    const es = Number(opt.dataset.elapsedSeconds);
    if (Number.isFinite(es)) {
      text += ` · ${formatElapsed(es)}`;
    }
  }
  splatInfo.innerHTML = "";
  splatInfo.appendChild(document.createTextNode(text));
  if (opt.dataset.spzUrl) {
    const dl = document.createElement("a");
    dl.href = opt.dataset.spzUrl;
    dl.download = "";
    dl.textContent = "(download .spz)";
    dl.className = "spz-link";
    splatInfo.append(" ", dl);
  }
}

async function disposeViewer() {
  btnResetView.disabled = true;
  if (viewer) {
    try {
      await viewer.dispose();
    } catch (_) {
      /* ignore */
    }
    viewer = null;
  }
  viewerHost.innerHTML = "";
}

function showPlaceholder(show) {
  viewerPlaceholder.classList.toggle("hidden", !show);
}

function isFormControlTarget(target) {
  const el = /** @type {HTMLElement | null} */ (target);
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

/**
 * Move the camera forward and to the right (negative: back, left), and the
 * point it orbits with it. Moving only towards that point would get slower and
 * slower and stop there.
 */
function moveCamera(forward, right) {
  if (!viewer?.camera || !viewer.controls) return;
  const { camera, controls } = viewer;
  // The camera looks along its own -z, with x to the right.
  _move.set(right, 0, -forward).applyQuaternion(camera.quaternion);
  camera.position.add(_move);
  controls.target.add(_move);
  controls.update();
}

/** Back to where the photo was taken from, also when the view is still moving. */
function resetView() {
  if (!viewer?.camera || !viewer.controls) return;
  const { camera, controls } = viewer;
  // A click on the scene turns the view towards that spot; stop that.
  viewer.transitioningCameraTarget = false;
  // An update without damping drops the rest of a drag.
  controls.enableDamping = false;
  controls.update();
  camera.up.set(0, -1, 0);
  camera.position.set(0, 0, 0);
  controls.target.set(0, 0, 2);
  controls.update();
  controls.enableDamping = true;
}

btnResetView.addEventListener("click", resetView);

// Takes the wheel before the viewer's own controls, which zoom towards the
// orbit point. A trackpad sends many small scrolls and a mouse a few large
// ones: the square root keeps both at a usable speed.
viewerHost.addEventListener(
  "wheel",
  (e) => {
    if (!viewer?.camera || !viewer.controls) return;
    e.preventDefault();
    e.stopPropagation();
    const pixels = Math.abs(e.deltaY) * (e.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? 1 : 33);
    const step = Math.min(WHEEL_MAX_STEP, WHEEL_STEP * Math.sqrt(pixels));
    moveCamera(-Math.sign(e.deltaY) * step, 0);
  },
  { capture: true, passive: false }
);

window.addEventListener(
  "keydown",
  (e) => {
    if (!viewer?.camera || !viewer.controls) return;

    if (e.key.toLowerCase() === "r") {
      // Not Cmd+R or Ctrl+R, which reload the page.
      if (e.metaKey || e.ctrlKey || e.altKey || isFormControlTarget(e.target)) return;
      btnResetView.click(); // does nothing while the button is greyed out
      return;
    }

    const up = e.code === "ArrowUp";
    const down = e.code === "ArrowDown";
    const left = e.code === "ArrowLeft";
    const right = e.code === "ArrowRight";
    if (!up && !down && !left && !right) return;

    // The viewer's own key handler, added after this one, tilts the picture on
    // left and right, also while a slider or menu has the focus.
    e.stopImmediatePropagation();
    if (isFormControlTarget(e.target)) return;

    e.preventDefault();
    if (up || down) moveCamera(up ? KEY_STEP : -KEY_STEP, 0);
    else moveCamera(0, right ? KEY_STEP : -KEY_STEP);
  },
  { passive: false }
);

async function loadSplatUrl(url) {
  await disposeViewer();
  showPlaceholder(false);
  splatScale.disabled = true;

  const root = document.createElement("div");
  root.style.width = "100%";
  root.style.height = "100%";
  root.style.position = "absolute";
  root.style.inset = "0";
  viewerHost.appendChild(root);

  // SHARP PLYs use OpenCV coords (x right, y down, z forward); scene center ~ (0, 0, +z).
  // Match the capture camera: origin, look along +Z, up = -Y (upright like the source photo).
  viewer = new GaussianSplats3D.Viewer({
    rootElement: root,
    cameraUp: [0, -1, 0],
    initialCameraPosition: [0, 0, 0],
    initialCameraLookAt: [0, 0, 2],
    sharedMemoryForWorkers: false,
    gpuAcceleratedSort: false,
    sphericalHarmonicsDegree: 0,
    logLevel: GaussianSplats3D.LogLevel.None,
  });

  const fullUrl = url.startsWith("http") ? url : `${window.location.origin}${url}`;

  try {
    await viewer.addSplatScene(fullUrl, {
      splatAlphaRemovalThreshold: 2,
      showLoadingUI: true,
      position: [0, 0, 0],
      rotation: [0, 0, 0, 1],
      scale: [1, 1, 1],
    });
    viewer.start();
    if (viewer.controls) {
      viewer.controls.minDistance = 0;
      viewer.controls.maxDistance = Infinity;
      // Keep orbit axis on OpenCV "up" after the scene finishes loading.
      resetView();
      btnResetView.disabled = false;
    }
  } catch (err) {
    await disposeViewer();
    showPlaceholder(true);
    splatScale.disabled = true;
    throw err;
  }

  splatScale.disabled = false;
  const scaleVal = parseFloat(splatScale.value);
  if (viewer.splatMesh && typeof viewer.splatMesh.setSplatScale === "function") {
    viewer.splatMesh.setSplatScale(scaleVal);
  }
}

splatScale.addEventListener("input", () => {
  const v = parseFloat(splatScale.value);
  if (viewer?.splatMesh?.setSplatScale) {
    viewer.splatMesh.setSplatScale(v);
  }
});

const DROP_PROMPT = dropText.textContent;

function setPreviewFile(file) {
  currentFile = file;
  dropText.textContent = DROP_PROMPT;
  // Screen readers cannot see the photo, so the button also says its file name.
  dropZone.setAttribute("aria-label", file ? `${file.name}. ${DROP_PROMPT}` : DROP_PROMPT);
  if (!file) {
    previewImg.classList.add("hidden");
    dropZone.classList.remove("has-preview");
    previewImg.removeAttribute("src");
    syncGenerateEnabled();
    return;
  }
  const r = new FileReader();
  r.onload = () => {
    if (currentFile !== file) return;
    previewImg.src = /** @type {string} */ (r.result);
  };
  r.readAsDataURL(file);
  syncGenerateEnabled();
}

previewImg.addEventListener("load", () => {
  previewImg.classList.remove("hidden");
  dropZone.classList.add("has-preview");
});
// The browser cannot show every photo SHARP can read (HEIC in most browsers):
// name the file instead.
previewImg.addEventListener("error", () => {
  if (!currentFile) return;
  dropText.textContent = currentFile.name;
  previewImg.classList.add("hidden");
  dropZone.classList.remove("has-preview");
});

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const f = e.dataTransfer?.files?.[0];
  if (f && f.type.startsWith("image/")) setPreviewFile(f);
  else if (f && /\.(heic|heif)$/i.test(f.name)) setPreviewFile(f);
});

fileInput.addEventListener("change", () => {
  const f = fileInput.files?.[0];
  setPreviewFile(f || null);
});

function syncMaxSplatsInputDisabled() {
  if (!limitSplatsCheck || !maxSplatsInput) return;
  maxSplatsInput.disabled = !limitSplatsCheck.checked;
  if (decimateSelect) decimateSelect.disabled = !limitSplatsCheck.checked;
  syncFastNote();
}

/** Say that Uniform will run while Fast is chosen and the server cannot run it. */
function syncFastNote() {
  if (!fastNote) return;
  fastNote.hidden =
    fastAvailable || !limitSplatsCheck.checked || decimateSelect?.value !== "fast";
}

decimateSelect?.addEventListener("change", syncFastNote);

limitSplatsCheck.addEventListener("change", syncMaxSplatsInputDisabled);
syncMaxSplatsInputDisabled();

function syncSpzVersionDisabled() {
  if (spzVersionSelect) spzVersionSelect.disabled = !exportSpzCheck.checked;
}

exportSpzCheck.addEventListener("change", syncSpzVersionDisabled);
syncSpzVersionDisabled();

btnGenerate.addEventListener("click", async () => {
  if (!currentFile) return;
  if (modelState !== "ready") {
    setStatus("Download the SHARP model first", "error");
    return;
  }
  const fd = new FormData();
  fd.append("file", currentFile, currentFile.name);
  fd.append("sharp_size", sharpSizeSelect?.value || "1536");
  if (limitSplatsCheck.checked) {
    fd.append("limit_splats", "1");
    const raw = parseInt(maxSplatsInput.value, 10);
    const n = Number.isFinite(raw) && raw >= 1 ? Math.min(raw, 10_000_000) : 500_000;
    fd.append("max_splats", String(n));
    fd.append("decimate", decimateSelect?.value || "uniform");
  }
  fd.append("export_spz", exportSpzCheck.checked ? "1" : "0");
  if (exportSpzCheck.checked) fd.append("spz_version", spzVersionSelect?.value || "3");
  setStatus("Generating…", "working");
  setGenerating(true);
  syncGenerateEnabled();
  try {
    const res = await fetch("/api/generate", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (res.status === 503 && (data.error === "model_not_ready" || data.error === "model_downloading")) {
        if (data.model) renderModelStatus(data.model);
        else await loadModelStatus();
        setStatus("SHARP model not ready - download first", "error");
      } else {
        setStatusError(
          data.error || `Error ${res.status}`,
          data.log_url || null
        );
      }
      setGenerating(false);
      syncGenerateEnabled();
      return;
    }
    viewerShell.classList.remove("is-generating"); // the viewer shows its own progress
    await loadSplatUrl(data.ply_url);
    setSplatInfoFromApi(data);
    setStatus("Ready");
    await refreshScenes(data.id);
    setGenerating(false);
    syncGenerateEnabled();
  } catch (err) {
    console.error(err);
    if (!viewer) splatInfo.textContent = "Splats: -";
    setStatus("Network error", "error");
    setGenerating(false);
    syncGenerateEnabled();
  }
});

sceneSelect.addEventListener("change", async () => {
  const id = sceneSelect.value;
  if (!id) {
    if (splatInfo) splatInfo.textContent = "Splats: -";
    return;
  }
  setSplatInfoFromSelect();
  setStatus("Loading scene…", "working");
  try {
    await loadSplatUrl(`/api/scenes/${id}/splat.ply`);
    setStatus("Ready");
    setSplatInfoFromSelect();
  } catch (err) {
    console.error(err);
    splatInfo.textContent = "Splats: -";
    setStatus("Failed to load scene", "error");
  }
});

btnFullscreen.addEventListener("click", () => {
  const el = viewerShell;
  if (!el) return;
  if (document.fullscreenElement) {
    document.exitFullscreen();
  } else {
    el.requestFullscreen().catch(() => {});
  }
});

async function refreshScenes(selectId = null) {
  try {
    const res = await fetch("/api/scenes");
    const list = await res.json();
    sceneSelect.innerHTML = '<option value="">Previous scenes…</option>';
    for (const s of list) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.label || s.id;
      if (s.splat_count != null) {
        opt.dataset.splatCount = String(s.splat_count);
        if (s.splat_count_full != null) opt.dataset.splatCountFull = String(s.splat_count_full);
        if (s.splat_limit_applied) opt.dataset.splatLimited = "1";
        if (s.decimate_error) opt.dataset.decimateError = s.decimate_error;
        if (s.sharp_size != null) opt.dataset.sharpSize = String(s.sharp_size);
        if (s.elapsed_seconds != null && Number.isFinite(Number(s.elapsed_seconds))) {
          opt.dataset.elapsedSeconds = String(s.elapsed_seconds);
        }
      }
      if (s.spz_url) opt.dataset.spzUrl = s.spz_url;
      sceneSelect.appendChild(opt);
    }
    if (selectId) {
      sceneSelect.value = selectId;
    }
  } catch (_) {
    /* ignore */
  }
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    fastAvailable = h.fast_available !== false;
    syncFastNote();
    if (!h.ml_sharp_present) {
      setStatus("ml-sharp path missing - see server logs", "error");
    }
  } catch (_) {
    setStatus("Cannot reach API", "error");
  }
}

checkHealth();
// Banner/overlay already show "Loading…" from HTML until this resolves.
loadModelStatus();
refreshScenes();
