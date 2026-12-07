"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const API_KEY_STORAGE = "hcr.apiKey";
const state = {
  file: null,
  hasInk: false,
  lastPrediction: null,
  busy: false,
};

/* ── API helper ─────────────────────────────────────────── */
function apiKey() {
  return localStorage.getItem(API_KEY_STORAGE) || "";
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const key = apiKey();
  if (key) headers.set("X-API-Key", key);
  const response = await fetch(path, { ...options, headers });
  let payload = null;
  const type = response.headers.get("content-type") || "";
  if (type.includes("application/json")) {
    payload = await response.json().catch(() => null);
  }
  if (!response.ok) {
    const detail = payload && (payload.detail || payload.message);
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg || item).join(", ")
      : detail || `Request failed (${response.status})`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return payload;
}

/* ── health ─────────────────────────────────────────────── */
async function checkHealth() {
  const wrap = $("#serverState");
  const label = $("#serverLabel");
  try {
    const health = await api("/health");
    const ok = health.status === "ok" && health.model_ready;
    wrap.className = "server-state " + (ok ? "is-ok" : "is-warn");
    label.textContent = ok ? "model ready" : "model missing";
    wrap.title = ok
      ? `API v${health.version} · database ${health.database}`
      : "The CRNN checkpoint is not trained yet. See /docs or the README.";
  } catch (error) {
    wrap.className = "server-state is-down";
    label.textContent = "offline";
    wrap.title = error.message;
  }
}

/* ── tabs ───────────────────────────────────────────────── */
function initTabs() {
  const tabs = $(".tabs");
  $$(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".tab").forEach((item) => {
        item.classList.toggle("is-active", item === tab);
        item.setAttribute("aria-selected", String(item === tab));
      });
      tabs.dataset.active = tab.dataset.tab;
      $$(".tabpane").forEach((pane) => {
        pane.classList.toggle("is-active", pane.dataset.pane === tab.dataset.tab);
      });
      // The canvas has no layout while its pane is hidden, so measure it now.
      if (tab.dataset.tab === "draw") requestAnimationFrame(sizeCanvas);
    });
  });
  tabs.dataset.active = "upload";
}

/* ── upload ─────────────────────────────────────────────── */
function setFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("That file is not an image. Upload a PNG, JPEG or WebP.");
    return;
  }
  if (file.size > 8 * 1024 * 1024) {
    showError("That image is larger than 8 MB. Try a smaller one.");
    return;
  }
  state.file = file;
  $("#fileName").textContent = file.name || "pasted-image.png";
  const preview = $("#preview");
  preview.src = URL.createObjectURL(file);
  $("#previewWrap").hidden = false;
  $("#dropzone").hidden = true;
  clearError();
}

function clearFile() {
  state.file = null;
  $("#preview").removeAttribute("src");
  $("#previewWrap").hidden = true;
  $("#dropzone").hidden = false;
  $("#fileInput").value = "";
}

function initUpload() {
  const dropzone = $("#dropzone");
  const input = $("#fileInput");

  input.addEventListener("change", () => setFile(input.files[0]));
  $("#removeFile").addEventListener("click", clearFile);

  ["dragenter", "dragover"].forEach((event) => {
    dropzone.addEventListener(event, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-over");
    });
  });
  ["dragleave", "drop"].forEach((event) => {
    dropzone.addEventListener(event, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-over");
    });
  });
  dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

  window.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((entry) => entry.type.startsWith("image/"));
    if (item) setFile(item.getAsFile());
  });
}

/* ── canvas ─────────────────────────────────────────────── */
const canvasState = { drawing: false, last: null, brush: 4 };

function paintBackground() {
  const ctx = $("#canvas").getContext("2d");
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, $("#canvas").width, $("#canvas").height);
  ctx.restore();
}

function sizeCanvas() {
  const canvas = $("#canvas");
  const ctx = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return; // hidden pane: size again when shown
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const snapshot = state.hasInk ? canvas.toDataURL("image/png") : null;
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  paintBackground();
  if (snapshot) {
    const image = new Image();
    image.onload = () => ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    image.src = snapshot;
  }
}

function canvasPoint(event) {
  const canvas = $("#canvas");
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * canvas.width,
    y: ((event.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function initCanvas() {
  const canvas = $("#canvas");
  const ctx = canvas.getContext("2d");
  sizeCanvas();
  paintBackground();

  const start = (event) => {
    event.preventDefault();
    canvasState.drawing = true;
    canvasState.last = canvasPoint(event);
    canvas.setPointerCapture?.(event.pointerId);
    draw(event);
  };
  const draw = (event) => {
    if (!canvasState.drawing) return;
    const point = canvasPoint(event);
    const dpr = canvas.width / canvas.getBoundingClientRect().width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = canvasState.brush * dpr;
    ctx.beginPath();
    ctx.moveTo(canvasState.last.x, canvasState.last.y);
    ctx.lineTo(point.x, point.y);
    ctx.stroke();
    canvasState.last = point;
    if (!state.hasInk) {
      state.hasInk = true;
      clearError();
    }
  };
  const stop = () => {
    canvasState.drawing = false;
    canvasState.last = null;
  };

  canvas.addEventListener("pointerdown", start);
  canvas.addEventListener("pointermove", draw);
  canvas.addEventListener("pointerup", stop);
  canvas.addEventListener("pointerleave", stop);
  canvas.addEventListener("pointercancel", stop);

  $("#brush").addEventListener("input", (event) => {
    canvasState.brush = Number(event.target.value);
  });
  $("#clearCanvas").addEventListener("click", () => {
    state.hasInk = false;
    paintBackground();
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(sizeCanvas, 150);
  });
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(sizeCanvas, 100);
    }).observe(canvas);
  }
}

function canvasBlob() {
  return new Promise((resolve) => $("#canvas").toBlob(resolve, "image/png"));
}

/* ── result rendering ───────────────────────────────────── */
function setStatus(text, kind = "") {
  const pill = $("#statusPill");
  pill.textContent = text;
  pill.className = "status-pill" + (kind ? ` is-${kind}` : "");
}

function showError(message) {
  $("#errorBox").hidden = false;
  $("#errorMessage").textContent = message;
  setStatus("Error", "error");
}

function clearError() {
  $("#errorBox").hidden = true;
  $("#errorMessage").textContent = "";
}

function renderResult(prediction) {
  state.lastPrediction = prediction;
  clearError();

  const percent = Math.round((prediction.confidence || 0) * 100);
  $("#confidenceValue").textContent = percent + "%";
  $("#confidenceBar").style.width = Math.max(2, percent) + "%";
  $("#confidenceHint").textContent =
    percent >= 80
      ? "Strong match — the model is confident about this reading."
      : percent >= 50
        ? "Reasonable match; check ambiguous glyphs like O/0 and I/1."
        : "Low confidence — retrain on your writing style or try a cleaner crop.";

  $("#textOut").textContent = prediction.text || "";
  $("#timing").textContent = `${prediction.processing_ms} ms · ${prediction.mode}`;

  const lines = prediction.lines || [];
  $("#lines").hidden = lines.length <= 1;
  $("#lineList").innerHTML = lines
    .map((line, index) => {
      const label = lines.length > 1 ? `Line ${index + 1}` : "Crop";
      const text = line.text ? escapeHtml(line.text) : "<em>(blank)</em>";
      return `<li><span>${text}</span><span>${Math.round((line.confidence || 0) * 100)}%</span></li>`;
    })
    .join("");

  const warnings = prediction.warnings || [];
  $("#warnings").hidden = warnings.length === 0;
  $("#warningList").innerHTML = warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("");

  const annotatedWrap = $("#annotatedWrap");
  const annotated = $("#annotated");
  if (prediction.annotated_image) {
    annotated.src = prediction.annotated_image;
    annotatedWrap.hidden = false;
  } else {
    annotated.removeAttribute("src");
    annotatedWrap.hidden = true;
  }

  $("#emptyState").hidden = true;
  $("#resultBody").hidden = false;
  setStatus("Recognised", "ok");
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

/* ── recognise ──────────────────────────────────────────── */
async function recognise() {
  if (state.busy) return;
  clearError();

  const activeTab = $(".tabs").dataset.active;
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const form = new FormData();
  form.append("mode", mode);
  form.append("invert", $("#invert").checked ? "true" : "false");
  form.append("dilate", $("#dilate").value);

  if (activeTab === "draw") {
    if (!state.hasInk) {
      showError("Draw a character or word first, then press Recognise.");
      return;
    }
    const blob = await canvasBlob();
    form.append("file", blob, "drawing.png");
  } else {
    if (!state.file) {
      showError("Choose or drop an image first.");
      return;
    }
    form.append("file", state.file, state.file.name);
  }

  state.busy = true;
  const button = $("#recognise");
  button.disabled = true;
  button.classList.add("is-loading");
  button.querySelector(".btn-label").textContent = "Reading…";
  setStatus("Working", "busy");

  try {
    const prediction = await api("/v1/predict", { method: "POST", body: form });
    renderResult(prediction);
  } catch (error) {
    showError(
      error.status === 401
        ? "This server requires an API key. Add one with the API key button, then retry."
        : error.message
    );
  } finally {
    state.busy = false;
    button.disabled = false;
    button.classList.remove("is-loading");
    button.querySelector(".btn-label").textContent = "Recognise handwriting";
  }
}

function initResults() {
  $("#copyText").addEventListener("click", async () => {
    const text = $("#textOut").textContent;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      $("#copyText").textContent = "Copied";
      setTimeout(() => ($("#copyText").textContent = "Copy"), 1400);
    } catch {
      showError("Clipboard access was blocked by the browser.");
    }
  });

  $("#downloadAnnotated").addEventListener("click", () => {
    const source = state.lastPrediction?.annotated_image;
    if (!source) return;
    const link = document.createElement("a");
    link.href = source;
    link.download = "hcr-result.png";
    link.click();
  });
}

/* ── reset & advanced controls ──────────────────────────── */
function resetAll() {
  clearFile();
  state.hasInk = false;
  paintBackground();
  state.lastPrediction = null;
  $("#emptyState").hidden = false;
  $("#resultBody").hidden = true;
  $("#errorBox").hidden = true;
  $("#timing").textContent = "";
  setStatus("Ready");
}

function initControls() {
  $("#recognise").addEventListener("click", recognise);
  $("#reset").addEventListener("click", resetAll);

  $("#dilate").addEventListener("input", (event) => {
    $("#dilateOut").textContent = event.target.value;
  });

  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      recognise();
    }
  });
}

/* ── feedback ───────────────────────────────────────────── */
function initFeedback() {
  $("#feedbackForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const status = $("#feedbackStatus");
    const rating = document.querySelector('input[name="rating"]:checked');
    if (!rating) {
      status.textContent = "Pick a rating first.";
      status.className = "hint is-error";
      return;
    }
    status.textContent = "Sending…";
    status.className = "hint";
    try {
      await api("/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rating: Number(rating.value),
          message: $("#feedbackMessage").value.trim() || null,
          prediction: state.lastPrediction?.text || null,
          page: "web",
        }),
      });
      status.textContent = "Thanks — feedback saved.";
      status.className = "hint is-ok";
      $("#feedbackMessage").value = "";
      $$('input[name="rating"]').forEach((input) => (input.checked = false));
    } catch (error) {
      status.textContent = error.message;
      status.className = "hint is-error";
    }
  });
}

/* ── API key dialog ─────────────────────────────────────── */
function initKeyDialog() {
  const dialog = $("#keyDialog");
  $("#openKey").addEventListener("click", () => {
    $("#keyInput").value = apiKey();
    dialog.showModal();
  });
  dialog.addEventListener("close", () => {
    if (dialog.returnValue !== "save") return;
    const value = $("#keyInput").value.trim();
    if (value) localStorage.setItem(API_KEY_STORAGE, value);
    else localStorage.removeItem(API_KEY_STORAGE);
    dialog.returnValue = "";
  });
}

/* ── boot ───────────────────────────────────────────────── */
initTabs();
initUpload();
initCanvas();
initResults();
initControls();
initFeedback();
initKeyDialog();
checkHealth();
