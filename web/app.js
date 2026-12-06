"use strict";

const $ = (id) => document.getElementById(id);

const PRESET_DEFAULTS = {
  standard: { label: "标准层构", regions: 44, tol: 1.45 },
  detailed: { label: "精细折面", regions: 68, tol: 0.95 },
  puzzle: { label: "印象谜题", regions: 22, tol: 2.35 },
};

let pendingFile = null;
let currentResult = null;
let currentPreset = "standard";
let currentView = "color"; // "color" | "neutral" | "compare"
let colorSvgDoc = null;
let neutralSvgDoc = null;
let baseFills = []; // [{pathId, initialHex}]
let colorEdits = {}; // {initialHex: newHex}
let hiddenLayers = new Set();
let jobTicket = 0;

function setStatus(text) {
  $("statusText").textContent = text;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `请求失败 (${res.status})`);
  }
  return data;
}

function updateStorageUI(storage) {
  if (!storage) return;
  const wc = storage.work_cache;
  const out = storage.outputs;
  $("workPath").textContent = `${wc.path}（已缓存 ${storage.cached_characters} 角色 · ${wc.megabytes} MB）`;
  $("outputPath").textContent = `${out.path}（${out.files} 文件 · ${out.megabytes} MB）`;
}

function syncButtons() {
  const hasWork = Boolean(currentResult);
  $("generateBtn").disabled = !pendingFile && !hasWork;
  $("applyParamsBtn").disabled = !hasWork;
  $("downloadSvgBtn").disabled = !hasWork;
  $("downloadPngBtn").disabled = !hasWork;
  $("saveDiskBtn").disabled = !hasWork;
  $("resetColorsBtn").disabled = Object.keys(colorEdits).length === 0;
}

function selectPresetUI(preset, syncSliders = true) {
  currentPreset = preset;
  document.querySelectorAll(".preset-card").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === preset);
  });
  if (syncSliders && PRESET_DEFAULTS[preset]) {
    $("regionsInput").value = String(PRESET_DEFAULTS[preset].regions);
    $("regionsVal").textContent = String(PRESET_DEFAULTS[preset].regions);
    $("tolInput").value = PRESET_DEFAULTS[preset].tol.toFixed(2);
    $("tolVal").textContent = `${PRESET_DEFAULTS[preset].tol.toFixed(2)}%`;
  }
}

function currentSerializedSvg() {
  const doc = currentView === "neutral" ? neutralSvgDoc : colorSvgDoc;
  if (!doc) return "";
  const clone = doc.documentElement.cloneNode(true);
  for (const layerKey of hiddenLayers) {
    clone.querySelectorAll(`g[data-layer="${layerKey}"]`).forEach((g) => g.setAttribute("display", "none"));
  }
  if (currentView !== "neutral") {
    clone.querySelectorAll("path[data-region]").forEach((p) => {
      const orig = p.getAttribute("data-orig-fill");
      if (orig && colorEdits[orig]) {
        p.setAttribute("fill", colorEdits[orig]);
        if (p.hasAttribute("stroke")) p.setAttribute("stroke", colorEdits[orig]);
      }
    });
  }
  return '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
}

function renderStageDom() {
  const stage = $("svgStage");
  const activeDoc = currentView === "neutral" ? neutralSvgDoc : colorSvgDoc;
  if (!activeDoc) return;

  $("sourcePane").hidden = currentView !== "compare";
  $("canvasBoard").classList.toggle("compare-mode", currentView === "compare");
  $("vectorCaption").textContent =
    currentView === "neutral"
      ? "中性结构底稿（与彩图严格共享几何顶点）"
      : "分层多边形 SVG（点击色面可定位对应色板）";

  const svgNode = activeDoc.documentElement.cloneNode(true);
  svgNode.querySelectorAll("g[data-layer]").forEach((g) => {
    const key = g.getAttribute("data-layer");
    if (hiddenLayers.has(key)) {
      g.style.display = "none";
    }
  });

  if (currentView !== "neutral") {
    svgNode.querySelectorAll("path[data-region]").forEach((p) => {
      const orig = p.getAttribute("data-orig-fill");
      if (orig && colorEdits[orig]) {
        p.setAttribute("fill", colorEdits[orig]);
        if (p.hasAttribute("stroke")) p.setAttribute("stroke", colorEdits[orig]);
      }
      p.addEventListener("click", () => {
        if (!orig) return;
        const swatchInput = $("swatchGrid").querySelector(`input[data-orig="${orig}"]`);
        if (swatchInput) {
          $("swatchGrid").querySelectorAll(".swatch-item").forEach((s) => s.classList.remove("selected-swatch"));
          swatchInput.classList.add("selected-swatch");
          swatchInput.click();
        }
      });
    });
  }

  stage.replaceChildren(svgNode);
  syncButtons();
}

function buildLayerInspector() {
  const container = $("layerList");
  container.replaceChildren();
  if (!currentResult) return;

  for (const layer of currentResult.layers) {
    const row = document.createElement("div");
    row.className = "layer-row" + (hiddenLayers.has(layer.key) ? " hidden-layer" : "");

    const left = document.createElement("div");
    left.className = "layer-left";

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "layer-toggle";
    toggle.textContent = hiddenLayers.has(layer.key) ? "已隐藏" : "显示中";
    toggle.addEventListener("click", () => {
      if (hiddenLayers.has(layer.key)) hiddenLayers.delete(layer.key);
      else hiddenLayers.add(layer.key);
      buildLayerInspector();
      renderStageDom();
    });

    const title = document.createElement("span");
    title.textContent = `${layer.label_zh} (${layer.region_count})`;
    left.append(toggle, title);

    const dots = document.createElement("div");
    dots.className = "layer-dots";
    for (const hex of layer.swatches.slice(0, 5)) {
      const dot = document.createElement("span");
      dot.className = "layer-dot";
      dot.style.background = colorEdits[hex] || hex;
      dots.append(dot);
    }

    row.addEventListener("mouseenter", () => {
      const stage = $("svgStage");
      const target = stage.querySelector(`g[data-layer="${layer.key}"]`);
      if (target && !hiddenLayers.has(layer.key)) {
        stage.classList.add("dim-others");
        target.classList.add("highlight-layer");
      }
    });
    row.addEventListener("mouseleave", () => {
      const stage = $("svgStage");
      stage.classList.remove("dim-others");
      stage.querySelectorAll(".highlight-layer").forEach((el) => el.classList.remove("highlight-layer"));
    });

    row.append(left, dots);
    container.append(row);
  }
}

function buildSwatches() {
  const grid = $("swatchGrid");
  grid.replaceChildren();
  if (!colorSvgDoc) return;

  const counts = new Map();
  colorSvgDoc.querySelectorAll("path[data-region]").forEach((p) => {
    const fill = (p.getAttribute("fill") || "").toUpperCase();
    if (/^#[0-9A-F]{6}$/.test(fill)) {
      p.setAttribute("data-orig-fill", fill);
      counts.set(fill, (counts.get(fill) || 0) + 1);
    }
  });

  for (const [hex] of [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 32)) {
    const input = document.createElement("input");
    input.type = "color";
    input.className = "swatch-item";
    input.value = colorEdits[hex] || hex;
    input.dataset.orig = hex;
    input.title = `调整色块 ${hex}`;
    input.addEventListener("input", () => {
      colorEdits[hex] = input.value.toUpperCase();
      renderStageDom();
      buildLayerInspector();
    });
    grid.append(input);
  }
}

async function loadResultIntoStage(result) {
  currentResult = result;
  colorEdits = {};
  hiddenLayers.clear();
  $("artTitle").textContent = result.title || "角色作品";
  $("sourceImg").src = result.assets.source;
  selectPresetUI(result.preset, false);

  const [colorXml, neutralXml] = await Promise.all([
    fetch(result.assets.svg).then((r) => r.text()),
    fetch(result.assets.neutral_svg).then((r) => r.text()),
  ]);

  const parser = new DOMParser();
  colorSvgDoc = parser.parseFromString(colorXml, "image/svg+xml");
  neutralSvgDoc = parser.parseFromString(neutralXml, "image/svg+xml");

  const st = result.stats || {};
  $("metricsBar").textContent =
    `${result.width}×${result.height} · ${st.region_count || 0} 色面 · ` +
    `${st.vertex_count || 0} 顶点 · ${st.unique_colors || 0} 纯色 · ${st.elapsed_seconds ?? "-"}s`;

  if (result.credit) {
    $("creditLine").hidden = false;
    $("creditLine").textContent = `素材来源说明：${result.credit}`;
  } else {
    $("creditLine").hidden = true;
  }

  buildSwatches();
  buildLayerInspector();
  renderStageDom();
  refreshStatusSnapshot();
}

async function pollJob(jobId, ticket) {
  while (ticket === jobTicket) {
    const job = await apiJson(`/api/jobs/${jobId}`);
    if (ticket !== jobTicket) return;
    if (job.status === "ready" && job.result) {
      setStatus(job.result.stats?.perception_cached ? "已从本机感知缓存完成重构" : "分层矢量稿已生成");
      await loadResultIntoStage(job.result);
      return;
    }
    if (job.status === "failed") {
      setStatus(job.message || "处理未完成");
      syncButtons();
      return;
    }
    setStatus(job.message || "正在处理…");
    await new Promise((r) => setTimeout(r, 450));
  }
}

async function runUpload() {
  if (!pendingFile && currentResult) {
    return runRestylize();
  }
  if (!pendingFile) return;
  const ticket = ++jobTicket;
  $("generateBtn").disabled = true;
  setStatus(`正在上传并分析 ${pendingFile.name} …`);
  try {
    const params = new URLSearchParams({
      preset: currentPreset,
      filename: pendingFile.name,
      regions: $("regionsInput").value,
      tolerance: (Number($("tolInput").value) / 100).toFixed(4),
      background: $("paperColor").value,
      transparent: $("transparentBg").checked ? "1" : "0",
    });
    const job = await apiJson(`/api/jobs?${params.toString()}`, {
      method: "POST",
      body: pendingFile,
    });
    pendingFile = null;
    await pollJob(job.job_id, ticket);
  } catch (err) {
    if (ticket === jobTicket) setStatus(err.message);
  } finally {
    syncButtons();
  }
}

async function runRestylize() {
  if (!currentResult) return;
  const ticket = ++jobTicket;
  $("applyParamsBtn").disabled = true;
  setStatus("正在基于本机感知缓存重算几何切面…");
  try {
    const payload = {
      preset: currentPreset,
      title: currentResult.title,
      regions: Number($("regionsInput").value),
      tolerance: Number((Number($("tolInput").value) / 100).toFixed(4)),
      background: $("paperColor").value,
      transparent: $("transparentBg").checked,
    };
    const updated = await apiJson(`/api/restylize/${currentResult.work_id}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (ticket !== jobTicket) return;
    updated.credit = currentResult.credit;
    const presetLabel = (PRESET_DEFAULTS[updated.preset] && PRESET_DEFAULTS[updated.preset].label) || updated.preset;
    setStatus(`已切换至「${presetLabel}」（重算耗时 ${updated.stats.synthesis_seconds}s）`);
    await loadResultIntoStage(updated);
  } catch (err) {
    if (ticket === jobTicket) setStatus(err.message);
  } finally {
    syncButtons();
  }
}

async function openShowcase(slug, btnEl) {
  const ticket = ++jobTicket;
  pendingFile = null;
  document.querySelectorAll(".showcase-btn").forEach((b) => b.classList.toggle("active", b === btnEl));
  setStatus("正在加载实测角色样张…");
  try {
    const job = await apiJson(`/api/showcase/${slug}?preset=${encodeURIComponent(currentPreset)}`, {
      method: "POST",
    });
    await pollJob(job.job_id, ticket);
  } catch (err) {
    if (ticket === jobTicket) setStatus(err.message);
  }
}

function handleChosenFile(file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) {
    setStatus("图片大小超过 25 MB 上限，请压缩后再试。");
    return;
  }
  pendingFile = file;
  document.querySelectorAll(".showcase-btn").forEach((b) => b.classList.remove("active"));
  const previewUrl = URL.createObjectURL(file);
  $("sourceImg").src = previewUrl;
  $("sourcePane").hidden = false;
  $("artTitle").textContent = file.name;
  setStatus("已就绪，点击左侧「生成分层矢量稿」开始构建。");
  syncButtons();
}

function triggerDownload(blob, ext) {
  const stem = ((currentResult && currentResult.title) || "character").replace(/\.[^.]+$/, "");
  const suffix = currentView === "neutral" ? "neutral" : currentPreset;
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${stem}-${suffix}.${ext}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

async function refreshStatusSnapshot() {
  try {
    const status = await apiJson("/api/status");
    const m = status.models;
    $("deviceBadge").textContent = m.cuda_available ? `● GPU 加速 (${m.device_name})` : "● CPU 离线推理";
    $("modelBadge").textContent = m.core_ready
      ? `核心模型已齐备${m.sam2 ? " · SAM2 已启用" : ""}`
      : "部分本地模型缺失";
    updateStorageUI(status.storage);
    return status;
  } catch (err) {
    setStatus(err.message);
    return null;
  }
}

function wireEvents() {
  $("fileInput").addEventListener("change", (e) => handleChosenFile(e.target.files[0]));
  const dz = $("dropzone");
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    handleChosenFile(e.dataTransfer.files[0]);
  });

  document.querySelectorAll(".preset-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectPresetUI(btn.dataset.preset, true);
      if (currentResult && !pendingFile) {
        runRestylize();
      }
    });
  });

  $("regionsInput").addEventListener("input", (e) => {
    $("regionsVal").textContent = e.target.value;
  });
  $("tolInput").addEventListener("input", (e) => {
    $("tolVal").textContent = `${Number(e.target.value).toFixed(2)}%`;
  });

  $("generateBtn").addEventListener("click", runUpload);
  $("applyParamsBtn").addEventListener("click", runRestylize);

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentView = btn.dataset.view;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderStageDom();
    });
  });

  $("showAllLayersBtn").addEventListener("click", () => {
    hiddenLayers.clear();
    buildLayerInspector();
    renderStageDom();
  });

  $("resetColorsBtn").addEventListener("click", () => {
    colorEdits = {};
    buildSwatches();
    buildLayerInspector();
    renderStageDom();
  });

  $("downloadSvgBtn").addEventListener("click", () => {
    const xml = currentSerializedSvg();
    if (!xml) return;
    triggerDownload(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }), "svg");
  });

  $("downloadPngBtn").addEventListener("click", async () => {
    const xml = currentSerializedSvg();
    if (!xml || !currentResult) return;
    const svgBlob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const canvas = document.createElement("canvas");
      canvas.width = currentResult.width;
      canvas.height = currentResult.height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((pngBlob) => {
        if (pngBlob) triggerDownload(pngBlob, "png");
      }, "image/png");
    } finally {
      URL.revokeObjectURL(url);
    }
  });

  $("saveDiskBtn").addEventListener("click", async () => {
    const xml = currentSerializedSvg();
    if (!xml || !currentResult) return;
    try {
      const res = await apiJson("/api/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: currentResult.title, svg: xml }),
      });
      setStatus(`已落盘至 ${res.path}`);
      refreshStatusSnapshot();
    } catch (err) {
      setStatus(err.message);
    }
  });
}

(async function init() {
  wireEvents();
  const status = await refreshStatusSnapshot();
  if (!status) return;

  const list = $("showcaseList");
  list.replaceChildren();
  status.examples.forEach((ex, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "showcase-btn";
    const img = document.createElement("img");
    img.src = ex.thumb;
    img.alt = "";
    const label = document.createElement("span");
    label.textContent = ex.title;
    btn.append(img, label);
    btn.addEventListener("click", () => openShowcase(ex.slug, btn));
    list.append(btn);
    if (idx === 0) {
      openShowcase(ex.slug, btn);
    }
  });
})();
