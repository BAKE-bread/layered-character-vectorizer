"use strict";

const $ = (id) => document.getElementById(id);

const PRESET_DEFAULTS = {
  standard: { label: "标准", regions: 44, tol: 1.45 },
  detailed: { label: "精细", regions: 68, tol: 0.95 },
  puzzle: { label: "谜题", regions: 22, tol: 2.35 },
};

const SHORT_LAYER_LABELS = {
  back_hair: "后发",
  lower_garment: "下装",
  legwear_footwear: "鞋袜",
  torso_upper: "上装",
  limbs_skin: "肢体",
  face: "面部",
  front_hair: "前发",
  accessories: "配饰",
};

let pendingFile = null;
let currentResult = null;
let currentPreset = "standard";
let currentView = "color"; // "color" | "neutral" | "compare"
let colorScope = "global"; // "global" | "single"
let selectedRegionId = null;
let colorSvgDoc = null;
let neutralSvgDoc = null;
let previewBgHex = null;
let previewTransparent = false;
let jobTicket = 0;
let editingShowcase = false;
let pendingSlotIndex = null;
let showcaseItems = [];
let activeShowcaseSlug = null;

// Per-draft edits preserved across preset switching:
// key = `${work_id}:${preset}` -> { globalEdits: {}, regionEdits: {}, hiddenLayers: Set, undoStack: [] }
const draftEditsMap = new Map();

function activeDraftKey() {
  return currentResult ? `${currentResult.work_id}:${currentResult.preset}` : null;
}

function getDraftState(key = activeDraftKey()) {
  if (!key) {
    return { globalEdits: {}, regionEdits: {}, hiddenLayers: new Set(), undoStack: [] };
  }
  if (!draftEditsMap.has(key)) {
    draftEditsMap.set(key, {
      globalEdits: {},
      regionEdits: {},
      hiddenLayers: new Set(),
      undoStack: [],
    });
  }
  return draftEditsMap.get(key);
}

function pushUndoSnapshot() {
  const st = getDraftState();
  st.undoStack.push({
    globalEdits: { ...st.globalEdits },
    regionEdits: { ...st.regionEdits },
    hiddenLayers: [...st.hiddenLayers],
  });
  if (st.undoStack.length > 24) st.undoStack.shift();
}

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

function applyTheme(theme) {
  const clean = theme === "mono" ? "mono" : "rose";
  document.documentElement.dataset.theme = clean;
  try {
    localStorage.setItem("papercut_theme", clean);
  } catch {
    // ignore storage errors
  }
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    const active = btn.dataset.themePick === clean;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });
}

function setDiagOpen(open) {
  const drawer = $("diagDrawer");
  drawer.hidden = !open;
  $("infoToggleBtn").setAttribute("aria-expanded", open ? "true" : "false");
  if (open) {
    drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function updateStorageUI(storage) {
  if (!storage) return;
  const wc = storage.work_cache;
  const out = storage.outputs;
  $("workPath").textContent = `${wc.path}（${storage.cached_characters} 角色 · ${wc.megabytes} MB）`;
  $("outputPath").textContent = `${out.path}（${out.files} 文件 · ${out.megabytes} MB）`;
}

function syncButtons() {
  const hasWork = Boolean(currentResult);
  const st = getDraftState();
  const hasEdits = Object.keys(st.globalEdits).length > 0 || Object.keys(st.regionEdits).length > 0;
  $("generateBtn").disabled = !pendingFile && !hasWork;
  $("applyParamsBtn").disabled = !hasWork;
  $("adaptBgBtn").disabled = !hasWork;
  $("downloadSvgBtn").disabled = !hasWork;
  $("downloadPngBtn").disabled = !hasWork;
  $("saveDiskBtn").disabled = !hasWork;
  $("resetColorsBtn").disabled = !hasEdits;
  $("undoColorBtn").disabled = st.undoStack.length === 0;
  $("visibleOnlyWrap").hidden = !hasWork || st.hiddenLayers.size === 0;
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

function effectiveFillForPath(pathEl, draftState) {
  const rid = pathEl.getAttribute("data-region");
  const orig = pathEl.getAttribute("data-orig-fill");
  if (rid && draftState.regionEdits[rid]) return draftState.regionEdits[rid];
  if (orig && draftState.globalEdits[orig]) return draftState.globalEdits[orig];
  return orig || pathEl.getAttribute("fill") || "";
}

function applyPaperPreview(rootEl, isNeutral) {
  if (isNeutral) return;
  const bgRect = rootEl.querySelector("#paper-background");
  if (previewTransparent) {
    if (bgRect) bgRect.remove();
    return;
  }
  if (previewBgHex) {
    if (bgRect) {
      bgRect.setAttribute("fill", previewBgHex);
    } else {
      const ns = "http://www.w3.org/2000/svg";
      const rect = rootEl.ownerDocument.createElementNS(ns, "rect");
      rect.setAttribute("id", "paper-background");
      rect.setAttribute("data-layer", "background");
      rect.setAttribute("width", "100%");
      rect.setAttribute("height", "100%");
      rect.setAttribute("fill", previewBgHex);
      rootEl.insertBefore(rect, rootEl.firstChild);
    }
  }
}

function currentSerializedSvg() {
  const isNeutral = currentView === "neutral";
  const doc = isNeutral ? neutralSvgDoc : colorSvgDoc;
  if (!doc) return "";
  const st = getDraftState();
  const stripHidden = $("exportVisibleOnly").checked && st.hiddenLayers.size > 0;
  const clone = doc.documentElement.cloneNode(true);

  applyPaperPreview(clone, isNeutral);

  for (const layerKey of st.hiddenLayers) {
    clone.querySelectorAll(`g[data-layer="${layerKey}"]`).forEach((g) => {
      if (stripHidden) g.remove();
      else g.setAttribute("display", "none");
    });
  }

  if (!isNeutral) {
    clone.querySelectorAll("path[data-region]").forEach((p) => {
      const nextFill = effectiveFillForPath(p, st);
      if (nextFill) {
        p.setAttribute("fill", nextFill);
        if (p.hasAttribute("stroke")) p.setAttribute("stroke", nextFill);
      }
    });
  }
  return '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
}

function highlightAffectedShapes(origHex, regionId) {
  const stage = $("svgStage");
  const svg = stage.querySelector("svg");
  if (!svg) return;
  const st = getDraftState();
  const matchedLayers = new Set();
  let matchedCount = 0;

  svg.querySelectorAll("path[data-region]").forEach((p) => {
    const isHit =
      colorScope === "single" && regionId
        ? p.getAttribute("data-region") === String(regionId)
        : p.getAttribute("data-orig-fill") === origHex;
    p.classList.toggle("affected-shape", isHit);
    if (isHit) {
      matchedCount += 1;
      const lkey = p.getAttribute("data-layer");
      if (lkey) matchedLayers.add(lkey);
    }
  });
  stage.classList.toggle("dim-selection", matchedCount > 0);

  if (matchedCount > 0) {
    const hiddenMatched = [...matchedLayers].filter((k) => st.hiddenLayers.has(k));
    const layerNames = [...matchedLayers].map((k) => SHORT_LAYER_LABELS[k] || k).join("、");
    if (colorScope === "single" && regionId) {
      $("scopeHint").textContent = `已选中单块区域（所属图层：${layerNames}）`;
    } else {
      const hiddenNote = hiddenMatched.length ? `（含 ${hiddenMatched.length} 个已隐藏层）` : "";
      $("scopeHint").textContent = `同色联动将同时修改 ${matchedCount} 块（${layerNames}）${hiddenNote}`;
    }
  }
}

function clearShapeHighlight() {
  const stage = $("svgStage");
  stage.classList.remove("dim-selection");
  stage.querySelectorAll(".affected-shape").forEach((el) => el.classList.remove("affected-shape"));
}

function renderStageDom() {
  const stage = $("svgStage");
  const isNeutral = currentView === "neutral";
  const activeDoc = isNeutral ? neutralSvgDoc : colorSvgDoc;
  if (!activeDoc) return;

  const st = getDraftState();
  $("sourcePane").hidden = currentView !== "compare";
  $("canvasBoard").classList.toggle("compare-mode", currentView === "compare");
  $("vectorCaption").textContent = isNeutral ? "中性结构稿" : "点击画面色面可调色";

  const svgNode = activeDoc.documentElement.cloneNode(true);
  applyPaperPreview(svgNode, isNeutral);

  svgNode.querySelectorAll("g[data-layer]").forEach((g) => {
    const key = g.getAttribute("data-layer");
    if (st.hiddenLayers.has(key)) {
      g.style.display = "none";
    }
  });

  if (!isNeutral) {
    svgNode.querySelectorAll("path[data-region]").forEach((p) => {
      const orig = p.getAttribute("data-orig-fill");
      const rid = p.getAttribute("data-region");
      const fill = effectiveFillForPath(p, st);
      if (fill) {
        p.setAttribute("fill", fill);
        if (p.hasAttribute("stroke")) p.setAttribute("stroke", fill);
      }
      p.addEventListener("mouseenter", () => {
        if (orig) highlightAffectedShapes(orig, rid);
      });
      p.addEventListener("mouseleave", clearShapeHighlight);
      p.addEventListener("click", () => {
        if (!orig) return;
        selectedRegionId = rid;
        highlightAffectedShapes(orig, rid);
        if (colorScope === "single" && rid) {
          openSingleRegionColorPicker(rid, fill || orig);
          return;
        }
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

function openSingleRegionColorPicker(regionId, initialHex) {
  const picker = document.createElement("input");
  picker.type = "color";
  picker.value = /^#[0-9A-F]{6}$/i.test(initialHex) ? initialHex : "#888888";
  picker.style.position = "fixed";
  picker.style.opacity = "0";
  picker.style.pointerEvents = "none";
  document.body.append(picker);
  let snapshotSaved = false;
  picker.addEventListener("input", () => {
    if (!snapshotSaved) {
      pushUndoSnapshot();
      snapshotSaved = true;
    }
    const st = getDraftState();
    st.regionEdits[regionId] = picker.value.toUpperCase();
    renderStageDom();
    buildLayerInspector();
  });
  picker.addEventListener("change", () => picker.remove());
  picker.addEventListener("blur", () => setTimeout(() => picker.remove(), 120));
  picker.click();
}

function buildLayerInspector() {
  const container = $("layerList");
  container.replaceChildren();
  if (!currentResult) return;
  const st = getDraftState();

  for (const layer of currentResult.layers) {
    const isHidden = st.hiddenLayers.has(layer.key);
    const row = document.createElement("div");
    row.className = "layer-row" + (isHidden ? " hidden-layer" : "");

    const left = document.createElement("div");
    left.className = "layer-left";

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "layer-toggle";
    toggle.textContent = isHidden ? "隐藏" : "显示";
    toggle.addEventListener("click", () => {
      pushUndoSnapshot();
      if (st.hiddenLayers.has(layer.key)) st.hiddenLayers.delete(layer.key);
      else st.hiddenLayers.add(layer.key);
      buildLayerInspector();
      renderStageDom();
    });

    const title = document.createElement("span");
    title.className = "layer-name";
    const shortName = SHORT_LAYER_LABELS[layer.key] || layer.label_zh;
    title.textContent = `${shortName} ${layer.region_count}`;
    title.title = layer.label_zh;
    left.append(toggle, title);

    const dots = document.createElement("div");
    dots.className = "layer-dots";
    for (const hex of layer.swatches.slice(0, 4)) {
      const dot = document.createElement("span");
      dot.className = "layer-dot";
      dot.style.background = st.globalEdits[hex] || hex;
      dots.append(dot);
    }

    row.addEventListener("mouseenter", () => {
      const stage = $("svgStage");
      const target = stage.querySelector(`g[data-layer="${layer.key}"]`);
      if (target && !st.hiddenLayers.has(layer.key)) {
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
  const st = getDraftState();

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
    input.value = st.globalEdits[hex] || hex;
    input.dataset.orig = hex;
    input.title = `调整色块 ${hex}`;
    let dragSnap = false;
    input.addEventListener("mouseenter", () => highlightAffectedShapes(hex, null));
    input.addEventListener("focus", () => highlightAffectedShapes(hex, null));
    input.addEventListener("mouseleave", clearShapeHighlight);
    input.addEventListener("blur", () => {
      dragSnap = false;
      clearShapeHighlight();
    });
    input.addEventListener("input", () => {
      if (!dragSnap) {
        pushUndoSnapshot();
        dragSnap = true;
      }
      st.globalEdits[hex] = input.value.toUpperCase();
      renderStageDom();
      buildLayerInspector();
    });
    input.addEventListener("change", () => {
      dragSnap = false;
    });
    grid.append(input);
  }
}

// Atomic commit: fetch & parse BOTH SVGs first, re-check ticket BEFORE mutating UI state!
async function loadResultIntoStage(result, ticket) {
  const [colorXml, neutralXml] = await Promise.all([
    fetch(result.assets.svg).then((r) => {
      if (!r.ok) throw new Error("彩色矢量稿读取失败");
      return r.text();
    }),
    fetch(result.assets.neutral_svg).then((r) => {
      if (!r.ok) throw new Error("中性结构稿读取失败");
      return r.text();
    }),
  ]);
  // Prevent stale async response from overwriting a newer task!
  if (ticket !== jobTicket) return false;

  const parser = new DOMParser();
  const parsedColor = parser.parseFromString(colorXml, "image/svg+xml");
  const parsedNeutral = parser.parseFromString(neutralXml, "image/svg+xml");

  currentResult = result;
  colorSvgDoc = parsedColor;
  neutralSvgDoc = parsedNeutral;
  selectedRegionId = null;

  $("artTitle").textContent = result.title || "角色作品";
  $("sourceImg").src = result.assets.source;
  selectPresetUI(result.preset, false);

  const st = result.stats || {};
  $("metricsBar").textContent =
    `${result.width}×${result.height} · ${st.region_count || 0} 面 · ${st.unique_colors || 0} 色`;

  if (result.credit) {
    $("creditLine").hidden = false;
    $("creditLine").textContent = `素材许可：${result.credit}`;
  } else {
    $("creditLine").hidden = true;
  }

  buildSwatches();
  buildLayerInspector();
  renderStageDom();
  refreshStatusSnapshot();
  return true;
}

async function pollJob(jobId, ticket) {
  while (ticket === jobTicket) {
    const job = await apiJson(`/api/jobs/${jobId}`);
    if (ticket !== jobTicket) return;
    if (job.status === "ready" && job.result) {
      const committed = await loadResultIntoStage(job.result, ticket);
      if (committed) {
        const label = PRESET_DEFAULTS[job.result.preset]?.label || job.result.preset;
        setStatus(`${label} · 已就绪`);
      }
      return;
    }
    if (job.status === "failed") {
      setStatus(job.message || "生成未完成");
      syncButtons();
      return;
    }
    setStatus(job.message || "正在处理…");
    await new Promise((r) => setTimeout(r, 420));
  }
}

async function runUpload() {
  if (!pendingFile && currentResult) {
    return runRestylize(false);
  }
  if (!pendingFile) return;
  const fileToRun = pendingFile;
  const ticket = ++jobTicket;
  $("generateBtn").disabled = true;
  setStatus(`正在分析 ${fileToRun.name}…`);
  try {
    const params = new URLSearchParams({
      preset: currentPreset,
      filename: fileToRun.name,
      regions: $("regionsInput").value,
      tolerance: (Number($("tolInput").value) / 100).toFixed(4),
      background: $("paperColor").value,
      transparent: $("transparentBg").checked ? "1" : "0",
    });
    const job = await apiJson(`/api/jobs?${params.toString()}`, {
      method: "POST",
      body: fileToRun,
    });
    pendingFile = null;
    await pollJob(job.job_id, ticket);
  } catch (err) {
    if (ticket === jobTicket) setStatus(err.message);
  } finally {
    syncButtons();
  }
}

async function runRestylize(adaptBg = false) {
  if (!currentResult) return;
  const ticket = ++jobTicket;
  const snapTitle = currentResult.title;
  const snapCredit = currentResult.credit;
  const snapWorkId = currentResult.work_id;
  $("applyParamsBtn").disabled = true;
  $("adaptBgBtn").disabled = true;
  const presetLabel = PRESET_DEFAULTS[currentPreset]?.label || currentPreset;
  setStatus(adaptBg ? "正在按底色重算配色…" : `正在切换到「${presetLabel}」…`);
  try {
    const payload = {
      preset: currentPreset,
      title: snapTitle,
      regions: Number($("regionsInput").value),
      tolerance: Number((Number($("tolInput").value) / 100).toFixed(4)),
    };
    if (adaptBg) {
      payload.background = $("paperColor").value;
      payload.transparent = $("transparentBg").checked;
    }
    const updated = await apiJson(`/api/restylize/${snapWorkId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (ticket !== jobTicket) return;
    updated.credit = snapCredit;
    if (adaptBg) {
      previewBgHex = null;
      previewTransparent = false;
    }
    const committed = await loadResultIntoStage(updated, ticket);
    if (committed) {
      const doneLabel = PRESET_DEFAULTS[updated.preset]?.label || updated.preset;
      setStatus(`${doneLabel} · ${updated.stats.synthesis_seconds}s`);
    }
  } catch (err) {
    if (ticket === jobTicket) setStatus(err.message);
  } finally {
    syncButtons();
  }
}

async function openShowcase(slug, btnEl) {
  const ticket = ++jobTicket;
  pendingFile = null;
  previewBgHex = null;
  previewTransparent = false;
  activeShowcaseSlug = slug;
  document.querySelectorAll(".showcase-btn").forEach((b) => {
    const match = btnEl ? b === btnEl : b.dataset.slug === slug;
    b.classList.toggle("active", match);
  });
  setStatus("正在准备示例…");
  try {
    const job = await apiJson(`/api/showcase/${slug}?preset=${encodeURIComponent(currentPreset)}`, {
      method: "POST",
    });
    await pollJob(job.job_id, ticket);
  } catch (err) {
    if (ticket === jobTicket) setStatus(err.message);
  }
}

async function replaceShowcaseSlot(slotIndex, file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) {
    setStatus("示例图片超过 25 MB，请压缩后再试。");
    return;
  }
  setStatus(`正在更新示例 ${slotIndex + 1}…`);
  try {
    const params = new URLSearchParams({ title: file.name });
    const res = await apiJson(`/api/showcase-slot/${slotIndex}?${params.toString()}`, {
      method: "POST",
      body: file,
    });
    showcaseItems = res.examples || [];
    renderShowcaseGrid();
    await openShowcase(res.slug, null);
  } catch (err) {
    setStatus(err.message);
  }
}

async function resetShowcaseSlot(slotIndex) {
  setStatus(`正在恢复默认示例 ${slotIndex + 1}…`);
  try {
    const res = await apiJson(`/api/showcase-slot/${slotIndex}/reset`, { method: "POST" });
    showcaseItems = res.examples || [];
    renderShowcaseGrid();
    if (activeShowcaseSlug === res.slug) {
      await openShowcase(res.slug, null);
    } else {
      setStatus("已恢复默认示例");
    }
  } catch (err) {
    setStatus(err.message);
  }
}

function renderShowcaseGrid() {
  const list = $("showcaseList");
  list.replaceChildren();
  showcaseItems.forEach((ex) => {
    const card = document.createElement("div");
    card.className = "showcase-card";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "showcase-btn" + (activeShowcaseSlug === ex.slug ? " active" : "");
    btn.dataset.slug = ex.slug;
    btn.dataset.slot = String(ex.slot_index);

    const img = document.createElement("img");
    img.src = ex.thumb;
    img.alt = "";
    const label = document.createElement("span");
    label.textContent = ex.title;
    btn.append(img, label);

    btn.addEventListener("click", () => {
      if (editingShowcase) {
        pendingSlotIndex = ex.slot_index;
        $("slotFileInput").value = "";
        $("slotFileInput").click();
        return;
      }
      openShowcase(ex.slug, btn);
    });

    // Direct drag-and-drop onto any showcase slot card replaces it effortlessly
    btn.addEventListener("dragover", (e) => {
      e.preventDefault();
      btn.classList.add("slot-dragover");
    });
    btn.addEventListener("dragleave", () => btn.classList.remove("slot-dragover"));
    btn.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      btn.classList.remove("slot-dragover");
      const dropped = e.dataTransfer.files[0];
      if (dropped) replaceShowcaseSlot(ex.slot_index, dropped);
    });

    card.append(btn);

    if (editingShowcase) {
      const actions = document.createElement("div");
      actions.className = "slot-actions";

      const pickBtn = document.createElement("button");
      pickBtn.type = "button";
      pickBtn.className = "slot-mini-btn";
      pickBtn.textContent = "换图";
      pickBtn.addEventListener("click", () => {
        pendingSlotIndex = ex.slot_index;
        $("slotFileInput").value = "";
        $("slotFileInput").click();
      });
      actions.append(pickBtn);

      if (ex.is_custom) {
        const rstBtn = document.createElement("button");
        rstBtn.type = "button";
        rstBtn.className = "slot-mini-btn";
        rstBtn.textContent = "恢复";
        rstBtn.addEventListener("click", () => resetShowcaseSlot(ex.slot_index));
        actions.append(rstBtn);
      }
      card.append(actions);
    }

    list.append(card);
  });
}

function handleChosenFile(file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) {
    setStatus("图片超过 25 MB，请压缩后再试。");
    return;
  }
  pendingFile = file;
  document.querySelectorAll(".showcase-btn").forEach((b) => b.classList.remove("active"));
  setStatus(`已选择 ${file.name}，点击「生成设计」开始处理`);
  syncButtons();
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

async function refreshStatusSnapshot() {
  try {
    const status = await apiJson("/api/status");
    const m = status.models;
    const chip = $("infoToggleBtn");
    if (m.core_ready) {
      chip.classList.remove("chip-warn");
      $("deviceBadge").textContent = m.cuda_available ? "本机 GPU" : "本机 CPU";
      $("modelBadge").textContent = `${m.device_name}${m.sam2 ? " · SAM2 已启用" : ""}`;
    } else {
      chip.classList.add("chip-warn");
      $("deviceBadge").textContent = "环境待补齐";
      const miss = (m.missing_dependencies || []).join(", ");
      $("modelBadge").textContent = miss ? `缺少：${miss}` : "部分模型或依赖未就绪";
    }
    updateStorageUI(status.storage);
    return status;
  } catch (err) {
    setStatus(err.message);
    return null;
  }
}

function wireEvents() {
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themePick));
  });

  $("infoToggleBtn").addEventListener("click", () => setDiagOpen($("diagDrawer").hidden));
  $("footerDiagBtn").addEventListener("click", () => setDiagOpen($("diagDrawer").hidden));
  $("closeDiagBtn").addEventListener("click", () => setDiagOpen(false));

  $("editShowcaseBtn").addEventListener("click", () => {
    editingShowcase = !editingShowcase;
    $("editShowcaseBtn").textContent = editingShowcase ? "完成" : "更换";
    $("showcaseEditHint").hidden = !editingShowcase;
    renderShowcaseGrid();
  });
  $("slotFileInput").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file && pendingSlotIndex !== null) {
      const idx = pendingSlotIndex;
      pendingSlotIndex = null;
      replaceShowcaseSlot(idx, file);
    }
  });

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
        runRestylize(false);
      }
    });
  });

  $("regionsInput").addEventListener("input", (e) => {
    $("regionsVal").textContent = e.target.value;
  });
  $("tolInput").addEventListener("input", (e) => {
    $("tolVal").textContent = `${Number(e.target.value).toFixed(2)}%`;
  });

  // Live background preview ONLY — never silently mutates character colors!
  $("paperColor").addEventListener("input", (e) => {
    previewBgHex = e.target.value.toUpperCase();
    previewTransparent = false;
    $("transparentBg").checked = false;
    renderStageDom();
  });
  $("transparentBg").addEventListener("change", (e) => {
    previewTransparent = e.target.checked;
    renderStageDom();
  });

  $("generateBtn").addEventListener("click", runUpload);
  $("applyParamsBtn").addEventListener("click", () => runRestylize(false));
  $("adaptBgBtn").addEventListener("click", () => runRestylize(true));

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentView = btn.dataset.view;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderStageDom();
    });
  });

  document.querySelectorAll(".mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      colorScope = btn.dataset.scope;
      document.querySelectorAll(".mini-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", active ? "true" : "false");
      });
      $("scopeHint").textContent =
        colorScope === "single"
          ? "当前仅修改点中的单块区域。"
          : "点选色块即可联动修改同色区域。";
    });
  });

  $("showAllLayersBtn").addEventListener("click", () => {
    const st = getDraftState();
    if (st.hiddenLayers.size === 0) return;
    pushUndoSnapshot();
    st.hiddenLayers.clear();
    buildLayerInspector();
    renderStageDom();
  });

  $("undoColorBtn").addEventListener("click", () => {
    const st = getDraftState();
    const prev = st.undoStack.pop();
    if (!prev) return;
    st.globalEdits = prev.globalEdits;
    st.regionEdits = prev.regionEdits;
    st.hiddenLayers = new Set(prev.hiddenLayers);
    buildSwatches();
    buildLayerInspector();
    renderStageDom();
  });

  $("resetColorsBtn").addEventListener("click", () => {
    pushUndoSnapshot();
    const st = getDraftState();
    st.globalEdits = {};
    st.regionEdits = {};
    buildSwatches();
    buildLayerInspector();
    renderStageDom();
  });

  // Atomic export snapshot captured synchronously at click time
  $("downloadSvgBtn").addEventListener("click", () => {
    if (!currentResult) return;
    const xml = currentSerializedSvg();
    if (!xml) return;
    const stem = (currentResult.title || "character").replace(/\.[^.]+$/, "");
    const suffix = currentView === "neutral" ? "neutral" : currentResult.preset;
    triggerDownload(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }), `${stem}-${suffix}.svg`);
  });

  $("downloadPngBtn").addEventListener("click", async () => {
    if (!currentResult) return;
    const snapXml = currentSerializedSvg();
    if (!snapXml) return;
    const snapW = currentResult.width;
    const snapH = currentResult.height;
    const stem = (currentResult.title || "character").replace(/\.[^.]+$/, "");
    const suffix = currentView === "neutral" ? "neutral" : currentResult.preset;
    const filename = `${stem}-${suffix}.png`;

    const svgBlob = new Blob([snapXml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const canvas = document.createElement("canvas");
      canvas.width = snapW;
      canvas.height = snapH;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, snapW, snapH);
      canvas.toBlob((pngBlob) => {
        if (pngBlob) triggerDownload(pngBlob, filename);
      }, "image/png");
    } finally {
      URL.revokeObjectURL(url);
    }
  });

  $("saveDiskBtn").addEventListener("click", async () => {
    if (!currentResult) return;
    const snapXml = currentSerializedSvg();
    if (!snapXml) return;
    const snapTitle = currentResult.title || "character";
    try {
      const res = await apiJson("/api/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: snapTitle, svg: snapXml }),
      });
      setStatus(`已保存副本至 ${res.path}`);
      refreshStatusSnapshot();
    } catch (err) {
      setStatus(err.message);
    }
  });
}

(async function init() {
  try {
    applyTheme(localStorage.getItem("papercut_theme") || "rose");
  } catch {
    applyTheme("rose");
  }
  wireEvents();
  const status = await refreshStatusSnapshot();
  if (!status) return;

  showcaseItems = status.examples || [];
  renderShowcaseGrid();
  if (showcaseItems.length > 0) {
    openShowcase(showcaseItems[0].slug, null);
  }
})();
