// SVG geometry belongs to the vectorizer; paint-by-number state belongs to the player.
// Consumes Level v2: {version: 2, width, height, hasInk, svg, sourceSvg?, palette, regions, autoRegions}.

const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_ZOOM = 12;

export function drawing(text) {
  const root = new DOMParser().parseFromString(text, "image/svg+xml").documentElement;
  if (root.localName !== "svg" || !root.querySelector("#fills")) {
    throw Error("插画格式不完整，请换张照片试试。");
  }
  return document.importNode(root, true);
}

export function blank(root) {
  const hasInk = !!root.querySelector("#ink path, #ink rect");
  const paint = [...root.querySelectorAll("#canvas-bg,#fills rect,[data-region-idx]")];
  for (const el of paint) {
    el.setAttribute("fill", "#ffffff");
    if (!hasInk && el.hasAttribute("data-region-idx")) {
      el.setAttribute("stroke", "#9b9588");
      el.setAttribute("stroke-width", "0.85");
      el.setAttribute("vector-effect", "non-scaling-stroke");
    }
  }
  return root;
}

const $ = selector => document.querySelector(selector);
const clamp = (n, limit) => Math.min(limit, Math.max(-limit, n));
const clampRange = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
const mid = ([a, b]) => ({x: (a.x + b.x) / 2, y: (a.y + b.y) / 2});
const distance = ([a, b]) => Math.hypot(a.x - b.x, a.y - b.y);

function luminance(hex) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

function installHatchPattern(svg) {
  const step = 6;
  const defs = svgEl("defs");
  const pat = svgEl("pattern", {
    id: "sel-hatch",
    width: step,
    height: step,
    patternUnits: "userSpaceOnUse",
  });
  pat.append(
    svgEl("rect", {width: step, height: step, fill: "#ebe7de"}),
    svgEl("rect", {width: 2, height: step, fill: "#d4cec2"}),
  );
  defs.append(pat);
  svg.prepend(defs);
  return pat;
}

export function startGame(level, name, {photo, redraw = null, source, result, initialFilled = [], onProgress = null}) {
  if (level?.version !== 2 || !Array.isArray(level.palette) || !level.palette.length
      || !Array.isArray(level.regions) || !level.regions.length) {
    throw Error("关卡格式不兼容，请重新生成。");
  }

  const el = $("#board");
  const paletteEl = $("#palette");
  const svg = drawing(level.svg);
  const vbX = svg.viewBox.baseVal.x || 0;
  const vbY = svg.viewBox.baseVal.y || 0;
  const vbW = svg.viewBox.baseVal.width || level.width;
  const vbH = svg.viewBox.baseVal.height || level.height;
  const hatch = installHatchPattern(svg);
  const photoImg = $("#comparePhoto");
  const redrawImg = $("#compareRedraw");
  const svgImg = $("#compareSvg");
  const handles = [$("#compareHandle1"), $("#compareHandle2"), $("#compareHandle3")];
  const see = $("#see");

  const controller = new AbortController();
  const on = (target, type, cb, options = {}) =>
    target.addEventListener(type, cb, {...options, signal: controller.signal});

  const fillsGroup = svg.querySelector("#fills");
  const pathById = new Map(
    [...fillsGroup.querySelectorAll("[data-region-idx]")].map(p => [+p.dataset.regionIdx, p])
  );
  const baseNodes = [...svg.querySelectorAll("#canvas-bg,#fills rect")];
  const origFill = new Map([...pathById.values(), ...baseNodes].map(p => [p, p.getAttribute("fill")]));

  const paletteMap = new Map(level.palette.map(c => [c.id, c]));
  const regionById = new Map();
  const byColor = new Map(level.palette.map(c => [c.id, []]));

  for (const reg of level.regions) {
    const path = pathById.get(reg.id);
    if (!path || !paletteMap.has(reg.colorId)) {
      throw Error("色块数据缺失，请重新生成。");
    }
    regionById.set(reg.id, {...reg, path, hex: paletteMap.get(reg.colorId).hex});
    byColor.get(reg.colorId).push(reg.id);
  }
  const autoPaths = (level.autoRegions || []).map(id => pathById.get(id)).filter(Boolean);

  // Separate guide outlines layer (hidden per-region once filled, so shared edges
  // disappear automatically when both adjacent regions are filled) and number labels layer.
  const guidesGroup = svgEl("g", {id: "guides"});
  const labelsGroup = svgEl("g", {id: "labels"});
  const guideById = new Map();
  const labelById = new Map();

  for (const reg of regionById.values()) {
    const gAttrs = {
      class: "guide",
      "data-guide-idx": reg.id,
      d: reg.path.getAttribute("d") || "",
    };
    const fr = reg.path.getAttribute("fill-rule");
    if (fr) gAttrs["fill-rule"] = fr;
    const gPath = svgEl("path", gAttrs);
    guidesGroup.append(gPath);
    guideById.set(reg.id, gPath);

    const lbl = svgEl("text", {
      class: "lbl",
      "data-label-idx": reg.id,
      x: reg.x,
      y: reg.y,
      "text-anchor": "middle",
      "dominant-baseline": "central",
    });
    lbl.textContent = String(reg.colorId);
    labelsGroup.append(lbl);
    labelById.set(reg.id, lbl);
  }

  fillsGroup.after(guidesGroup);
  svg.append(labelsGroup);

  // Build bottom numeric palette swatches.
  const swatchByColor = new Map();
  paletteEl.replaceChildren();
  for (const c of level.palette) {
    const lum = luminance(c.hex);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "swatch";
    btn.dataset.colorId = String(c.id);
    btn.setAttribute("aria-pressed", "false");
    btn.innerHTML =
      `<span class="chip${lum > 220 ? " light-chip" : ""}" style="background:${c.hex};color:${lum > 152 ? "#1f1e1a" : "#ffffff"}">` +
        `<span class="num">${c.id}</span>` +
        `<svg class="done-mark" aria-hidden="true"><use href="#check-icon"/></svg>` +
      `</span>` +
      `<span class="rem">${c.count}</span>` +
      `<span class="sbar"><i style="width:0%"></i></span>`;
    on(btn, "click", () => selectColor(c.id, {scroll: true, triggerOneTap: true}));
    paletteEl.append(btn);
    swatchByColor.set(c.id, btn);
  }

  // Desktop mouse click-and-drag + mouse wheel horizontal scrolling on the long pea-pod palette
  // (mobile touch swipe stays native via touch-action: pan-x).
  {
    let dragActive = false;
    let dragMoved = false;
    let suppressClickUntil = 0;
    let dragStartX = 0;
    let dragStartScroll = 0;

    on(paletteEl, "pointerdown", e => {
      if (e.pointerType !== "mouse" || e.button !== 0) return;
      dragActive = true;
      dragMoved = false;
      dragStartX = e.clientX;
      dragStartScroll = paletteEl.scrollLeft;
    });

    on(window, "pointermove", e => {
      if (!dragActive || e.pointerType !== "mouse") return;
      const dx = e.clientX - dragStartX;
      if (!dragMoved && Math.abs(dx) > 5) {
        dragMoved = true;
        paletteEl.classList.add("is-dragging");
      }
      if (dragMoved) {
        e.preventDefault();
        paletteEl.scrollLeft = dragStartScroll - dx;
      }
    });

    const endPaletteDrag = () => {
      if (!dragActive) return;
      dragActive = false;
      paletteEl.classList.remove("is-dragging");
      if (dragMoved) {
        suppressClickUntil = performance.now() + 220;
        dragMoved = false;
      }
    };
    on(window, "pointerup", endPaletteDrag);
    on(window, "pointercancel", endPaletteDrag);

    on(paletteEl, "click", e => {
      if (performance.now() < suppressClickUntil) {
        e.preventDefault();
        e.stopPropagation();
        suppressClickUntil = 0;
      }
    }, {capture: true});

    on(paletteEl, "wheel", e => {
      if (paletteEl.scrollWidth <= paletteEl.clientWidth) return;
      if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
        e.preventDefault();
        paletteEl.scrollLeft += e.deltaY;
      }
    }, {passive: false});
  }

  const totalRegions = regionById.size;
  const filled = new Set();
  const moves = [];
  let activeColor = level.palette[0].id;
  let oneTapAll = false;
  let hintId = null;
  let wrongTimer = null;
  let wrongPath = null;
  const pointers = new Map();
  let view = {w: 300, h: 300, x: 0, y: 0, zoom: 1};
  let gesture = null;
  let lastScale = -1;
  let lastLabelZoom = -1;
  const hasPhoto = Boolean(photo);
  const hasRedraw = Boolean(redraw);
  // 4: photo + redraw + svg + current (3 handles: 1, 2, 3)
  // 3: photo + svg + current (2 handles: 1, 3; redraw hidden)
  // "3r": redraw + svg + current (2 handles: 2, 3; photo hidden)
  // 2: svg + current (1 handle: 3; photo & redraw hidden)
  const compareMode = (hasPhoto && hasRedraw)
    ? 4
    : (hasPhoto ? 3 : (hasRedraw ? "3r" : 2));
  let comparing = false;
  let cuts = [25, 50, 75];

  const isComplete = () => filled.size === totalRegions;
  const emitProgress = () => {
    if (typeof onProgress === "function") onProgress([...filled], isComplete());
  };

  function remainingIds(colorId) {
    return (byColor.get(colorId) || []).filter(id => !filled.has(id));
  }

  function nextUnfinishedColor(afterId = activeColor) {
    const ids = level.palette.map(c => c.id);
    const start = Math.max(0, ids.indexOf(afterId));
    for (let offset = 1; offset <= ids.length; offset++) {
      const cid = ids[(start + offset) % ids.length];
      if (remainingIds(cid).length > 0) return cid;
    }
    return activeColor;
  }

  function clearHint() {
    if (hintId !== null) {
      regionById.get(hintId)?.path.classList.remove("lit");
      hintId = null;
    }
  }

  function flashWrong(path) {
    if (wrongPath) wrongPath.classList.remove("wrong");
    clearTimeout(wrongTimer);
    wrongPath = path;
    path.classList.add("wrong");
    wrongTimer = setTimeout(() => {
      path.classList.remove("wrong");
      if (wrongPath === path) wrongPath = null;
    }, 420);
  }

  function applyUnfilledAppearance(reg) {
    const isActive = reg.colorId === activeColor;
    reg.path.setAttribute("fill", isActive ? "url(#sel-hatch)" : "#ffffff");
    reg.path.classList.remove("painted");
    reg.path.style.stroke = "";
    const guide = guideById.get(reg.id);
    guide.classList.remove("done");
    guide.classList.toggle("active-guide", isActive);
    const lbl = labelById.get(reg.id);
    lbl.classList.remove("done");
    lbl.classList.toggle("active-lbl", isActive);
  }

  function applyFilledAppearance(reg) {
    reg.path.setAttribute("fill", reg.hex);
    reg.path.classList.add("painted");
    reg.path.style.stroke = reg.hex;
    guideById.get(reg.id).classList.add("done");
    labelById.get(reg.id).classList.add("done");
  }

  function updateSwatch(colorId) {
    const btn = swatchByColor.get(colorId);
    const total = byColor.get(colorId).length;
    const rem = remainingIds(colorId).length;
    const done = rem === 0;
    const pct = total ? ((total - rem) * 100) / total : 100;
    btn.classList.toggle("done", done);
    btn.classList.toggle("selected", colorId === activeColor);
    btn.setAttribute("aria-pressed", String(colorId === activeColor));
    btn.setAttribute("aria-label", done ? `${colorId}号色已完成` : `${colorId}号色，剩余${rem}块`);
    btn.querySelector(".rem").textContent = done ? "完成" : String(rem);
    btn.querySelector(".sbar i").style.width = pct.toFixed(1) + "%";
  }

  function updateLabels(force = false) {
    const scale = (view.w * view.zoom) / vbW;
    if (!force && Math.abs(scale - lastLabelZoom) / Math.max(scale, 0.001) < 0.06) return;
    lastLabelZoom = scale;

    for (const reg of regionById.values()) {
      const lbl = labelById.get(reg.id);
      if (filled.has(reg.id)) {
        lbl.style.display = "none";
        continue;
      }
      const isActive = reg.colorId === activeColor;
      const isHint = hintId === reg.id;
      const digits = reg.colorId >= 100 ? 3 : reg.colorId >= 10 ? 2 : 1;
      const screenR = reg.r * scale;
      const minR = isActive ? (3.5 + digits * 1.1) : (5.0 + digits * 1.4);
      if (!isHint && screenR < minR) {
        lbl.style.display = "none";
        continue;
      }
      const screenFont = clampRange(screenR * (digits === 1 ? 1.12 : digits === 2 ? 0.86 : 0.68), 8.5, 16);
      lbl.style.display = "";
      lbl.style.fontSize = (screenFont / scale).toFixed(2) + "px";
      lbl.classList.toggle("active-lbl", isActive);
    }
  }

  function updateHud(customTip = null) {
    $("#count").textContent = `${filled.size} / ${totalRegions}`;
    $("#filled").style.width = (filled.size * 100 / totalRegions) + "%";
    $("#undo").disabled = !moves.length;
    $("#bolt").setAttribute("aria-pressed", String(oneTapAll));
    $("#playDock").hidden = isComplete();
    $("#finish").hidden = !isComplete();
    if (customTip !== null) {
      $("#tip").textContent = customTip;
    } else if (isComplete()) {
      $("#tip").textContent = "全部填色完成！";
    } else if (totalRegions - filled.size === 1) {
      const compact = typeof window !== "undefined" && window.innerWidth <= 700;
      $("#tip").textContent = compact
        ? `剩最后1块（${activeColor}号）`
        : `还差最后一笔（${activeColor} 号色）！`;
    } else {
      const rem = remainingIds(activeColor).length;
      const compact = typeof window !== "undefined" && window.innerWidth <= 700;
      $("#tip").textContent = compact
        ? (oneTapAll ? `⚡${activeColor}号色 · 余${rem}块` : `${activeColor}号色 · 余${rem}块`)
        : (oneTapAll
          ? `⚡ 一键模式已开 · 当前 ${activeColor} 号色（余 ${rem} 块）`
          : `当前 ${activeColor} 号色 · 剩余 ${rem} 块`);
    }
  }

  function selectColor(colorId, {scroll = true, triggerOneTap = false} = {}) {
    if (comparing || !paletteMap.has(colorId) || isComplete()) return;
    const prev = activeColor;
    clearHint();
    activeColor = colorId;
    if (prev !== colorId) {
      for (const id of byColor.get(prev)) {
        if (!filled.has(id)) applyUnfilledAppearance(regionById.get(id));
      }
      updateSwatch(prev);
    }
    for (const id of byColor.get(colorId)) {
      if (!filled.has(id)) applyUnfilledAppearance(regionById.get(id));
    }
    updateSwatch(colorId);
    if (scroll) {
      swatchByColor.get(colorId)?.scrollIntoView({inline: "center", block: "nearest", behavior: "smooth"});
    }
    updateLabels(true);
    if (triggerOneTap && oneTapAll) {
      const rem = remainingIds(colorId);
      if (rem.length) {
        fillBatch(rem);
        return;
      }
    }
    updateHud();
  }

  function fillBatch(ids) {
    const fresh = ids.filter(id => !filled.has(id));
    if (!fresh.length || isComplete()) return;
    clearHint();
    const touchedColors = new Set();
    for (const id of fresh) {
      const reg = regionById.get(id);
      filled.add(id);
      applyFilledAppearance(reg);
      touchedColors.add(reg.colorId);
    }
    moves.push(fresh);
    for (const cid of touchedColors) updateSwatch(cid);

    if (isComplete()) {
      for (const p of autoPaths) {
        const hex = origFill.get(p);
        p.setAttribute("fill", hex);
        p.style.stroke = hex;
        p.classList.add("painted");
      }
      for (const b of baseNodes) b.setAttribute("fill", origFill.get(b));
      fit();
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
        svg.animate([{opacity: .72}, {opacity: 1}], {duration: 480});
      }
      updateHud();
      emitProgress();
      return;
    }

    if (remainingIds(activeColor).length === 0) {
      selectColor(nextUnfinishedColor(activeColor), {scroll: true, triggerOneTap: false});
      emitProgress();
      return;
    }
    updateLabels(true);
    updateHud();
    emitProgress();
  }

  function handleRegionTap(path) {
    if (!path || isComplete()) return;
    const rid = +path.dataset.regionIdx;
    const reg = regionById.get(rid);
    if (!reg) return;
    if (filled.has(rid)) {
      updateHud("这块已经上色啦，找带数字的空白处试试");
      return;
    }
    if (reg.colorId !== activeColor) {
      flashWrong(path);
      updateHud(`这块是 ${reg.colorId} 号色，请先选下方 ${reg.colorId} 号色卡`);
      return;
    }
    if (oneTapAll) {
      fillBatch(remainingIds(activeColor));
    } else {
      fillBatch([rid]);
    }
  }

  function fit() {
    const ratio = vbW / vbH;
    const availW = Math.max(80, el.clientWidth - 16);
    const availH = Math.max(80, el.clientHeight - 20);
    const w = Math.min(availW, availH * ratio);
    view = {w, h: w / ratio, x: 0, y: 0, zoom: 1};
    place(true);
  }

  function place(force = false) {
    const {w, h, zoom} = view;
    view.x = clamp(view.x, Math.max(0, (w * zoom - el.clientWidth) / 2 + 12));
    view.y = clamp(view.y, Math.max(0, (h * zoom - el.clientHeight) / 2 + 12));
    const layers = [svg, photoImg, redrawImg, svgImg].filter(Boolean);
    for (const layer of layers) {
      layer.style.transform = `translate(${view.x}px,${view.y}px)`;
    }
    const scale = w * zoom / vbW;
    if (scale === lastScale && !force) return;
    lastScale = scale;
    // Zoom inside the SVG viewport. CSS scale would magnify the already
    // painted non-scaling strokes along with the rest of the canvas.
    for (const layer of layers) {
      layer.style.width = w * zoom + "px";
      layer.style.height = h * zoom + "px";
    }
    hatch.setAttribute("patternTransform", `scale(${1 / scale}) rotate(45)`);
    $("#fit").textContent = (+zoom.toFixed(1)) + "×";
    $("#less").disabled = zoom <= 1;
    $("#more").disabled = zoom >= MAX_ZOOM;
    updateLabels(force);
  }

  function zoomBy(factor, from = {x: 0, y: 0}, to = from, start = view) {
    const next = clampRange(start.zoom * factor, 1, MAX_ZOOM);
    const k = next / start.zoom;
    view = {...start, zoom: next, x: to.x + (start.x - from.x) * k, y: to.y + (start.y - from.y) * k};
    place();
  }

  function focusRegion(reg) {
    const baseScale = view.w / vbW;
    const desiredZoom = clampRange(20 / Math.max(reg.r * baseScale, 1.5), 1.8, MAX_ZOOM);
    const offsetX = ((reg.x - vbX) / vbW - 0.5) * view.w;
    const offsetY = ((reg.y - vbY) / vbH - 0.5) * view.h;
    view = {
      ...view,
      zoom: desiredZoom,
      x: -offsetX * desiredZoom,
      y: -offsetY * desiredZoom,
    };
    place(true);
  }

  function point(e) {
    const rect = el.getBoundingClientRect();
    return {x: e.clientX - rect.left - rect.width / 2, y: e.clientY - rect.top - rect.height / 2};
  }

  function artworkSpanPct() {
    const bw = Math.max(1, el.clientWidth);
    const aw = Math.min(bw, Math.max(40, view.w * view.zoom));
    const leftPct = clampRange(((bw - aw) / 2 + view.x) * 100 / bw, 4, 46);
    const rightPct = clampRange(((bw + aw) / 2 + view.x) * 100 / bw, 54, 96);
    return [leftPct, rightPct];
  }

  function defaultCuts() {
    const [lo, hi] = artworkSpanPct();
    const span = hi - lo;
    if (compareMode === 4) return [lo + span * 0.25, lo + span * 0.5, lo + span * 0.75];
    if (compareMode === 3) return [lo + span * 0.33, lo + span * 0.33, lo + span * 0.67];
    if (compareMode === "3r") return [0, lo + span * 0.33, lo + span * 0.67];
    return [0, 0, lo + span * 0.5];
  }

  function applyCuts(nextCuts) {
    cuts = nextCuts.map(v => clampRange(v, 0, 100));
    if (compareMode === 2) {
      cuts[0] = 0;
      cuts[1] = 0;
    } else if (compareMode === 3) {
      cuts[1] = cuts[0];
    } else if (compareMode === "3r") {
      cuts[0] = 0;
    }
    el.style.setProperty("--cut1", cuts[0] + "%");
    el.style.setProperty("--cut2", cuts[1] + "%");
    el.style.setProperty("--cut3", cuts[2] + "%");
    handles.forEach((h, i) => {
      if (h) h.setAttribute("aria-valuenow", String(Math.round(cuts[i])));
    });
  }

  function moveDivider(idx, percent) {
    const val = clampRange(percent, 0, 100);
    const next = [...cuts];
    next[idx] = val;
    if (compareMode === 3 && idx === 0) {
      next[1] = val;
      if (next[2] < next[1]) next[2] = next[1];
    } else if (compareMode === 3 && idx === 2) {
      if (next[0] > next[2]) next[0] = next[2];
      next[1] = next[0];
    } else if (compareMode === "3r") {
      next[0] = 0;
      if (idx === 1 && next[2] < next[1]) next[2] = next[1];
      else if (idx === 2 && next[1] > next[2]) next[1] = next[2];
    } else if (compareMode === 2) {
      next[0] = 0;
      next[1] = 0;
      next[2] = val;
    } else {
      // Smoothly push neighboring dividers so order 0 <= cut1 <= cut2 <= cut3 <= 100 always holds.
      for (let i = idx - 1; i >= 0; i--) {
        if (next[i] > next[i + 1]) next[i] = next[i + 1];
      }
      for (let i = idx + 1; i < next.length; i++) {
        if (next[i] < next[i - 1]) next[i] = next[i - 1];
      }
    }
    applyCuts(next);
  }

  function focusCompareStage(stageNum) {
    const [lo, hi] = artworkSpanPct();
    if (compareMode === 2) {
      if (stageNum === 3) applyCuts([0, 0, hi]);
      else if (stageNum === 4) applyCuts([0, 0, lo]);
      else applyCuts(defaultCuts());
      return;
    }
    if (compareMode === "3r") {
      if (stageNum === 2) applyCuts([0, hi, Math.min(98, hi + 1)]);
      else if (stageNum === 3) applyCuts([0, lo, hi]);
      else if (stageNum === 4) applyCuts([0, Math.max(2, lo - 2), lo]);
      else applyCuts(defaultCuts());
      return;
    }
    if (compareMode === 3) {
      if (stageNum === 1) applyCuts([hi, hi, Math.min(98, hi + 2)]);
      else if (stageNum === 3) applyCuts([lo, lo, hi]);
      else if (stageNum === 4) applyCuts([Math.max(2, lo - 2), Math.max(2, lo - 2), lo]);
      else applyCuts(defaultCuts());
      return;
    }
    if (stageNum === 1) applyCuts([hi, Math.min(98, hi + 1), Math.min(99, hi + 2)]);
    else if (stageNum === 2) applyCuts([lo, hi, Math.min(99, hi + 1)]);
    else if (stageNum === 3) applyCuts([Math.max(1, lo - 1), lo, hi]);
    else if (stageNum === 4) applyCuts([Math.max(1, lo - 2), Math.max(2, lo - 1), lo]);
    else applyCuts(defaultCuts());
  }

  function syncCompareDockUi() {
    el.dataset.compareMode = String(compareMode);
    const dock = $("#compareDock");
    if (dock) {
      dock.dataset.compareMode = String(compareMode);
      dock.setAttribute(
        "aria-label",
        compareMode === 4 ? "四层对照说明" : (compareMode === 2 ? "双层对照说明" : "三层对照说明")
      );
    }
    const photoLayer = photoImg?.closest(".compare-layer");
    const redrawLayer = redrawImg?.closest(".compare-layer");
    if (photoLayer) {
      photoLayer.hidden = !hasPhoto;
      photoLayer.style.display = hasPhoto ? "" : "none";
    }
    if (redrawLayer) {
      redrawLayer.hidden = !hasRedraw;
      redrawLayer.style.display = hasRedraw ? "" : "none";
    }
    const s1 = $("#cmpStage1");
    const s2 = $("#cmpStage2");
    const s3 = $("#cmpStage3");
    const s4 = $("#cmpStage4");
    const seps = [...document.querySelectorAll("#compareDock .compare-sep")];
    if (s1) s1.hidden = !hasPhoto;
    if (s2) s2.hidden = !hasRedraw;
    if (seps[0]) seps[0].hidden = !(hasPhoto && hasRedraw);
    if (seps[1]) seps[1].hidden = !(hasPhoto || hasRedraw);
    if (seps[2]) seps[2].hidden = false;
    const setResetBean = (beanName, svgFile, label) => {
      const btn = $("#compareResetBtn");
      if (!btn) return;
      btn.dataset.bean = beanName;
      btn.setAttribute("aria-label", label);
      const art = btn.querySelector("img.bean-art");
      if (art) {
        const bId = document.querySelector('meta[name="app-build"]')?.content?.trim();
        const url = bId ? `/assets/buttons_v5/${svgFile}?v=${encodeURIComponent(bId)}` : `/assets/buttons_v5/${svgFile}`;
        art.setAttribute("src", url);
        const sr = btn.querySelector(".sr-only");
        if (sr) sr.textContent = label;
      } else {
        btn.textContent = label;
      }
    };
    const setHandlePotato = (h, num) => {
      if (!h) return;
      const tag = h.querySelector(".handle-tag");
      if (tag) tag.textContent = String(num);
      const img = h.querySelector(".handle-potato-img");
      if (img) {
        const idxNum = (num === 1 || num === 2 || num === 3) ? num : 2;
        const bId = document.querySelector('meta[name="app-build"]')?.content?.trim();
        const url = bId ? `/assets/buttons_v5/handle-potato-${idxNum}.svg?v=${encodeURIComponent(bId)}` : `/assets/buttons_v5/handle-potato-${idxNum}.svg`;
        img.setAttribute("src", url);
      }
    };
    // Update visible numbering, handle visibility & accessible labels cleanly
    if (compareMode === 4) {
      if (s1) s1.querySelector(".stage-num").textContent = "1";
      if (s2) s2.querySelector(".stage-num").textContent = "2";
      if (s3) s3.querySelector(".stage-num").textContent = "3";
      if (s4) s4.querySelector(".stage-num").textContent = "4";
      if (handles[0]) {
        handles[0].hidden = false;
        setHandlePotato(handles[0], 1);
        handles[0].setAttribute("aria-label", "对比线 1：原图与 AI 重绘");
      }
      if (handles[1]) {
        handles[1].hidden = false;
        setHandlePotato(handles[1], 2);
        handles[1].setAttribute("aria-label", "对比线 2：AI 重绘与 SVG 结果");
      }
      if (handles[2]) {
        handles[2].hidden = false;
        setHandlePotato(handles[2], 3);
        handles[2].setAttribute("aria-label", "对比线 3：SVG 结果与当前绘制");
      }
      if ($("#compareHintText")) $("#compareHintText").textContent = "拖动上(1)·中(2)·下(3)三个土豆按钮可对比四层，点上方卡片快速看单层";
      setResetBean("split4", "eda-split4.svg", "均分四格");
    } else if (compareMode === "3r") {
      if (s2) s2.querySelector(".stage-num").textContent = "1";
      if (s3) s3.querySelector(".stage-num").textContent = "2";
      if (s4) s4.querySelector(".stage-num").textContent = "3";
      if (handles[0]) handles[0].hidden = true;
      if (handles[1]) {
        handles[1].hidden = false;
        setHandlePotato(handles[1], 1);
        handles[1].setAttribute("aria-label", "对比线 1：AI 重绘与 SVG 结果");
      }
      if (handles[2]) {
        handles[2].hidden = false;
        setHandlePotato(handles[2], 2);
        handles[2].setAttribute("aria-label", "对比线 2：SVG 结果与当前绘制");
      }
      if ($("#compareHintText")) $("#compareHintText").textContent = "公开作品保护原图隐私，当前支持 AI 重绘 / SVG 结果 / 当前绘制 三层对比";
      setResetBean("split3", "eda-split3.svg", "均分三格");
    } else if (compareMode === 3) {
      if (s1) s1.querySelector(".stage-num").textContent = "1";
      if (s3) s3.querySelector(".stage-num").textContent = "2";
      if (s4) s4.querySelector(".stage-num").textContent = "3";
      if (handles[0]) {
        handles[0].hidden = false;
        setHandlePotato(handles[0], 1);
        handles[0].setAttribute("aria-label", "对比线 1：原图与 SVG 结果");
      }
      if (handles[1]) handles[1].hidden = true;
      if (handles[2]) {
        handles[2].hidden = false;
        setHandlePotato(handles[2], 2);
        handles[2].setAttribute("aria-label", "对比线 2：SVG 结果与当前绘制");
      }
      if ($("#compareHintText")) $("#compareHintText").textContent = "拖动上(1)·下(2)两个土豆按钮可对比 原图 / SVG 结果 / 当前绘制";
      setResetBean("split3", "eda-split3.svg", "均分三格");
    } else {
      if (s3) s3.querySelector(".stage-num").textContent = "1";
      if (s4) s4.querySelector(".stage-num").textContent = "2";
      if (handles[0]) handles[0].hidden = true;
      if (handles[1]) handles[1].hidden = true;
      if (handles[2]) {
        handles[2].hidden = false;
        setHandlePotato(handles[2], 1);
        handles[2].setAttribute("aria-label", "对比线：SVG 结果与当前绘制");
      }
      if ($("#compareHintText")) $("#compareHintText").textContent = "他人公开作品保护原图隐私，当前仅对比 SVG 结果与当前绘制";
      setResetBean("split2", "eda-split2.svg", "居中对比");
    }
  }

  function setComparing(enabled) {
    comparing = enabled;
    pointers.clear();
    gesture = null;
    el.toggleAttribute("data-comparing", enabled);
    el.setAttribute(
      "aria-label",
      enabled ? (compareMode === 4 ? "四层对照画布" : (compareMode === 2 ? "双层对照画布" : "三层对照画布")) : "填色画布"
    );
    see.setAttribute("aria-pressed", String(enabled));
    see.querySelector("use")?.setAttribute("href", enabled ? "#close" : "#photo");
    const seeSpan = see.querySelector("span");
    if (seeSpan) seeSpan.textContent = enabled ? "收起" : "对照";
    $("#compareDock").hidden = !enabled;
    // Keep the dock's layout height so the canvas does not resize or reset.
    $("#playDock").toggleAttribute("inert", enabled);
    $("#finish").toggleAttribute("inert", enabled);
    if (enabled) {
      if (photoImg) {
        if (hasPhoto) photoImg.src = photo;
        else photoImg.removeAttribute("src");
      }
      if (redrawImg) {
        if (hasRedraw) redrawImg.src = redraw;
        else redrawImg.removeAttribute("src");
      }
      if (svgImg) svgImg.src = result || source;
      syncCompareDockUi();
      applyCuts(defaultCuts());
    }
  }

  on(see, "click", () => setComparing(!comparing));
  for (let s = 1; s <= 4; s++) {
    const btn = $("#cmpStage" + s);
    if (btn) on(btn, "click", () => focusCompareStage(s));
  }
  const resetCmpBtn = $("#compareResetBtn");
  if (resetCmpBtn) on(resetCmpBtn, "click", () => applyCuts(defaultCuts()));

  on(document, "keydown", e => {
    if (comparing && e.key === "Escape" && !$("#modal").open) {
      setComparing(false);
      see.focus();
    }
  });
  handles.forEach((h, idx) => {
    if (!h) return;
    on(h, "keydown", e => {
      const cur = cuts[idx];
      const positions = {
        ArrowLeft: cur - 2, ArrowDown: cur - 2,
        ArrowRight: cur + 2, ArrowUp: cur + 2,
        Home: 0, End: 100,
      };
      if (!Object.hasOwn(positions, e.key)) return;
      e.preventDefault();
      moveDivider(idx, positions[e.key]);
    });
  });

  on(el, "pointerdown", e => {
    if (e.button !== 0 || pointers.size >= 2) return;
    el.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, point(e));
    let dividerIdx = null;
    if (comparing) {
      const hitIdx = handles.findIndex(h => h && !h.hidden && h.contains(e.target));
      if (hitIdx >= 0) {
        dividerIdx = hitIdx;
        handles[hitIdx].classList.add("is-dragging");
      }
    }
    gesture = {
      start: {...view},
      orig: [...pointers.values()],
      tap: !comparing && pointers.size === 1,
      dividerIdx,
      dividerStart: dividerIdx !== null ? cuts[dividerIdx] : null,
      path: e.target.closest("#fills [data-region-idx]"),
    };
  });

  on(el, "pointermove", e => {
    if (!pointers.has(e.pointerId) || !gesture) return;
    const to = point(e);
    pointers.set(e.pointerId, to);
    const {start, orig} = gesture;
    if (orig.length === 2) {
      const pts = [...pointers.values()];
      zoomBy(distance(pts) / Math.max(1, distance(orig)), mid(orig), mid(pts), start);
    } else if (gesture.dividerIdx !== null) {
      moveDivider(gesture.dividerIdx, gesture.dividerStart + (to.x - orig[0].x) * 100 / el.clientWidth);
    } else if (!gesture.tap || distance([orig[0], to]) > 6) {
      gesture.tap = false;
      zoomBy(1, orig[0], to, start);
    }
  });

  function release(e) {
    if (!pointers.delete(e.pointerId)) return;
    handles.forEach(h => h?.classList.remove("is-dragging"));
    if (e.type === "pointerup" && gesture?.tap && !isComplete()) {
      handleRegionTap(gesture.path);
    }
    gesture = pointers.size ? {orig: [...pointers.values()], start: {...view}, tap: false} : null;
  }
  for (const ev of ["pointerup", "pointercancel", "lostpointercapture"]) on(el, ev, release);

  on(el, "wheel", e => {
    e.preventDefault();
    zoomBy(Math.exp(-e.deltaY * 0.002), point(e));
  }, {passive: false});

  on($("#more"), "click", () => zoomBy(1.5));
  on($("#less"), "click", () => zoomBy(1 / 1.5));
  on($("#fit"), "click", fit);

  on($("#bolt"), "click", () => {
    oneTapAll = !oneTapAll;
    updateHud(oneTapAll
      ? "⚡ 一键填色已开启：点色卡或同号色块直接填完该色"
      : `已回到逐块填色 · 当前 ${activeColor} 号色`);
  });

  on($("#hint"), "click", () => {
    if (isComplete()) return;
    if (remainingIds(activeColor).length === 0) {
      selectColor(nextUnfinishedColor(activeColor), {scroll: true, triggerOneTap: false});
    }
    const candidates = remainingIds(activeColor);
    if (!candidates.length) return;
    const prevIdx = hintId === null ? -1 : candidates.indexOf(hintId);
    clearHint();
    hintId = candidates[(prevIdx + 1) % candidates.length];
    const reg = regionById.get(hintId);
    reg.path.classList.add("lit");
    focusRegion(reg);
    updateHud(`已定位 ${activeColor} 号色，点闪烁处`);
  });

  on($("#undo"), "click", () => {
    clearHint();
    if (!moves.length) return;
    const wasComplete = isComplete();
    const batch = moves.pop();
    let targetColor = activeColor;
    for (const id of batch) {
      filled.delete(id);
      const reg = regionById.get(id);
      targetColor = reg.colorId;
      applyUnfilledAppearance(reg);
    }
    if (wasComplete) {
      for (const p of autoPaths) {
        p.setAttribute("fill", "#ffffff");
        p.style.stroke = "";
        p.classList.remove("painted");
      }
      for (const b of baseNodes) b.setAttribute("fill", "#ffffff");
    }
    for (const c of level.palette) updateSwatch(c.id);
    selectColor(targetColor, {scroll: true, triggerOneTap: false});
    emitProgress();
  });

  function reset(seedFilled = [], notify = false) {
    clearHint();
    moves.length = 0;
    filled.clear();
    oneTapAll = false;
    for (const id of seedFilled) {
      if (regionById.has(id)) filled.add(id);
    }
    activeColor = level.palette[0].id;
    if (!isComplete() && remainingIds(activeColor).length === 0) {
      activeColor = nextUnfinishedColor(activeColor);
    }
    const doneAll = isComplete();
    for (const b of baseNodes) b.setAttribute("fill", doneAll ? origFill.get(b) : "#ffffff");
    for (const p of autoPaths) {
      if (doneAll) {
        const hex = origFill.get(p);
        p.setAttribute("fill", hex);
        p.style.stroke = hex;
        p.classList.add("painted");
      } else {
        p.setAttribute("fill", "#ffffff");
        p.style.stroke = "";
        p.classList.remove("painted");
      }
    }
    for (const reg of regionById.values()) {
      if (filled.has(reg.id)) applyFilledAppearance(reg);
      else applyUnfilledAppearance(reg);
    }
    for (const c of level.palette) updateSwatch(c.id);
    fit();
    updateHud();
    paletteEl.scrollLeft = 0;
    if (notify) emitProgress();
  }

  on($("#again"), "click", () => reset([], true));
  $("#title").textContent = name;
  el.prepend(svg);
  reset(initialFilled, false);

  const resize = new ResizeObserver(fit);
  resize.observe(el);

  return {
    get inProgress() { return filled.size > 0 && !isComplete(); },
    destroy() {
      clearTimeout(wrongTimer);
      resize.disconnect();
      controller.abort();
      if (comparing) setComparing(false);
      svg.remove();
      photoImg?.removeAttribute("src");
      redrawImg?.removeAttribute("src");
      svgImg?.removeAttribute("src");
      paletteEl.scrollLeft = 0;
      paletteEl.replaceChildren();
    },
  };
}
