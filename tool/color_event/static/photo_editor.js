/**
 * 《薯豆的涂色游戏》— 上传前图片编辑器（零外部依赖 ES 模块）
 * 导出：openPhotoEditor(file, options) -> Promise<{ uploadBlob: Blob, photoDataUrl: string } | null>
 *
 * 特性：
 * - 拒绝非图片 / SVG，默认允许最大 50 MB 手机照片，超限友好提示
 * - 读取后立刻将编辑预览底图降采样至长边 <= 2048px，兼容 EXIF 方向（防 iOS Safari 48MP 爆内存）
 * - 原生 <dialog> 严格竖向 Flex 布局（max-height: 92dvh），底部操作栏永不超界被裁切
 * - 超大自适应裁剪预览舞台（flex: 1 1 auto; min-height: 220px），调整盘收起时占比 70%+
 * - 可收起/展开调整盘（Tab 条 + #peToggleDrawer），切换丝滑无跳动，自动 resizeCanvas()
 * - 全豆豆 SVG 按钮（/assets/buttons_v5/*.svg 带 ?v=<app-build> 缓存防旧），0 残留白底矩形
 * - 带苗小土豆滑块（thumb-potato.svg）+ 绿豌豆进度滑槽，拖动微微放大 scale(1.12)
 * - 导出兼容不支持 ctx.filter 的老版 iOS Safari（纯像素轻量调整 fallback）
 * - 上传图长边 <= maxExportSide（默认 1600px）JPEG 自动降质（0.90 -> 0.80 -> 0.70）
 * - 本机画夹预览图 photoDataUrl 长边 <= 1080px JPEG，自动释放所有 ObjectURL 与临时画布内存
 */

const STYLE_ID = 'shudou-photo-editor-style';
const ASSET_BASE = '/assets/buttons_v5';
const MAX_PREVIEW_SIDE = 2048;
const DATA_URL_MAX_SIDE = 1080;
const MIN_CROP_PX = 48;
const DEFAULT_OPTIONS = {
  maxInputBytes: 50 * 1024 * 1024,
  maxExportSide: 1600,
  maxUploadBytes: 4 * 1024 * 1024,
};

const DEFAULT_ADJUST = {
  brightness: 0, // -40 ~ +40
  contrast: 0,   // -40 ~ +40
  saturation: 0, // -50 ~ +50
  warmth: 0,     // -30 ~ +30
};

const ASPECT_OPTIONS = [
  {
    key: 'free',
    label: '自由比例',
    ratio: null,
    src: `${ASSET_BASE}/eda-ratio-free.svg`,
    activeSrc: `${ASSET_BASE}/eda-ratio-free-active.svg`,
  },
  {
    key: '1:1',
    label: '1:1',
    ratio: 1,
    src: `${ASSET_BASE}/pot-ratio-11.svg`,
    activeSrc: `${ASSET_BASE}/pot-ratio-11-active.svg`,
  },
  {
    key: '4:3',
    label: '4:3',
    ratio: 4 / 3,
    src: `${ASSET_BASE}/pot-ratio-43.svg`,
    activeSrc: `${ASSET_BASE}/pot-ratio-43-active.svg`,
  },
  {
    key: '3:4',
    label: '3:4',
    ratio: 3 / 4,
    src: `${ASSET_BASE}/pot-ratio-34.svg`,
    activeSrc: `${ASSET_BASE}/pot-ratio-34-active.svg`,
  },
];

const ALLOWED_IMAGE_EXT_RE = /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif|tiff?)$/i;
const SVG_EXT_RE = /\.svgz?$/i;

let cachedFilterSupport = null;
let activeEditorOpen = false;

function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

function formatMB(bytes) {
  return (bytes / (1024 * 1024)).toFixed(bytes >= 10 * 1024 * 1024 ? 0 : 1);
}

function getBuildId() {
  if (typeof document === 'undefined') return '';
  return document.querySelector('meta[name="app-build"]')?.content?.trim() || '';
}

function buildAssetUrl(src) {
  const buildId = getBuildId();
  if (!buildId || /[?&]v=/.test(src)) return src;
  return `${src}${src.includes('?') ? '&' : '?'}v=${encodeURIComponent(buildId)}`;
}

function validateInputFile(file, maxInputBytes) {
  if (!file || typeof file.size !== 'number') {
    throw new Error('没有检测到有效的图片文件，请重新选择一张照片。');
  }
  const type = String(file.type || '').toLowerCase().trim();
  const name = String(file.name || '').toLowerCase().trim();

  if (type === 'image/svg+xml' || type.includes('svg') || SVG_EXT_RE.test(name)) {
    throw new Error('为了画质和安全，暂不支持 SVG 矢量图，请上传 JPG、PNG 或 WebP 照片。');
  }
  const looksLikeImage = type.startsWith('image/') || (!type && ALLOWED_IMAGE_EXT_RE.test(name));
  if (!looksLikeImage) {
    throw new Error('只能选择图片文件哦（支持 JPG、PNG、WebP 等常见照片格式）。');
  }
  if (file.size === 0) {
    throw new Error('这张照片是空的，请换一张照片再试试。');
  }
  if (file.size > maxInputBytes) {
    throw new Error(`照片大小超过了 ${formatMB(maxInputBytes)} MB 上限，请先压缩或换一张照片。`);
  }
}

function releaseCanvas(canvas) {
  if (!canvas) return;
  try {
    canvas.width = 0;
    canvas.height = 0;
  } catch {
    // ignore
  }
}

function fitWithin(w, h, maxSide) {
  const safeW = Math.max(1, Math.round(w));
  const safeH = Math.max(1, Math.round(h));
  const longest = Math.max(safeW, safeH);
  if (longest <= maxSide) return { width: safeW, height: safeH };
  const scale = maxSide / longest;
  return {
    width: Math.max(1, Math.round(safeW * scale)),
    height: Math.max(1, Math.round(safeH * scale)),
  };
}

/**
 * 可靠探测当前浏览器是否真正生效 ctx.filter（部分老版 iOS Safari 会静默忽略赋值）
 */
function supportsCanvasFilter() {
  if (cachedFilterSupport !== null) return cachedFilterSupport;
  try {
    const test = document.createElement('canvas');
    test.width = 1;
    test.height = 1;
    const ctx = test.getContext('2d');
    if (!ctx || typeof ctx.filter !== 'string') {
      cachedFilterSupport = false;
      return false;
    }
    ctx.filter = 'brightness(0%)';
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, 1, 1);
    const data = ctx.getImageData(0, 0, 1, 1).data;
    cachedFilterSupport = data[0] < 16 && data[1] < 16 && data[2] < 16;
    releaseCanvas(test);
  } catch {
    cachedFilterSupport = false;
  }
  return cachedFilterSupport;
}

/**
 * 兜底：读取 EXIF 方向标记（仅用于极老浏览器不支持自动 EXIF 朝向时）
 */
function loadImageViaObjectUrl(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = 'async';
    let settled = false;

    const timer = setTimeout(() => {
      done(false, new Error('读取照片超时，请换一张 JPG/PNG 重试。'));
    }, 15000);
    const done = (ok, val) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      img.onload = null;
      img.onerror = null;
      URL.revokeObjectURL(url);
      if (ok) resolve(val);
      else reject(val);
    };

    img.onload = () => done(true, img);
    img.onerror = () => done(false, new Error('无法解码这张照片，可能格式不受当前浏览器支持。'));
    img.src = url;
  });
}

/**
 * 读取图片并立刻安全降采样到长边 <= maxSide 的离屏 Canvas（自动处理 EXIF 方向）
 */
async function loadPreviewCanvas(file, maxSide = MAX_PREVIEW_SIDE) {
  let source = null;
  let closeSource = () => {};
  let srcW = 0;
  let srcH = 0;

  // 优先使用 createImageBitmap 自动按 EXIF 朝向解码
  if (typeof createImageBitmap === 'function') {
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
      source = bitmap;
      srcW = bitmap.width;
      srcH = bitmap.height;
      closeSource = () => {
        try {
          bitmap.close();
        } catch {
          // ignore
        }
      };
    } catch {
      try {
        const bitmap = await createImageBitmap(file);
        source = bitmap;
        srcW = bitmap.width;
        srcH = bitmap.height;
        closeSource = () => {
          try {
            bitmap.close();
          } catch {
            // ignore
          }
        };
      } catch {
        // 回退到 <img>
      }
    }
  }

  if (!source) {
    const img = await loadImageViaObjectUrl(file);
    source = img;
    srcW = img.naturalWidth || img.width;
    srcH = img.naturalHeight || img.height;
  }

  try {
    if (!srcW || !srcH) {
      throw new Error('照片尺寸无效，无法进行编辑。');
    }
    const { width, height } = fitWithin(srcW, srcH, maxSide);
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('当前设备暂不支持画布编辑，请换一个浏览器试试。');
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(source, 0, 0, width, height);
    return canvas;
  } finally {
    closeSource();
  }
}

function getRotatedSize(srcW, srcH, rotationDeg) {
  const norm = ((rotationDeg % 360) + 360) % 360;
  if (norm === 90 || norm === 270) {
    return { width: srcH, height: srcW, norm };
  }
  return { width: srcW, height: srcH, norm };
}

function drawRotatedToCanvas(srcCanvas, rotationDeg) {
  const { width, height, norm } = getRotatedSize(srcCanvas.width, srcCanvas.height, rotationDeg);
  const out = document.createElement('canvas');
  out.width = width;
  out.height = height;
  const ctx = out.getContext('2d');
  if (!ctx) throw new Error('创建旋转画布失败。');
  ctx.save();
  ctx.translate(width / 2, height / 2);
  ctx.rotate((norm * Math.PI) / 180);
  ctx.drawImage(srcCanvas, -srcCanvas.width / 2, -srcCanvas.height / 2);
  ctx.restore();
  return out;
}

function isNeutralAdjust(adj) {
  return (
    adj.brightness === 0 &&
    adj.contrast === 0 &&
    adj.saturation === 0 &&
    adj.warmth === 0
  );
}

function buildCssFilter(adj) {
  const b = (1 + adj.brightness / 100).toFixed(3);
  const c = (1 + adj.contrast / 100).toFixed(3);
  const s = Math.max(0, 1 + adj.saturation / 100).toFixed(3);
  return `brightness(${b}) contrast(${c}) saturate(${s})`;
}

/**
 * 纯像素轻量调色 fallback（兼容不支持 ctx.filter 的老版 iOS Safari，同时处理自然暖色调）
 */
function applyPixelAdjust(ctx, width, height, adj, includeBCS = true) {
  if (width <= 0 || height <= 0) return;
  if (!includeBCS && adj.warmth === 0) return;
  if (isNeutralAdjust(adj)) return;

  const imgData = ctx.getImageData(0, 0, width, height);
  const d = imgData.data;

  const brightFactor = includeBCS ? 1 + adj.brightness / 100 : 1;
  const contrastFactor = includeBCS ? 1 + adj.contrast / 100 : 1;
  const satFactor = includeBCS ? Math.max(0, 1 + adj.saturation / 100) : 1;
  // warmth: -30(冷偏蓝) ~ +30(暖偏琥珀)
  const warmShift = adj.warmth * 0.9;
  const warmGreen = adj.warmth * 0.22;

  for (let i = 0; i < d.length; i += 4) {
    let r = d[i];
    let g = d[i + 1];
    let b = d[i + 2];

    if (includeBCS) {
      if (adj.brightness !== 0) {
        r *= brightFactor;
        g *= brightFactor;
        b *= brightFactor;
      }
      if (adj.contrast !== 0) {
        r = (r - 128) * contrastFactor + 128;
        g = (g - 128) * contrastFactor + 128;
        b = (b - 128) * contrastFactor + 128;
      }
      if (adj.saturation !== 0) {
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = lum + (r - lum) * satFactor;
        g = lum + (g - lum) * satFactor;
        b = lum + (b - lum) * satFactor;
      }
    }

    if (adj.warmth !== 0) {
      r += warmShift;
      g += warmGreen;
      b -= warmShift * 0.85;
    }

    d[i] = r < 0 ? 0 : r > 255 ? 255 : r;
    d[i + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
    d[i + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
  }

  ctx.putImageData(imgData, 0, 0);
}

function canvasToBlob(canvas, type = 'image/jpeg', quality = 0.9) {
  return new Promise((resolve, reject) => {
    if (typeof canvas.toBlob === 'function') {
      canvas.toBlob(
        (blob) => {
          if (blob) resolve(blob);
          else reject(new Error('导出图片失败，请重试。'));
        },
        type,
        quality
      );
      return;
    }
    try {
      const dataUrl = canvas.toDataURL(type, quality);
      const parts = dataUrl.split(',');
      const bin = atob(parts[1] || '');
      const len = bin.length;
      const arr = new Uint8Array(len);
      for (let i = 0; i < len; i += 1) arr[i] = bin.charCodeAt(i);
      resolve(new Blob([arr], { type }));
    } catch {
      reject(new Error('导出图片失败，请重试。'));
    }
  });
}

function syncRangeProgress(input) {
  if (!input) return;
  const min = parseFloat(input.min);
  const max = parseFloat(input.max);
  const val = parseFloat(input.value);
  const span = max - min;
  const pct = span > 0 ? clamp(((val - min) / span) * 100, 0, 100) : 0;
  input.style.setProperty('--pe-fill', `${pct.toFixed(1)}%`);
}

function injectStyles() {
  const existing = document.getElementById(STYLE_ID);
  if (existing) existing.remove();
  const style = document.createElement('style');
  style.id = STYLE_ID;
  style.textContent = `
dialog.shudou-pe-dialog {
  --pe-paper: var(--paper, #fef9f3);
  --pe-card: var(--card, #fffcf7);
  --pe-ink: var(--ink, #523e31);
  --pe-muted: var(--muted, #826e5e);
  --pe-line: var(--line, #e4d7c7);
  --pe-accent: var(--accent, #d97f6c);
  --pe-accent-deep: var(--accent-deep, #b8614f);
  --pe-potato: var(--potato, #fbe3bb);
  --pe-pea-fill: #8fb96d;
  --pe-pea-track: #dce8c8;
  --pe-pea-stroke: #796352;
  --pe-track: #efe4d5;
  box-sizing: border-box;
  width: min(560px, calc(100vw - 16px));
  max-width: calc(100vw - 16px);
  height: min(820px, 92dvh);
  max-height: 92dvh;
  margin: auto;
  padding: 0;
  border: 1.5px solid var(--pe-line);
  border-radius: 24px;
  background: var(--pe-paper);
  color: var(--pe-ink);
  box-shadow: 0 22px 54px rgba(82, 62, 49, 0.24);
  font-family: var(--font-cloud, "Yuanti SC", "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  -webkit-user-select: none;
  user-select: none;
  -webkit-touch-callout: none;
  touch-action: manipulation;
}
dialog.shudou-pe-dialog:not([open]) {
  display: none;
}
dialog.shudou-pe-dialog::backdrop {
  background: rgba(54, 42, 34, 0.56);
  -webkit-backdrop-filter: blur(4px);
  backdrop-filter: blur(4px);
}
.shudou-pe-dialog:focus,
.shudou-pe-dialog button:focus:not(:focus-visible),
.shudou-pe-dialog input:focus:not(:focus-visible) {
  outline: none !important;
}
.shudou-pe-dialog button:focus-visible,
.shudou-pe-dialog input:focus-visible {
  outline: 2.5px solid var(--pe-accent);
  outline-offset: 2px;
  border-radius: 10px;
}
.shudou-pe-dialog * {
  box-sizing: border-box;
}

/* 顶部栏 */
.shudou-pe-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 12px 9px 14px;
  background: var(--pe-card);
  border-bottom: 1px solid var(--pe-line);
  flex: 0 0 auto;
}
.shudou-pe-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.01em;
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.shudou-pe-title-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--pe-accent);
  box-shadow: 0 0 0 3px var(--pe-potato);
  flex: 0 0 auto;
}
.shudou-pe-head-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex: 0 0 auto;
}
.shudou-pe-bean {
  border: none;
  background: transparent;
  box-shadow: none;
  padding: 0;
  margin: 0;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 auto;
  transition: transform 0.14s ease, opacity 0.14s ease;
  -webkit-tap-highlight-color: transparent;
}
.shudou-pe-bean:hover:not(:disabled) {
  transform: scale(1.04);
}
.shudou-pe-bean:active:not(:disabled) {
  transform: scale(0.95);
}
.shudou-pe-bean:disabled {
  opacity: 0.55;
  cursor: default;
}
.shudou-pe-bean img {
  display: block;
  width: auto;
  height: 100%;
  max-width: 100%;
  object-fit: contain;
  pointer-events: none;
  user-select: none;
  -webkit-user-drag: none;
}
.shudou-pe-head-reset {
  height: 34px;
}
.shudou-pe-head-close {
  width: 34px;
  height: 34px;
}

/* 超大自适应裁剪预览舞台 */
.shudou-pe-stage-wrap {
  position: relative;
  flex: 1 1 auto;
  min-height: 220px;
  background: #2f2620;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  padding: 14px 14px 26px;
  touch-action: none;
}
.shudou-pe-stage {
  position: relative;
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  touch-action: none;
}
.shudou-pe-canvas {
  display: block;
  max-width: 100%;
  max-height: 100%;
  border-radius: 8px;
  box-shadow: 0 6px 22px rgba(0, 0, 0, 0.32);
  touch-action: none;
  pointer-events: none;
}
.shudou-pe-crop {
  position: absolute;
  border: 2px solid #fffcf7;
  box-shadow: 0 0 0 9999px rgba(38, 28, 22, 0.54), inset 0 0 0 1px rgba(82, 62, 49, 0.28);
  border-radius: 4px;
  cursor: move;
  touch-action: none;
}
.shudou-pe-grid-h,
.shudou-pe-grid-v {
  position: absolute;
  pointer-events: none;
  background: rgba(255, 252, 247, 0.52);
}
.shudou-pe-grid-h {
  left: 0;
  right: 0;
  height: 1px;
}
.shudou-pe-grid-v {
  top: 0;
  bottom: 0;
  width: 1px;
}
.shudou-pe-handle {
  position: absolute;
  width: 38px;
  height: 38px;
  display: flex;
  align-items: center;
  justify-content: center;
  touch-action: none;
  z-index: 2;
}
.shudou-pe-handle::after {
  content: '';
  width: 18px;
  height: 18px;
  border-color: #fffcf7;
  border-style: solid;
  border-width: 0;
  filter: drop-shadow(0 1px 3px rgba(0, 0, 0, 0.55));
}
.shudou-pe-handle[data-dir="nw"] { left: -10px; top: -10px; cursor: nwse-resize; }
.shudou-pe-handle[data-dir="nw"]::after { border-top-width: 4px; border-left-width: 4px; border-top-left-radius: 4px; }
.shudou-pe-handle[data-dir="ne"] { right: -10px; top: -10px; cursor: nesw-resize; }
.shudou-pe-handle[data-dir="ne"]::after { border-top-width: 4px; border-right-width: 4px; border-top-right-radius: 4px; }
.shudou-pe-handle[data-dir="sw"] { left: -10px; bottom: -10px; cursor: nesw-resize; }
.shudou-pe-handle[data-dir="sw"]::after { border-bottom-width: 4px; border-left-width: 4px; border-bottom-left-radius: 4px; }
.shudou-pe-handle[data-dir="se"] { right: -10px; bottom: -10px; cursor: nwse-resize; }
.shudou-pe-handle[data-dir="se"]::after { border-bottom-width: 4px; border-right-width: 4px; border-bottom-right-radius: 4px; }

/* 中间调整盘容器（紧凑、顶部横线居中挂载毛豆收起/展开按钮，下方留足呼吸间距） */
.shudou-pe-body {
  position: relative;
  background: var(--pe-card);
  border-top: 1.5px solid var(--pe-line);
  padding: 30px 10px 0;
  flex: 0 0 auto;
  overflow: visible;
}
.shudou-pe-tabs {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
  padding-bottom: 9px;
  flex-wrap: nowrap;
}
.shudou-pe-tab-bean {
  height: 36px;
  flex: 0 1 auto;
  min-width: 0;
}
.shudou-pe-drawer-toggle {
  position: absolute;
  top: 0;
  left: 50%;
  transform: translate(-50%, -50%);
  z-index: 6;
  height: 36px;
  padding: 0;
  margin: 0;
  border: none;
  background: transparent;
  box-shadow: none;
  filter: drop-shadow(0 2px 6px rgba(82, 62, 49, 0.22));
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  transition: transform 0.14s ease, filter 0.16s ease;
  -webkit-tap-highlight-color: transparent;
}
.shudou-pe-drawer-toggle:hover {
  transform: translate(-50%, -50%) scale(1.04);
}
.shudou-pe-drawer-toggle:active {
  transform: translate(-50%, -50%) scale(0.95);
}

/* 可收起抽屉平滑动画 */
.shudou-pe-drawer-collapse {
  display: grid;
  grid-template-rows: 1fr;
  opacity: 1;
  transition: grid-template-rows 0.22s ease, opacity 0.18s ease;
}
.shudou-pe-drawer-collapse.is-collapsed {
  grid-template-rows: 0fr;
  opacity: 0;
  pointer-events: none;
}
.shudou-pe-drawer-inner {
  overflow: hidden;
  min-height: 0;
}
.shudou-pe-panel {
  padding: 2px 2px 8px;
}
.shudou-pe-panel[hidden] {
  display: none !important;
}

/* 比例行 & 旋转重置行 */
.shudou-pe-ratio-row {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  flex-wrap: nowrap;
  margin-bottom: 7px;
}
.shudou-pe-ratio-bean {
  height: 40px;
  flex: 0 1 auto;
  min-width: 0;
}
.shudou-pe-action-row {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  flex-wrap: nowrap;
  margin-bottom: 7px;
}
.shudou-pe-rot-bean {
  height: 36px;
  flex: 0 1 auto;
  min-width: 0;
}
.shudou-pe-reset2-bean {
  height: 34px;
  flex: 0 1 auto;
  min-width: 0;
}
.shudou-pe-tone-reset-row {
  display: flex;
  align-items: center;
  justify-content: center;
  padding-top: 4px;
}

/* 土豆滑杆 + 绿豌豆进度槽 */
.shudou-pe-slider-row {
  display: grid;
  grid-template-columns: 48px 1fr 38px;
  align-items: center;
  gap: 8px;
  margin-bottom: 5px;
  padding: 0 2px;
}
.shudou-pe-slider-row:last-child {
  margin-bottom: 2px;
}
.shudou-pe-slider-label {
  font-size: 12.5px;
  font-weight: 700;
  color: var(--pe-muted);
  white-space: nowrap;
}
.shudou-pe-slider-val {
  font-size: 12px;
  font-weight: 700;
  color: var(--pe-ink);
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.shudou-pe-range {
  --pe-fill: 0%;
  width: 100%;
  height: 34px;
  margin: 0;
  background: transparent;
  -webkit-appearance: none;
  appearance: none;
  cursor: pointer;
  touch-action: pan-x;
}
.shudou-pe-range::-webkit-slider-runnable-track {
  height: 8px;
  border-radius: 999px;
  border: 1.5px solid var(--pe-pea-stroke);
  background: linear-gradient(
    to right,
    var(--pe-pea-fill) 0%,
    var(--pe-pea-fill) var(--pe-fill, 0%),
    var(--pe-pea-track) var(--pe-fill, 0%),
    var(--pe-pea-track) 100%
  );
}
.shudou-pe-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 28px;
  height: 32px;
  margin-top: -13px;
  background: var(--pe-potato-thumb) center/contain no-repeat;
  border: none;
  box-shadow: none;
  transition: transform 0.12s ease;
}
.shudou-pe-range:active::-webkit-slider-thumb {
  transform: scale(1.12);
}
.shudou-pe-range::-moz-range-track {
  height: 8px;
  border-radius: 999px;
  border: 1.5px solid var(--pe-pea-stroke);
  background: linear-gradient(
    to right,
    var(--pe-pea-fill) 0%,
    var(--pe-pea-fill) var(--pe-fill, 0%),
    var(--pe-pea-track) var(--pe-fill, 0%),
    var(--pe-pea-track) 100%
  );
}
.shudou-pe-range::-moz-range-progress {
  height: 8px;
  border-radius: 999px;
  background: var(--pe-pea-fill);
}
.shudou-pe-range::-moz-range-thumb {
  width: 28px;
  height: 32px;
  background: var(--pe-potato-thumb) center/contain no-repeat;
  border: none;
  box-shadow: none;
  transition: transform 0.12s ease;
}
.shudou-pe-range:active::-moz-range-thumb {
  transform: scale(1.12);
}

/* 底部主操作栏（永远钉在最底部可视区内，绝不超界） */
.shudou-pe-foot {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
  padding: 8px 14px calc(10px + env(safe-area-inset-bottom, 0px));
  background: var(--pe-paper);
  border-top: 1px solid var(--pe-line);
  flex: 0 0 auto;
}
.shudou-pe-btn {
  border: none;
  background: transparent;
  box-shadow: none;
  padding: 0;
  min-height: 40px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  transition: transform 0.14s ease, opacity 0.14s ease;
  -webkit-tap-highlight-color: transparent;
}
.shudou-pe-btn:hover:not(:disabled) {
  transform: scale(1.03);
}
.shudou-pe-btn:active:not(:disabled) {
  transform: scale(0.95);
}
.shudou-pe-btn:disabled {
  opacity: 0.6;
  cursor: default;
}
.shudou-pe-btn img {
  display: block;
  width: auto;
  height: 100%;
  max-width: 100%;
  object-fit: contain;
  pointer-events: none;
  user-select: none;
  -webkit-user-drag: none;
}
.shudou-pe-btn-cancel {
  flex: 0 1 auto;
  height: 44px;
  max-width: 112px;
}
.shudou-pe-btn-ok {
  flex: 0 1 auto;
  height: 46px;
  max-width: 248px;
}

.shudou-pe-sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

@media (max-width: 420px) {
  dialog.shudou-pe-dialog {
    width: 100vw;
    max-width: 100vw;
    height: 92dvh;
    max-height: 92dvh;
    border-radius: 20px 20px 0 0;
    margin: auto 0 0 0;
    border-left: none;
    border-right: none;
    border-bottom: none;
  }
  .shudou-pe-head {
    padding: 9px 10px 8px 12px;
  }
  .shudou-pe-head-reset {
    height: 30px;
  }
  .shudou-pe-head-close {
    width: 30px;
    height: 30px;
  }
  .shudou-pe-stage-wrap {
    padding: 12px 12px 24px;
  }
  .shudou-pe-body {
    padding: 28px 10px 0;
  }
  .shudou-pe-tabs {
    gap: 10px;
    padding-bottom: 8px;
  }
  .shudou-pe-tab-bean {
    height: 33px;
  }
  .shudou-pe-drawer-toggle {
    height: 34px;
  }
  .shudou-pe-ratio-row {
    gap: 5px;
  }
  .shudou-pe-ratio-bean {
    height: 36px;
  }
  .shudou-pe-action-row {
    gap: 6px;
  }
  .shudou-pe-rot-bean {
    height: 33px;
  }
  .shudou-pe-reset2-bean {
    height: 32px;
  }
  .shudou-pe-slider-row {
    grid-template-columns: 44px 1fr 34px;
    gap: 6px;
    margin-bottom: 3px;
  }
  .shudou-pe-foot {
    gap: 10px;
    padding: 8px 12px calc(10px + env(safe-area-inset-bottom, 0px));
  }
  .shudou-pe-btn-cancel {
    height: 40px;
    max-width: 102px;
  }
  .shudou-pe-btn-ok {
    height: 42px;
    max-width: 226px;
  }
}
`;
  document.head.appendChild(style);
}

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function makeBeanImgButton(className, src, label, activeSrc = null) {
  const btn = makeEl('button', className);
  btn.type = 'button';
  btn.setAttribute('aria-label', label);
  const img = document.createElement('img');
  img.src = buildAssetUrl(src);
  img.alt = '';
  img.draggable = false;
  const sr = makeEl('span', 'shudou-pe-sr-only', label);
  btn.append(img, sr);
  if (activeSrc) {
    btn._peSetActive = (isActive) => {
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      const nextUrl = buildAssetUrl(isActive ? activeSrc : src);
      if (img.getAttribute('src') !== nextUrl) {
        img.src = nextUrl;
      }
    };
  }
  return btn;
}

/**
 * 打开上传前图片编辑器
 * @param {File|Blob} file
 * @param {Object} [options]
 * @param {number} [options.maxInputBytes=52428800]
 * @param {number} [options.maxExportSide=1600]
 * @param {number} [options.maxUploadBytes=4194304]
 * @returns {Promise<{uploadBlob: Blob, photoDataUrl: string} | null>}
 */
export async function openPhotoEditor(file, options = {}) {
  if (activeEditorOpen) return null;
  const cfg = {
    ...DEFAULT_OPTIONS,
    ...(options || {}),
  };

  validateInputFile(file, cfg.maxInputBytes);
  injectStyles();
  activeEditorOpen = true;

  // 先降采样至 <= 2048px，防止 48MP 照片直接进编辑弹窗爆内存
  let baseCanvas;
  try {
    baseCanvas = await loadPreviewCanvas(file, MAX_PREVIEW_SIDE);
  } catch (err) {
    activeEditorOpen = false;
    throw err;
  }
  const canUseFilter = supportsCanvasFilter();

  return new Promise((resolve, reject) => {
    let settled = false;
    let exporting = false;
    let rafId = 0;
    let stageResizeObserver = null;

    // 编辑器状态
    let rotation = 0; // 0 / 90 / 180 / 270
    let zoom = 1.0;   // 1.0 ~ 3.0
    let aspectKey = 'free';
    let adjust = { ...DEFAULT_ADJUST };
    let activeTab = 'crop'; // 'crop' | 'tone'
    let drawerOpen = true;
    // 归一化裁切框（相对预览画布显示区域 0..1，默认全满不留边角）
    let crop = { x: 0, y: 0, w: 1, h: 1 };
    let rotatedCanvas = drawRotatedToCanvas(baseCanvas, rotation);

    // 构建原生 <dialog>
    const dialog = makeEl('dialog', 'shudou-pe-dialog');
    dialog.style.touchAction = 'manipulation';
    dialog.style.setProperty('--pe-potato-thumb', `url("${buildAssetUrl(`${ASSET_BASE}/thumb-potato.svg`)}")`);
    dialog.setAttribute('aria-label', '编辑照片');
    dialog.setAttribute('tabindex', '-1');

    // 顶部栏
    const head = makeEl('div', 'shudou-pe-head');
    const title = makeEl('h2', 'shudou-pe-title');
    title.append(makeEl('span', 'shudou-pe-title-dot'), document.createTextNode('给薯豆准备照片'));
    const headActions = makeEl('div', 'shudou-pe-head-actions');
    const resetBtn = makeBeanImgButton('shudou-pe-bean shudou-pe-head-reset', `${ASSET_BASE}/eda-reset.svg`, '一键重置');
    const closeBtn = makeBeanImgButton('shudou-pe-bean shudou-pe-head-close', `${ASSET_BASE}/icon-close.svg`, '关闭');
    headActions.append(resetBtn, closeBtn);
    head.append(title, headActions);

    // 超大自适应裁剪预览舞台
    const stageWrap = makeEl('div', 'shudou-pe-stage-wrap');
    const stage = makeEl('div', 'shudou-pe-stage');
    const previewCanvas = makeEl('canvas', 'shudou-pe-canvas');
    const cropBox = makeEl('div', 'shudou-pe-crop');
    // 三分线
    const gh1 = makeEl('span', 'shudou-pe-grid-h'); gh1.style.top = '33.33%';
    const gh2 = makeEl('span', 'shudou-pe-grid-h'); gh2.style.top = '66.66%';
    const gv1 = makeEl('span', 'shudou-pe-grid-v'); gv1.style.left = '33.33%';
    const gv2 = makeEl('span', 'shudou-pe-grid-v'); gv2.style.left = '66.66%';
    cropBox.append(gh1, gh2, gv1, gv2);
    for (const dir of ['nw', 'ne', 'sw', 'se']) {
      const handle = makeEl('span', 'shudou-pe-handle');
      handle.dataset.dir = dir;
      cropBox.append(handle);
    }
    stage.append(previewCanvas, cropBox);
    stageWrap.append(stage);

    // 中间可收起调整盘容器
    const body = makeEl('div', 'shudou-pe-body');
    const tabs = makeEl('div', 'shudou-pe-tabs');
    const tabCropBtn = makeBeanImgButton(
      'shudou-pe-bean shudou-pe-tab-bean is-active',
      `${ASSET_BASE}/eda-tab-crop.svg`,
      '裁切旋转',
      `${ASSET_BASE}/eda-tab-crop-active.svg`
    );
    const tabColorBtn = makeBeanImgButton(
      'shudou-pe-bean shudou-pe-tab-bean',
      `${ASSET_BASE}/eda-tab-tone.svg`,
      '简易调色',
      `${ASSET_BASE}/eda-tab-tone-active.svg`
    );
    const toggleDrawerBtn = makeBeanImgButton(
      'shudou-pe-bean shudou-pe-drawer-toggle',
      `${ASSET_BASE}/eda-fold-panel.svg`,
      '收起调整',
      `${ASSET_BASE}/eda-open-panel.svg`
    );
    toggleDrawerBtn.id = 'peToggleDrawer';
    toggleDrawerBtn.setAttribute('aria-expanded', 'true');
    tabs.append(tabCropBtn, tabColorBtn);

    const drawerCollapse = makeEl('div', 'shudou-pe-drawer-collapse');
    const drawerInner = makeEl('div', 'shudou-pe-drawer-inner');

    // Panel 1: 裁切 & 旋转 & 缩放
    const panelCrop = makeEl('div', 'shudou-pe-panel');
    const aspectRow = makeEl('div', 'shudou-pe-ratio-row');
    const aspectButtons = new Map();
    for (const opt of ASPECT_OPTIONS) {
      const btn = makeBeanImgButton(
        'shudou-pe-bean shudou-pe-ratio-bean',
        opt.src,
        opt.label,
        opt.activeSrc
      );
      btn.dataset.aspect = opt.key;
      btn._peSetActive(opt.key === aspectKey);
      aspectButtons.set(opt.key, btn);
      aspectRow.append(btn);
    }

    const rotateRow = makeEl('div', 'shudou-pe-action-row');
    const rotLeftBtn = makeBeanImgButton('shudou-pe-bean shudou-pe-rot-bean', `${ASSET_BASE}/eda-rot-left.svg`, '左转 90°');
    const cropResetBtn = makeBeanImgButton('shudou-pe-bean shudou-pe-reset2-bean', `${ASSET_BASE}/eda-reset-2.svg`, '重置');
    const rotRightBtn = makeBeanImgButton('shudou-pe-bean shudou-pe-rot-bean', `${ASSET_BASE}/eda-rot-right.svg`, '右转 90°');
    rotateRow.append(rotLeftBtn, cropResetBtn, rotRightBtn);

    const zoomRow = makeEl('label', 'shudou-pe-slider-row');
    const zoomLabel = makeEl('span', 'shudou-pe-slider-label', '缩放');
    const zoomInput = makeEl('input', 'shudou-pe-range');
    zoomInput.type = 'range';
    zoomInput.min = '1';
    zoomInput.max = '3';
    zoomInput.step = '0.05';
    zoomInput.value = '1';
    syncRangeProgress(zoomInput);
    const zoomVal = makeEl('span', 'shudou-pe-slider-val', '1.0×');
    zoomRow.append(zoomLabel, zoomInput, zoomVal);

    panelCrop.append(aspectRow, rotateRow, zoomRow);

    // Panel 2: 简易调色
    const panelColor = makeEl('div', 'shudou-pe-panel');
    panelColor.hidden = true;
    const colorDefs = [
      { key: 'brightness', label: '亮度', min: -40, max: 40 },
      { key: 'contrast', label: '对比度', min: -40, max: 40 },
      { key: 'saturation', label: '饱和度', min: -50, max: 50 },
      { key: 'warmth', label: '暖色调', min: -30, max: 30 },
    ];
    const colorInputs = new Map();
    const colorVals = new Map();
    for (const def of colorDefs) {
      const row = makeEl('label', 'shudou-pe-slider-row');
      const lab = makeEl('span', 'shudou-pe-slider-label', def.label);
      const inp = makeEl('input', 'shudou-pe-range');
      inp.type = 'range';
      inp.min = String(def.min);
      inp.max = String(def.max);
      inp.step = '1';
      inp.value = '0';
      syncRangeProgress(inp);
      const val = makeEl('span', 'shudou-pe-slider-val', '0');
      colorInputs.set(def.key, inp);
      colorVals.set(def.key, val);
      row.append(lab, inp, val);
      panelColor.append(row);
    }
    const toneResetRow = makeEl('div', 'shudou-pe-tone-reset-row');
    const toneResetBtn = makeBeanImgButton('shudou-pe-bean shudou-pe-reset2-bean', `${ASSET_BASE}/eda-reset-2.svg`, '重置调色');
    toneResetRow.append(toneResetBtn);
    panelColor.append(toneResetRow);

    drawerInner.append(panelCrop, panelColor);
    drawerCollapse.append(drawerInner);
    body.append(toggleDrawerBtn, tabs, drawerCollapse);

    // 底部主操作栏（永远钉在弹窗最底部可视区内）
    const foot = makeEl('div', 'shudou-pe-foot');
    const cancelBtn = makeBeanImgButton('shudou-pe-btn shudou-pe-btn-cancel', `${ASSET_BASE}/eda-cancel.svg`, '取消');
    const okBtn = makeBeanImgButton('shudou-pe-btn shudou-pe-btn-ok', `${ASSET_BASE}/pea-editor-ok.svg`, '开始让薯豆画！');
    foot.append(cancelBtn, okBtn);

    dialog.append(head, stageWrap, body, foot);
    document.body.append(dialog);

    // 计算当前缩放后对应 rotatedCanvas 的采样窗口
    function getSourceWindow() {
      const rw = rotatedCanvas.width;
      const rh = rotatedCanvas.height;
      const sw = rw / zoom;
      const sh = rh / zoom;
      const sx = (rw - sw) / 2;
      const sy = (rh - sh) / 2;
      return { sx, sy, sw, sh };
    }

    function getDisplayRect() {
      const stageRect = stage.getBoundingClientRect();
      const canvasRect = previewCanvas.getBoundingClientRect();
      return {
        left: canvasRect.left - stageRect.left,
        top: canvasRect.top - stageRect.top,
        width: canvasRect.width,
        height: canvasRect.height,
      };
    }

    function syncCropBoxDOM() {
      const disp = getDisplayRect();
      if (disp.width < 2 || disp.height < 2) return;
      cropBox.style.left = `${disp.left + crop.x * disp.width}px`;
      cropBox.style.top = `${disp.top + crop.y * disp.height}px`;
      cropBox.style.width = `${crop.w * disp.width}px`;
      cropBox.style.height = `${crop.h * disp.height}px`;
    }

    function applyAspectToCrop(newKey) {
      aspectKey = newKey;
      for (const [k, btn] of aspectButtons.entries()) {
        btn._peSetActive(k === newKey);
      }
      const opt = ASPECT_OPTIONS.find((o) => o.key === newKey);
      if (!opt || !opt.ratio) {
        syncCropBoxDOM();
        return;
      }
      const disp = getDisplayRect();
      const canvasRatio = disp.width > 0 && disp.height > 0
        ? disp.width / disp.height
        : rotatedCanvas.width / rotatedCanvas.height;
      const targetRatio = opt.ratio;
      // 目标：在归一化坐标中 cropW * canvasRatio / cropH = targetRatio（默认全满不留边角）
      let w;
      let h;
      if (targetRatio >= canvasRatio) {
        w = 1;
        h = (w * canvasRatio) / targetRatio;
      } else {
        h = 1;
        w = (h * targetRatio) / canvasRatio;
      }
      w = clamp(w, 0.1, 1);
      h = clamp(h, 0.1, 1);
      crop = {
        x: (1 - w) / 2,
        y: (1 - h) / 2,
        w,
        h,
      };
      syncCropBoxDOM();
    }

    function renderPreview() {
      const stageRect = stage.getBoundingClientRect();
      const availW = Math.max(120, Math.floor(stageRect.width || 320));
      const availH = Math.max(120, Math.floor(stageRect.height || 260));
      const srcRatio = rotatedCanvas.width / rotatedCanvas.height;

      let dw = availW;
      let dh = dw / srcRatio;
      if (dh > availH) {
        dh = availH;
        dw = dh * srcRatio;
      }
      dw = Math.max(1, Math.round(dw));
      dh = Math.max(1, Math.round(dh));

      if (previewCanvas.width !== dw || previewCanvas.height !== dh) {
        previewCanvas.width = dw;
        previewCanvas.height = dh;
      }
      const ctx = previewCanvas.getContext('2d');
      if (!ctx) return;

      const { sx, sy, sw, sh } = getSourceWindow();
      ctx.save();
      ctx.clearRect(0, 0, dw, dh);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'medium';
      if (canUseFilter && !isNeutralAdjust(adjust)) {
        ctx.filter = buildCssFilter(adjust);
      } else {
        ctx.filter = 'none';
      }
      ctx.drawImage(rotatedCanvas, sx, sy, sw, sh, 0, 0, dw, dh);
      ctx.restore();

      if (!isNeutralAdjust(adjust)) {
        applyPixelAdjust(ctx, dw, dh, adjust, !canUseFilter);
      }

      syncCropBoxDOM();
    }

    function scheduleRender() {
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        if (!settled) renderPreview();
      });
    }

    function resizeCanvas() {
      scheduleRender();
    }

    function syncDrawerUI() {
      tabCropBtn._peSetActive(drawerOpen && activeTab === 'crop');
      tabColorBtn._peSetActive(drawerOpen && activeTab === 'tone');
      panelCrop.hidden = activeTab !== 'crop';
      panelColor.hidden = activeTab !== 'tone';
      drawerCollapse.classList.toggle('is-collapsed', !drawerOpen);
      toggleDrawerBtn.classList.toggle('is-collapsed', !drawerOpen);
      toggleDrawerBtn._peSetActive(!drawerOpen);
      const toggleLabel = drawerOpen ? '收起调整' : '展开调整';
      toggleDrawerBtn.setAttribute('aria-label', toggleLabel);
      const toggleSr = toggleDrawerBtn.querySelector('.shudou-pe-sr-only');
      if (toggleSr) toggleSr.textContent = toggleLabel;
      toggleDrawerBtn.setAttribute('aria-expanded', drawerOpen ? 'true' : 'false');
      resizeCanvas();
    }

    function resetToneOnly() {
      adjust = { ...DEFAULT_ADJUST };
      for (const def of colorDefs) {
        const inp = colorInputs.get(def.key);
        inp.value = '0';
        syncRangeProgress(inp);
        colorVals.get(def.key).textContent = '0';
      }
      renderPreview();
    }

    function resetAll() {
      rotation = 0;
      zoom = 1;
      aspectKey = 'free';
      adjust = { ...DEFAULT_ADJUST };
      zoomInput.value = '1';
      syncRangeProgress(zoomInput);
      zoomVal.textContent = '1.0×';
      for (const [k, btn] of aspectButtons.entries()) {
        btn._peSetActive(k === 'free');
      }
      for (const def of colorDefs) {
        const inp = colorInputs.get(def.key);
        inp.value = '0';
        syncRangeProgress(inp);
        colorVals.get(def.key).textContent = '0';
      }
      const prev = rotatedCanvas;
      rotatedCanvas = drawRotatedToCanvas(baseCanvas, 0);
      releaseCanvas(prev);
      crop = { x: 0, y: 0, w: 1, h: 1 };
      renderPreview();
    }

    // 拖动移动 & 四角缩放裁切框
    let dragState = null;

    function getClientPoint(ev) {
      if (ev.touches && ev.touches.length > 0) {
        return { x: ev.touches[0].clientX, y: ev.touches[0].clientY };
      }
      return { x: ev.clientX, y: ev.clientY };
    }

    function onDragStart(ev) {
      if (exporting) return;
      const target = ev.target;
      const handleEl = target && target.closest ? target.closest('.shudou-pe-handle') : null;
      const dir = handleEl ? handleEl.dataset.dir : 'move';
      const disp = getDisplayRect();
      if (disp.width < 10 || disp.height < 10) return;

      ev.preventDefault();
      const pt = getClientPoint(ev);
      dragState = {
        dir,
        startX: pt.x,
        startY: pt.y,
        dispW: disp.width,
        dispH: disp.height,
        startCrop: { ...crop },
      };
    }

    function onDragMove(ev) {
      if (!dragState) return;
      ev.preventDefault();
      const pt = getClientPoint(ev);
      const dx = (pt.x - dragState.startX) / dragState.dispW;
      const dy = (pt.y - dragState.startY) / dragState.dispH;
      const sc = dragState.startCrop;
      const minW = Math.min(0.95, MIN_CROP_PX / dragState.dispW);
      const minH = Math.min(0.95, MIN_CROP_PX / dragState.dispH);

      if (dragState.dir === 'move') {
        crop.x = clamp(sc.x + dx, 0, 1 - sc.w);
        crop.y = clamp(sc.y + dy, 0, 1 - sc.h);
        syncCropBoxDOM();
        return;
      }

      const opt = ASPECT_OPTIONS.find((o) => o.key === aspectKey);
      const canvasRatio = dragState.dispW / dragState.dispH;
      const ratio = opt && opt.ratio ? opt.ratio : null;

      let left = sc.x;
      let top = sc.y;
      let right = sc.x + sc.w;
      let bottom = sc.y + sc.h;

      if (dragState.dir.includes('w')) left = clamp(sc.x + dx, 0, right - minW);
      if (dragState.dir.includes('e')) right = clamp(sc.x + sc.w + dx, left + minW, 1);
      if (dragState.dir.includes('n')) top = clamp(sc.y + dy, 0, bottom - minH);
      if (dragState.dir.includes('s')) bottom = clamp(sc.y + sc.h + dy, top + minH, 1);

      let nw = right - left;
      let nh = bottom - top;

      if (ratio) {
        // 保持宽高比：按当前可用范围约束
        const desiredH = (nw * canvasRatio) / ratio;
        if (desiredH <= nh) {
          nh = Math.max(minH, desiredH);
          nw = (nh * ratio) / canvasRatio;
        } else {
          nw = Math.max(minW, (nh * ratio) / canvasRatio);
          nh = (nw * canvasRatio) / ratio;
        }
        if (dragState.dir.includes('w')) left = right - nw;
        else right = left + nw;
        if (dragState.dir.includes('n')) top = bottom - nh;
        else bottom = top + nh;

        // 防止越界
        if (left < 0) {
          left = 0;
          nw = Math.min(right, 1);
          nh = (nw * canvasRatio) / ratio;
          if (dragState.dir.includes('n')) top = Math.max(0, bottom - nh);
          else bottom = Math.min(1, top + nh);
        }
        if (right > 1) {
          right = 1;
          nw = 1 - left;
          nh = (nw * canvasRatio) / ratio;
          if (dragState.dir.includes('n')) top = Math.max(0, bottom - nh);
          else bottom = Math.min(1, top + nh);
        }
        if (top < 0) {
          top = 0;
          nh = Math.min(bottom, 1);
          nw = (nh * ratio) / canvasRatio;
          if (dragState.dir.includes('w')) left = Math.max(0, right - nw);
          else right = Math.min(1, left + nw);
        }
        if (bottom > 1) {
          bottom = 1;
          nh = 1 - top;
          nw = (nh * ratio) / canvasRatio;
          if (dragState.dir.includes('w')) left = Math.max(0, right - nw);
          else right = Math.min(1, left + nw);
        }
      }

      crop = {
        x: clamp(left, 0, 1 - minW),
        y: clamp(top, 0, 1 - minH),
        w: clamp(right - left, minW, 1),
        h: clamp(bottom - top, minH, 1),
      };
      syncCropBoxDOM();
    }

    function onDragEnd() {
      dragState = null;
    }

    // 导出流程
    async function exportResult() {
      if (exporting || settled) return;
      exporting = true;
      okBtn.disabled = true;
      cancelBtn.disabled = true;
      resetBtn.disabled = true;
      closeBtn.disabled = true;
      okBtn.setAttribute('aria-busy', 'true');
      okBtn.setAttribute('aria-label', '正在处理…');

      let exportCanvas = null;
      let thumbCanvas = null;

      try {
        const { sx, sy, sw, sh } = getSourceWindow();
        const cropSrcX = sx + crop.x * sw;
        const cropSrcY = sy + crop.y * sh;
        const cropSrcW = Math.max(1, crop.w * sw);
        const cropSrcH = Math.max(1, crop.h * sh);

        const expSize = fitWithin(cropSrcW, cropSrcH, cfg.maxExportSide);
        exportCanvas = document.createElement('canvas');
        exportCanvas.width = expSize.width;
        exportCanvas.height = expSize.height;
        const ectx = exportCanvas.getContext('2d');
        if (!ectx) throw new Error('无法创建导出画布，请重试。');

        ectx.fillStyle = '#ffffff';
        ectx.fillRect(0, 0, expSize.width, expSize.height);
        ectx.imageSmoothingEnabled = true;
        ectx.imageSmoothingQuality = 'high';

        if (canUseFilter && !isNeutralAdjust(adjust)) {
          ectx.filter = buildCssFilter(adjust);
        }
        ectx.drawImage(
          rotatedCanvas,
          cropSrcX,
          cropSrcY,
          cropSrcW,
          cropSrcH,
          0,
          0,
          expSize.width,
          expSize.height
        );
        ectx.filter = 'none';

        if (!isNeutralAdjust(adjust)) {
          applyPixelAdjust(ectx, expSize.width, expSize.height, adjust, !canUseFilter);
        }

        // 自动降质：0.90 -> 0.80 -> 0.70
        let uploadBlob = null;
        for (const q of [0.9, 0.8, 0.7]) {
          uploadBlob = await canvasToBlob(exportCanvas, 'image/jpeg', q);
          if (uploadBlob.size <= cfg.maxUploadBytes) break;
        }
        // 极端兜底：如果 0.70 仍大于 maxUploadBytes，再按比例略缩
        if (uploadBlob && uploadBlob.size > cfg.maxUploadBytes) {
          const fallbackSize = fitWithin(expSize.width, expSize.height, Math.round(cfg.maxExportSide * 0.75));
          const fbCanvas = document.createElement('canvas');
          fbCanvas.width = fallbackSize.width;
          fbCanvas.height = fallbackSize.height;
          const fbCtx = fbCanvas.getContext('2d');
          if (fbCtx) {
            fbCtx.drawImage(exportCanvas, 0, 0, fallbackSize.width, fallbackSize.height);
            uploadBlob = await canvasToBlob(fbCanvas, 'image/jpeg', 0.7);
          }
          releaseCanvas(fbCanvas);
        }

        // 本机「我的画夹」预览图 <= 1080px JPEG
        const thumbSize = fitWithin(expSize.width, expSize.height, DATA_URL_MAX_SIDE);
        thumbCanvas = document.createElement('canvas');
        thumbCanvas.width = thumbSize.width;
        thumbCanvas.height = thumbSize.height;
        const tctx = thumbCanvas.getContext('2d');
        if (!tctx) throw new Error('无法生成画夹预览图。');
        tctx.fillStyle = '#ffffff';
        tctx.fillRect(0, 0, thumbSize.width, thumbSize.height);
        tctx.drawImage(exportCanvas, 0, 0, thumbSize.width, thumbSize.height);
        const photoDataUrl = thumbCanvas.toDataURL('image/jpeg', 0.85);

        finish(true, { uploadBlob, photoDataUrl });
      } catch (err) {
        finish(false, err);
      } finally {
        releaseCanvas(exportCanvas);
        releaseCanvas(thumbCanvas);
      }
    }

    // 清理资源
    function onResize() {
      resizeCanvas();
    }

    function onDrawerTransitionEnd(ev) {
      if (ev.target === drawerCollapse) {
        resizeCanvas();
      }
    }

    function onCancelEvent(ev) {
      ev.preventDefault();
      if (!exporting) finish(true, null);
    }

    function cleanup() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      if (stageResizeObserver) {
        try {
          stageResizeObserver.disconnect();
        } catch {
          // ignore
        }
        stageResizeObserver = null;
      }
      drawerCollapse.removeEventListener('transitionend', onDrawerTransitionEnd);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('mousemove', onDragMove);
      window.removeEventListener('mouseup', onDragEnd);
      window.removeEventListener('touchmove', onDragMove);
      window.removeEventListener('touchend', onDragEnd);
      window.removeEventListener('touchcancel', onDragEnd);
      cropBox.removeEventListener('mousedown', onDragStart);
      cropBox.removeEventListener('touchstart', onDragStart);
      dialog.removeEventListener('cancel', onCancelEvent);

      try {
        if (dialog.open && typeof dialog.close === 'function') {
          dialog.close();
        }
      } catch {
        // ignore
      }
      dialog.remove();
      releaseCanvas(previewCanvas);
      releaseCanvas(rotatedCanvas);
      releaseCanvas(baseCanvas);
      rotatedCanvas = null;
    }

    function finish(ok, val) {
      if (settled) return;
      settled = true;
      activeEditorOpen = false;
      cleanup();
      if (ok) resolve(val);
      else reject(val);
    }

    // 绑定事件
    tabCropBtn.addEventListener('click', () => {
      if (drawerOpen && activeTab === 'crop') {
        drawerOpen = false;
      } else {
        activeTab = 'crop';
        drawerOpen = true;
      }
      syncDrawerUI();
    });

    tabColorBtn.addEventListener('click', () => {
      if (drawerOpen && activeTab === 'tone') {
        drawerOpen = false;
      } else {
        activeTab = 'tone';
        drawerOpen = true;
      }
      syncDrawerUI();
    });

    toggleDrawerBtn.addEventListener('click', () => {
      drawerOpen = !drawerOpen;
      syncDrawerUI();
    });

    for (const [key, btn] of aspectButtons.entries()) {
      btn.addEventListener('click', () => applyAspectToCrop(key));
    }

    function rotateBy(delta) {
      rotation = ((rotation + delta) % 360 + 360) % 360;
      const prev = rotatedCanvas;
      rotatedCanvas = drawRotatedToCanvas(baseCanvas, rotation);
      releaseCanvas(prev);
      crop = { x: 0, y: 0, w: 1, h: 1 };
      renderPreview();
      if (aspectKey !== 'free') applyAspectToCrop(aspectKey);
    }

    rotLeftBtn.addEventListener('click', () => rotateBy(-90));
    rotRightBtn.addEventListener('click', () => rotateBy(90));
    cropResetBtn.addEventListener('click', resetAll);
    toneResetBtn.addEventListener('click', resetToneOnly);

    zoomInput.addEventListener('input', () => {
      zoom = clamp(parseFloat(zoomInput.value) || 1, 1, 3);
      zoomVal.textContent = `${zoom.toFixed(1)}×`;
      syncRangeProgress(zoomInput);
      scheduleRender();
    });

    for (const def of colorDefs) {
      const inp = colorInputs.get(def.key);
      const val = colorVals.get(def.key);
      inp.addEventListener('input', () => {
        const n = parseInt(inp.value, 10) || 0;
        adjust[def.key] = n;
        val.textContent = n > 0 ? `+${n}` : `${n}`;
        syncRangeProgress(inp);
        scheduleRender();
      });
    }

    resetBtn.addEventListener('click', resetAll);
    closeBtn.addEventListener('click', () => {
      if (!exporting) finish(true, null);
    });
    cancelBtn.addEventListener('click', () => {
      if (!exporting) finish(true, null);
    });
    okBtn.addEventListener('click', () => {
      exportResult();
    });

    cropBox.addEventListener('mousedown', onDragStart);
    cropBox.addEventListener('touchstart', onDragStart, { passive: false });
    drawerCollapse.addEventListener('transitionend', onDrawerTransitionEnd);
    window.addEventListener('mousemove', onDragMove);
    window.addEventListener('mouseup', onDragEnd);
    window.addEventListener('touchmove', onDragMove, { passive: false });
    window.addEventListener('touchend', onDragEnd);
    window.addEventListener('touchcancel', onDragEnd);
    window.addEventListener('resize', onResize);
    dialog.addEventListener('cancel', onCancelEvent);

    if (typeof ResizeObserver === 'function') {
      stageResizeObserver = new ResizeObserver(() => {
        resizeCanvas();
      });
      stageResizeObserver.observe(stageWrap);
    }

    // 初始化 Tab & 抽屉状态
    syncDrawerUI();

    // 弹出原生 modal
    try {
      if (typeof dialog.showModal === 'function') {
        dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    } catch {
      dialog.setAttribute('open', '');
    }
    try {
      if (typeof dialog.focus === 'function') {
        dialog.focus({ preventScroll: true });
      }
    } catch {
      // ignore
    }

    // 首帧渲染（确保 dialog 已完成布局测量）
    requestAnimationFrame(() => {
      if (!settled) renderPreview();
    });
  });
}
