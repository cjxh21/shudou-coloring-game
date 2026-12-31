import {drawing, blank, startGame} from "./game.js";
import {mountBeanButtons, syncBeanState, assetUrl} from "./ui_kit.js";
import {openPhotoEditor} from "./photo_editor.js";
import {runOnboarding} from "./onboarding.js";

const $ = selector => document.querySelector(selector);
const samples = [
  ["p06","崖边海鹦"],
  ["h01","日照金山"],
  ["m01","星月夜"],
  ["h06","蘑菇奇境"],
  ["h11","草莓蛋糕"],
  ["m02","戴珍珠耳环的少女"],
  ["h02","麦浪云海"],
  ["h04","湖畔花阶"],
  ["h03","铃兰花仙"],
  ["h05","海湾花语"],
  ["h07","花溪木屋"],
  ["h08","郁金香小屋"],
  ["h09","雪山木屋"],
  ["h10","荷塘小屋"],
  ["h12","猫猫书店"],
  ["h13","灯塔海岛"],
  ["m03","向日葵"],
  ["m04","日出·印象"],
  ["m05","蒙娜丽莎"],
  ["m06","睡莲"],
  ["p09","莓果松饼"],
];
const modal = $("#modal"), content = $("#content");
let player, current, run, messageTimer;
let activeView = "home";
let lastJobId = "";
let latestConfig = null;
let sharedWorksCache = [];
const TOOL_PREFS_KEY = "shudou_tool_prefs_v1";
const CLIENT_TOKEN_KEY = "shudou_client_token_v1";
const DEFAULT_TOOL_PREFS = {showSameColor: true, showLocate: true};

function getClientToken() {
  try {
    let tok = localStorage.getItem(CLIENT_TOKEN_KEY) || "";
    if (!tok) {
      const bytes = new Uint8Array(16);
      if (typeof crypto !== "undefined" && crypto.getRandomValues) {
        crypto.getRandomValues(bytes);
        tok = [...bytes].map(b => b.toString(16).padStart(2, "0")).join("");
      } else {
        tok = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`;
      }
      localStorage.setItem(CLIENT_TOKEN_KEY, tok);
    }
    return tok;
  } catch {
    return "";
  }
}

function loadToolPrefs() {
  try {
    const raw = JSON.parse(localStorage.getItem(TOOL_PREFS_KEY) || "null");
    if (!raw || typeof raw !== "object") return {...DEFAULT_TOOL_PREFS};
    return {
      showSameColor: raw.showSameColor !== false,
      showLocate: raw.showLocate !== false,
    };
  } catch {
    return {...DEFAULT_TOOL_PREFS};
  }
}

let toolPrefs = loadToolPrefs();

function saveToolPrefs(next) {
  toolPrefs = {
    showSameColor: next?.showSameColor !== false,
    showLocate: next?.showLocate !== false,
  };
  try {
    localStorage.setItem(TOOL_PREFS_KEY, JSON.stringify(toolPrefs));
  } catch {}
  applyToolPrefs();
}

function updatePlayToolLabels() {
  const bolt = $("#bolt");
  if (bolt) {
    bolt.setAttribute("aria-label", "同色全涂");
    bolt.setAttribute("title", "同色全涂：开启后点色卡或同号块可一键填完该色");
  }
  const hint = $("#hint");
  if (hint) {
    hint.setAttribute("aria-label", "定位色块");
    hint.setAttribute("title", "定位色块：定位当前色号的未填区域");
  }
}

function applyToolPrefs() {
  const bolt = $("#bolt");
  if (bolt) {
    if (!toolPrefs.showSameColor) {
      if (bolt.getAttribute("aria-pressed") === "true") {
        // Trigger game.js handler to turn off internal oneTapAll state before hiding.
        try { bolt.click(); } catch {}
        bolt.setAttribute("aria-pressed", "false");
        syncBeanState(bolt, false);
      }
      bolt.hidden = true;
    } else {
      bolt.hidden = false;
    }
  }
  const hint = $("#hint");
  if (hint) {
    hint.hidden = !toolPrefs.showLocate;
  }
}

function injectV4Styles() {
  if (document.getElementById("shudou-app-v4-style")) return;
  const style = document.createElement("style");
  style.id = "shudou-app-v4-style";
  style.textContent = `
.shared-card {
  display: flex;
  flex-direction: column;
  text-align: left;
  padding: 0;
  overflow: hidden;
}
.shared-open {
  display: block;
  width: 100%;
  border: none;
  background: transparent;
  padding: 0;
  text-align: left;
  cursor: pointer;
  color: inherit;
  font: inherit;
}
.shared-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 6px 10px 10px;
  border-top: 1px dashed rgba(141, 121, 104, 0.22);
}
.shared-act-group {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.shared-act-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0;
  border: none;
  background: transparent;
  box-shadow: none;
  cursor: pointer;
}
.shared-act-btn[aria-pressed="true"] {
  border: none;
  background: transparent;
  box-shadow: none;
}
.shared-act-count {
  font-size: 12px;
  font-weight: 700;
  color: var(--muted, #826e5e);
  font-variant-numeric: tabular-nums;
  min-width: 12px;
}
.comments-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 240px;
  overflow-y: auto;
  margin: 8px 0 12px;
  padding-right: 2px;
}
.comment-item {
  background: var(--paper, #fef9f3);
  border: 1px solid var(--line, #e4d7c7);
  border-radius: 12px;
  padding: 8px 10px;
}
.comment-head {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
  color: var(--muted, #826e5e);
  margin-bottom: 4px;
}
.comment-author {
  font-weight: 700;
  color: var(--ink, #523e31);
}
.comment-text {
  font-size: 13.5px;
  line-height: 1.45;
  color: var(--ink, #523e31);
  word-break: break-word;
  white-space: pre-wrap;
}
.anon-check-row {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 600;
  color: var(--muted, #826e5e);
  cursor: pointer;
  margin: 4px 0 8px;
}
.settings-section {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px dashed rgba(141, 121, 104, 0.3);
}
.settings-section-title {
  font-size: 13px;
  font-weight: 800;
  color: var(--ink, #523e31);
  margin: 0 0 8px;
}
.settings-toggle-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 7px 10px;
  margin-bottom: 6px;
  border-radius: 12px;
  background: var(--paper, #fef9f3);
  border: 1px solid var(--line, #e4d7c7);
  cursor: pointer;
}
.settings-toggle-text {
  display: flex;
  flex-direction: column;
  gap: 1px;
}
.settings-toggle-text strong {
  font-size: 13.5px;
  color: var(--ink, #523e31);
}
.settings-toggle-text span {
  font-size: 11.5px;
  color: var(--muted, #826e5e);
}
.settings-model-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.settings-model-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 12px;
  background: var(--paper, #fef9f3);
  border: 1px solid var(--line, #e4d7c7);
  cursor: pointer;
  font-size: 13px;
}
.settings-model-item.is-disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
`;
  document.head.appendChild(style);
}
const LOCAL_BUILD_ID = document.querySelector('meta[name="app-build"]')?.content?.trim() || "";
const BUILD_CHECK_INTERVAL_MS = 20_000;
let serverBuildId = LOCAL_BUILD_ID;
let updateAvailable = false;
let lastBuildCheckAt = 0;
let updateBannerEl = null;
let updateNoticed = false;
const unavailable = "暂时无法确认照片的处理方式，请刷新后再上传。你可以先试玩画册。";
let privacy = "正在确认照片的处理方式…";
let configRequest = null;
let configTime = 0;

function photoNotice(config) {
  const review = config.moderationEnabled
    ? "缩略图经 Magpie 发给 DeepSeek 审核和取名，通过后才开始重绘。"
    : "取名时可能通过 Magpie 将缩略图发给 DeepSeek。";
  const redraw = config.cloud
    ? "照片可能经 VibeToken 发给 Seedream 5.0 Flash 云端重绘，或由本地 H3 重绘。"
    : "重绘由本地 H3 完成。";
  return "照片会上传到薯豆服务器临时处理。" + review + redraw + "请勿上传含隐私信息的照片。";
}

// --- Local device-private persistence (IndexedDB + localStorage) ---
// Keeps uploaded works, progress, and in-flight jobs strictly on this device.
const DB_NAME = "shudou_coloring_v1";
const DB_VERSION = 1;
const STORE_WORKS = "works";
const STORE_SAMPLES = "sample_progress";
const PENDING_KEY = "shudou_pending_job_v1";
const PENDING_TTL_MS = 30 * 60 * 1000;
let dbPromise = null;

function openDb() {
  if (dbPromise) return dbPromise;
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  dbPromise = new Promise(resolve => {
    let settled = false;
    const done = val => { if (!settled) { settled = true; clearTimeout(timer); resolve(val); } };
    const timer = setTimeout(() => done(null), 2500);
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_WORKS)) {
          const store = db.createObjectStore(STORE_WORKS, {keyPath: "id"});
          store.createIndex("updatedAt", "updatedAt");
        }
        if (!db.objectStoreNames.contains(STORE_SAMPLES)) {
          db.createObjectStore(STORE_SAMPLES, {keyPath: "id"});
        }
      };
      req.onsuccess = () => done(req.result);
      req.onerror = () => done(null);
      req.onblocked = () => done(null);
    } catch { done(null); }
  });
  return dbPromise;
}

async function runTx(storeName, mode, fn) {
  const db = await openDb();
  if (!db) return null;
  return new Promise(resolve => {
    let settled = false;
    const done = val => { if (!settled) { settled = true; clearTimeout(timer); resolve(val); } };
    const timer = setTimeout(() => done(null), 2500);
    try {
      const tx = db.transaction(storeName, mode);
      const req = fn(tx.objectStore(storeName));
      if (req && "onsuccess" in req) {
        req.onsuccess = () => done(req.result ?? true);
        req.onerror = () => done(null);
      } else {
        tx.oncomplete = () => done(true);
        tx.onerror = () => done(null);
        tx.onabort = () => done(null);
      }
    } catch { done(null); }
  });
}

const storage = {
  async listWorks() {
    const items = await runTx(STORE_WORKS, "readonly", s => s.getAll());
    return Array.isArray(items) ? items.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0)) : [];
  },
  async getWork(id) {
    return (await runTx(STORE_WORKS, "readonly", s => s.get(id))) || null;
  },
  async saveWork(work) {
    const record = {...work, updatedAt: Date.now()};
    return (await runTx(STORE_WORKS, "readwrite", s => s.put(record))) !== null ? record : null;
  },
  async updateWorkProgress(id, filled, completed) {
    const existing = await this.getWork(id);
    if (!existing) return false;
    existing.filled = filled;
    existing.doneCount = filled.length;
    existing.completed = !!completed;
    existing.updatedAt = Date.now();
    return (await runTx(STORE_WORKS, "readwrite", s => s.put(existing))) !== null;
  },
  async deleteWork(id) {
    return (await runTx(STORE_WORKS, "readwrite", s => s.delete(id))) !== null;
  },
  async getSampleProgress(sampleId) {
    const row = await runTx(STORE_SAMPLES, "readonly", s => s.get(sampleId));
    return Array.isArray(row?.filled) ? row.filled : [];
  },
  async saveSampleProgress(sampleId, filled, completed) {
    if (completed || !filled.length) {
      return (await runTx(STORE_SAMPLES, "readwrite", s => s.delete(sampleId))) !== null;
    }
    return (await runTx(STORE_SAMPLES, "readwrite", s => s.put({
      id: sampleId, filled, updatedAt: Date.now(),
    }))) !== null;
  },
  async clearSampleProgress(ids) {
    const db = await openDb();
    if (!db) return false;
    return new Promise(resolve => {
      try {
        const tx = db.transaction(STORE_SAMPLES, "readwrite");
        const store = tx.objectStore(STORE_SAMPLES);
        if (Array.isArray(ids) && ids.length) {
          for (const id of ids) store.delete(id);
        } else {
          store.clear();
        }
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
        tx.onabort = () => resolve(false);
      } catch { resolve(false); }
    });
  },
  savePending(pending) {
    const base = {
      id: pending.id,
      name: pending.name || "我的薯豆画作",
      photoDataUrl: pending.photoDataUrl || "",
      startedAt: pending.startedAt || Date.now(),
    };
    try { localStorage.setItem(PENDING_KEY, JSON.stringify(base)); }
    catch {
      try { localStorage.setItem(PENDING_KEY, JSON.stringify({...base, photoDataUrl: ""})); }
      catch {}
    }
  },
  getPending() {
    try {
      const parsed = JSON.parse(localStorage.getItem(PENDING_KEY) || "null");
      if (!parsed?.id || Date.now() - (parsed.startedAt || 0) > PENDING_TTL_MS) {
        this.clearPending();
        return null;
      }
      return parsed;
    } catch { return null; }
  },
  clearPending() {
    try { localStorage.removeItem(PENDING_KEY); } catch {}
  },
};

function makeWorkTitle(fileName) {
  const stem = (fileName || "").replace(/^.*[\\/]/, "").replace(/\.[^.]+$/, "")
    .replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim();
  const generic = /^(img|dsc|pxl|photo|image|screenshot|wechatimg|mmexport|blob)[\s\d]*$/i;
  if (stem && stem.length <= 24 && !generic.test(stem)) return stem;
  const d = new Date();
  const pad = n => String(n).padStart(2, "0");
  return `薯豆画作 ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function safeImageUri(uri) {
  if (typeof uri !== "string") return "/icon.svg";
  if (/^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(uri)) return uri;
  if (uri.startsWith("/") && !uri.startsWith("//")) return uri;
  return "/icon.svg";
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, ch => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

async function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(Error("读取图片失败"));
    reader.readAsDataURL(blob);
  });
}

async function makeThumbFromSvg(svgText) {
  const svgUrl = URL.createObjectURL(new Blob([svgText], {type: "image/svg+xml"}));
  try {
    const img = new Image();
    img.src = svgUrl;
    await img.decode();
    const k = Math.min(1, 520 / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(img.naturalWidth * k));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * k));
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.84);
  } catch {
    return "";
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}

function applyConfigUi(config) {
  latestConfig = config;
  configTime = Date.now();
  privacy = photoNotice(config);
  const existingNote = $("#cloudNote");
  if (config.cloud || config.moderationEnabled) {
    const note = existingNote || document.createElement("div");
    note.id = "cloudNote";
    note.className = "small";
    note.textContent = config.moderationEnabled
      ? "确认上传后，照片先审核再重绘"
      : "确认后由 VibeToken 和 Seedream 5.0 云端重绘";
    if (!existingNote) $("#fileNote")?.after(note);
  } else {
    existingNote?.remove();
  }
}

function refreshConfig() {
  // A fresh browser must finish receiving its session cookie before another request can renew it.
  if (!configRequest) configRequest = fetchConfig().finally(() => { configRequest = null; });
  return configRequest;
}

async function fetchConfig() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch("/api/config", {signal:controller.signal, cache:"no-store"});
    const config = response.ok && await response.json();
    if (typeof config?.cloud !== "boolean" || typeof config.provider !== "string") throw Error();
    if (config.sessionRequired && (typeof config.sessionToken !== "string" || !config.sessionToken)) throw Error();
    if (config.cloud && config.provider !== "bytedance/seedream-5.0-flash") throw Error();
    applyConfigUi(config);
    return config;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function loadConfig() {
  $("#choose").disabled = true;
  if ($("#cameraChoose")) $("#cameraChoose").disabled = true;
  const config = await refreshConfig();
  if (config) {
    $("#choose").disabled = false;
    if ($("#cameraChoose")) $("#cameraChoose").disabled = false;
    return config;
  }
  $("#fileNote").textContent = privacy = unavailable;
  return null;
}
const configReady = loadConfig();

function legacyConfig(config) {
  // Old servers can serve new static assets before the coordinated restart.
  return config.moderationEnabled === undefined && !config.sessionToken && !config.turnstileSiteKey;
}

async function writeConfig() {
  await configReady;
  // Renew before the twelve-hour session expires, including after a sleeping tab is resumed.
  if (configRequest || !latestConfig || Date.now() - configTime > 10 * 60 * 60 * 1000) {
    if (!await refreshConfig()) throw Error("暂时无法确认会话，请刷新后再试。");
  }
  return latestConfig;
}

let turnstileScript = null;
function loadTurnstile() {
  if (window.turnstile?.render) return Promise.resolve(window.turnstile);
  if (turnstileScript) return turnstileScript;
  turnstileScript = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    const fail = () => {
      clearTimeout(timer);
      script.remove();
      turnstileScript = null;
      reject(Error("安全验证暂时不可用，请检查网络后重试。"));
    };
    const timer = setTimeout(fail, 15000);
    script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    script.async = true;
    script.onerror = fail;
    script.onload = () => {
      clearTimeout(timer);
      if (window.turnstile?.render) resolve(window.turnstile);
      else fail();
    };
    document.head.append(script);
  });
  return turnstileScript;
}

// Each protected submission needs a new token. A separate dialog keeps challenges
// interactive even when a share, comment or feedback form is already modal.
async function verifySubmission(sitekey, action, signal) {
  const prompt = document.createElement("dialog");
  prompt.className = "verification";
  prompt.setAttribute("aria-label", "安全验证");
  prompt.innerHTML = '<p role="status">正在进行安全验证…</p><div></div><button type="button" class="pill">取消验证</button>';
  document.body.append(prompt);
  let widget, timer;
  try {
    prompt.showModal();
    return await new Promise((resolve, reject) => {
      const cancel = () => reject(Error("已取消安全验证。"));
      const fail = () => reject(Error("安全验证未完成，请重试。"));
      prompt.querySelector("button").onclick = cancel;
      prompt.oncancel = cancel;
      signal?.addEventListener("abort", cancel, {once: true});
      prompt.onclose = () => signal?.removeEventListener("abort", cancel);
      timer = setTimeout(fail, 90000);
      loadTurnstile().then(api => {
        if (!prompt.open) return;
        widget = api.render(prompt.querySelector("div"), {
          sitekey, action, size: "compact", retry: "never",
          callback: token => token ? resolve(token) : fail(),
          "error-callback": fail, "expired-callback": fail, "timeout-callback": fail,
          "unsupported-callback": fail,
        });
      }).catch(reject);
    });
  } finally {
    clearTimeout(timer);
    prompt.close();
    prompt.remove();
    if (widget != null) window.turnstile.remove(widget);
  }
}

async function writeHeaders(action, signal, config) {
  config ||= await writeConfig();
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  const headers = {};
  if (typeof config.sessionToken === "string" && config.sessionToken) {
    headers["X-Shudou-Session"] = config.sessionToken;
  }
  if (action && config.turnstileSiteKey) {
    headers["X-Turnstile-Token"] = await verifySubmission(config.turnstileSiteKey, action, signal);
  }
  return headers;
}
const htmlIcon = name => '<svg aria-hidden="true"><use href="#' + name + '"/></svg>';
function view(id) {
  activeView = id;
  for (const sel of ["home","waiting","play"]) $("#" + sel).hidden = sel !== id;
  document.body.classList.toggle("playing", id === "play");
  window.scrollTo(0,0);
}
function notice(text) {
  const toast = $("#toast");
  toast.textContent = text;
  toast.hidden = false;
  clearTimeout(messageTimer);
  messageTimer = setTimeout(() => { toast.hidden = true; }, 3200);
}
function dialog(title, html) {
  $("#modalTitle").textContent = title;
  content.innerHTML = html;
  mountBeanButtons(content);
  modal.setAttribute("tabindex", "-1");
  modal.showModal();
  modal.focus({preventScroll: true});
}
$("#dismiss").onclick = () => modal.close();
modal.addEventListener("click", e => {
  if (e.target !== modal) return;
  const r = modal.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) modal.close();
});
$("#helpBtn").onclick = () => {
  dialog("薯豆小课堂 · 怎么玩", `
    <p><b>01　挑一张照片</b><br>直接点下面的画册开涂，或上传自己的照片（支持上传前裁切/旋转/调色），让薯豆帮你重绘并切好矢量数字色块。</p>
    <p><b>02　选色号 · 逐块涂满</b><br>点底部调色板选一个色号，画布上同号区域会以斜纹高亮，轻点即可上色。双指或滚轮可放大找小块数字。</p>
    <p><b>03　多层对比器（保护隐私）</b><br>涂色页右上角点「对照」：自己上传或内置示例支持 <b>四层三线</b>（①原图 → ②AI重绘 → ③SVG结果 → ④当前绘制），拖动画面中 <b>上(1)·中(2)·下(3)</b> 三条错位对比线可顺滑对比；玩他人公开作品时为保护原图隐私，自动切为 <b>双层一线</b>（SVG结果 ↔ 当前绘制）。</p>
    <p><b>04　自动保存与互动分享</b><br>作品和填色进度会保存在当前浏览器的「我的画夹」。共用设备请及时删除私人作品。你也可以选择公开分享，再和大家点赞留言。</p>
    <button type="button" data-bean="startPlay" aria-label="跟薯豆开涂！">跟薯豆开涂！</button>`);
  $("#content button").onclick = () => { modal.close(); $(".gallery").scrollIntoView({behavior:"smooth"}); };
};
$("#shareBtn").onclick = () => {
  dialog("邀请朋友跟薯豆一起涂", `<img class="qr" src="/qr.png" alt="扫码打开薯豆的涂色游戏">
    <p>用手机扫一扫，或把链接发给朋友。</p><button type="button" data-bean="copyLink" aria-label="复制游戏链接">复制游戏链接</button>`);
  $("#content button").onclick = async () => {
    try {
      await navigator.clipboard.writeText(location.origin + "/");
      notice("链接已复制到剪贴板");
    } catch { notice("请手动复制：" + location.origin + "/"); }
  };
};
$("#sources").onclick = () => dialog("照片来源与隐私", `
  <p>画册示例素材来源（仅供活动展示与互动体验）：</p>
  <p class="credits">
    · <strong>实拍照片</strong>：来自团队与现场玩家的日常拍照素材；<br>
    · <strong>网络图与公有领域名画</strong>：精选网络公开插画、摄影参考图及世界公有领域经典油画；<br>
    · <strong>AI 生图与重绘</strong>：经 AI 模型（Seedream 5.0 / 本地 H3）重绘，并由 48 色高保真矢量化算法生成涂色关卡。
  </p>
  <p>请仅上传有权使用的图片。${privacy}</p>
  <p>照片预览和画作会保存在当前浏览器。共用设备的其他使用者也能看到，请及时删除私人作品。临时生成结果领回后会请求服务器清理，第三方按各自规则处理数据。</p>
  <p>只有确认公开分享，作品才会进入画廊。新分享不会附带原始照片或照片预览。${latestConfig?.moderationEnabled ? "作品图片、关卡、标题、昵称和留言会经过审核。" : ""}</p>`);
async function json(url, {signal, timeoutMs = 12000, action, ...options} = {}) {
  if (options.method && options.method !== "GET") {
    const form = modal.open && content.firstElementChild;
    const headers = await writeHeaders(action, signal);
    if (form && (!modal.open || !form.isConnected)) throw Error("提交已取消。");
    options.headers = {...options.headers, ...headers};
  }
  const reqCtrl = new AbortController();
  const onParentAbort = () => reqCtrl.abort();
  if (signal) {
    if (signal.aborted) throw new DOMException("Aborted", "AbortError");
    signal.addEventListener("abort", onParentAbort, {once: true});
  }
  const timer = setTimeout(() => reqCtrl.abort(), timeoutMs);
  try {
    const r = await fetch(url, {...options, signal: reqCtrl.signal});
    const result = await r.json().catch(() => null);
    if (!r.ok || !result) throw Error(result?.error || "画室暂时连不上，请稍后再试。");
    return result;
  } catch (err) {
    if (err?.name === "AbortError" && !signal?.aborted) {
      if (action) throw Error("请求超时，请先确认是否已经提交成功。");
      throw new TypeError("请求超时，正在重连…");
    }
    throw err;
  } finally {
    clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onParentAbort);
  }
}

function uploadBinary(url, body, headers, signal, onPercent) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException("Aborted", "AbortError"));
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.timeout = 45000;
    if (body?.type) xhr.setRequestHeader("Content-Type", body.type);
    for (const [k, v] of Object.entries(headers || {})) xhr.setRequestHeader(k, v);
    const onAbort = () => xhr.abort();
    if (signal) signal.addEventListener("abort", onAbort, {once: true});
    const cleanup = () => { if (signal) signal.removeEventListener("abort", onAbort); };
    xhr.upload.onprogress = e => {
      if (e.lengthComputable && e.total > 0 && onPercent) {
        onPercent(Math.min(100, Math.round((e.loaded * 100) / e.total)));
      }
    };
    xhr.onload = () => {
      cleanup();
      let result = null;
      try { result = JSON.parse(xhr.responseText); } catch {}
      if (xhr.status >= 200 && xhr.status < 300 && result) return resolve(result);
      reject(Error(result?.error || `上传失败（HTTP ${xhr.status}），请重试。`));
    };
    xhr.onerror = () => { cleanup(); reject(new TypeError("网络中断，上传未能完成，请检查网络后重试。")); };
    xhr.ontimeout = () => { cleanup(); reject(Error("上传超时（超过 45 秒），请检查网络或换小一点的图片重试。")); };
    xhr.onabort = () => { cleanup(); reject(new DOMException("Aborted", "AbortError")); };
    xhr.send(body);
  });
}

for (const [id, name] of samples) {
  const button = document.createElement("button");
  button.className = "sample";
  button.dataset.id = id;
  button.innerHTML = `<div><img alt="" src="/samples/${id}.webp"></div>
    <span>${name}<span class="next">${htmlIcon("arrow")}</span></span>`;
  button.onclick = () => loadSample(id, name);
  $("#samples").append(button);
}

async function renderMyWorks() {
  const section = $("#myWorksSection");
  const container = $("#myWorks");
  const works = await storage.listWorks();
  section.hidden = works.length === 0;
  container.replaceChildren();
  for (const work of works) {
    const card = document.createElement("div");
    card.className = "work-card";
    card.dataset.workId = work.id;
    const total = work.total || work.level?.regions?.length || 0;
    const doneCount = Array.isArray(work.filled) ? work.filled.length : (work.doneCount || 0);
    const completed = total > 0 && doneCount >= total;
    const badgeText = completed ? "已完成 ✓" : `${doneCount} / ${total}`;
    const thumb = safeImageUri(work.thumbDataUrl || work.photoDataUrl || "/icon.svg");
    card.innerHTML = `
      <button type="button" class="work-open">
        <div class="work-thumb">
          <img alt="">
          <span class="work-badge${completed ? " done" : ""}">${badgeText}</span>
        </div>
        <span class="work-meta">
          <span class="work-name">${escapeHtml(work.name || "我的薯豆画作")}</span>
          <span class="next">${htmlIcon("arrow")}</span>
        </span>
      </button>
      <button type="button" class="work-del" aria-label="删除这幅画" title="删除这幅画">${htmlIcon("close")}</button>
      <button type="button" class="work-share" aria-label="公开分享给大家玩" title="公开分享给大家玩">${htmlIcon("globe-icon")}<span>公开分享给大家玩</span></button>`;
    card.querySelector(".work-thumb img").src = thumb;
    card.querySelector(".work-open").onclick = () => openSavedWork(work.id);
    card.querySelector(".work-share").onclick = e => {
      e.stopPropagation();
      openShareWorkDialog(work);
    };
    card.querySelector(".work-del").onclick = e => {
      e.stopPropagation();
      dialog("删除这幅画？", `<p>《${escapeHtml(work.name || "我的薯豆画作")}》将从本机「我的画夹」中移除，无法恢复。</p>
        <div class="modal-bean-actions">
          <button type="button" data-bean="delConfirm" data-del-confirm aria-label="确认删除">确认删除</button>
          <button type="button" data-bean="keep" data-del-keep aria-label="先留着">先留着</button>
        </div>`);
      $("#content [data-del-keep]").onclick = () => modal.close();
      $("[data-del-confirm]").onclick = async () => {
        modal.close();
        await storage.deleteWork(work.id);
        await renderMyWorks();
        notice("已从本机画夹移除");
      };
    };
    container.append(card);
  }
}

async function openSavedWork(workId) {
  const work = await storage.getWork(workId);
  if (!work?.level) {
    notice("这幅画的本地记录已不存在");
    return renderMyWorks();
  }
  play(work.level, work.name || "我的薯豆画作", work.photoDataUrl || work.thumbDataUrl || "/icon.svg", {
    workId: work.id,
    redraw: work.redrawDataUrl || null,
    initialFilled: Array.isArray(work.filled) ? work.filled : [],
    persisted: true,
  });
}

function formatCommentTime(iso) {
  if (!iso || typeof iso !== "string") return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 16).replace("T", " ");
  const pad = n => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}-${d.getDate()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function syncPlaySocialBar(item) {
  const bar = $("#playSocialBar");
  if (!bar) return;
  if (!item?.id) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  const liked = Boolean(item.likedByMe);
  const likesCount = Number(item.likesCount) || 0;
  const commentsCount = Number(item.commentsCount) || 0;
  const likeBtn = $("#playLikeBtn");
  const likeCountEl = $("#playLikeCount");
  const commentBtn = $("#playCommentBtn");
  const commentCountEl = $("#playCommentCount");
  if (likeBtn) {
    likeBtn.setAttribute("aria-pressed", liked ? "true" : "false");
    syncBeanState(likeBtn, liked);
    likeBtn.onclick = () => toggleSharedLike(item, null);
  }
  if (likeCountEl) likeCountEl.textContent = String(likesCount);
  if (commentCountEl) commentCountEl.textContent = String(commentsCount);
  if (commentBtn) {
    commentBtn.onclick = () => openCommentsDialog(item);
  }
}

async function toggleSharedLike(item, cardEl) {
  if (!item?.id) return;
  const itemId = String(item.id);
  const resolvedCard = cardEl || document.querySelector(`.shared-card[data-shared-id="${CSS.escape ? CSS.escape(itemId) : itemId}"]`);
  const cardLikeBtn = resolvedCard?.querySelector(".shared-like-btn");
  const cardCountEl = resolvedCard?.querySelector(".shared-like-count");
  const isPlayCurrent = current?.sharedItem && String(current.sharedItem.id) === itemId;
  const playLikeBtn = isPlayCurrent ? $("#playLikeBtn") : null;
  const playCountEl = isPlayCurrent ? $("#playLikeCount") : null;
  if (cardLikeBtn?.disabled || playLikeBtn?.disabled) return;
  if (cardLikeBtn) cardLikeBtn.disabled = true;
  if (playLikeBtn) playLikeBtn.disabled = true;
  try {
    const token = getClientToken();
    const headers = token ? {"X-Client-Token": token} : {};
    const res = await json("/api/shared/" + encodeURIComponent(item.id) + "/like", {
      method: "POST",
      headers,
      timeoutMs: 8000,
    });
    const liked = Boolean(res?.liked);
    const likesCount = Number.isFinite(Number(res?.likesCount)) ? Number(res.likesCount) : (item.likesCount || 0);
    item.likedByMe = liked;
    item.likesCount = likesCount;
    if (cardLikeBtn) {
      cardLikeBtn.setAttribute("aria-pressed", liked ? "true" : "false");
      syncBeanState(cardLikeBtn, liked);
    }
    if (cardCountEl) cardCountEl.textContent = String(likesCount);
    if (isPlayCurrent) {
      current.sharedItem.likedByMe = liked;
      current.sharedItem.likesCount = likesCount;
      if (playLikeBtn) {
        playLikeBtn.setAttribute("aria-pressed", liked ? "true" : "false");
        syncBeanState(playLikeBtn, liked);
      }
      if (playCountEl) playCountEl.textContent = String(likesCount);
    }
    // Keep hero carousel popularity in sync with latest likes.
    const idx = sharedWorksCache.findIndex(w => String(w.id) === itemId);
    if (idx >= 0) {
      sharedWorksCache[idx] = {...sharedWorksCache[idx], likedByMe: liked, likesCount};
    }
    syncHeroCarouselWithShared(sharedWorksCache);
  } catch (err) {
    notice(err?.message || "点赞失败，请稍后再试");
  } finally {
    if (cardLikeBtn) cardLikeBtn.disabled = false;
    if (playLikeBtn) playLikeBtn.disabled = false;
  }
}

function openCommentsDialog(workItem) {
  if (!workItem?.id) return;
  const workTitle = workItem.title || workItem.name || "玩家分享画作";
  const currentWorkId = String(workItem.id);
  dialog(`留言板 · 《${workTitle}》`, `
    <div id="commentsList" class="comments-list">
      <p class="modal-note">正在加载留言…</p>
    </div>
    ${latestConfig?.moderationEnabled ? '<p class="modal-note">昵称和留言将通过 Magpie 发给 DeepSeek 审核，通过后才会公开。</p>' : ""}
    <label class="form-field">
      <span class="form-label">昵称（≤16 字，可选）</span>
      <input id="commentAuthorInput" class="form-input" type="text" maxlength="16" placeholder="留空或勾选匿名将显示为匿名小伙伴">
    </label>
    <label class="anon-check-row">
      <input id="commentAnonCheckbox" type="checkbox">
      <span>匿名留言</span>
    </label>
    <label class="form-field">
      <span class="form-label">写点鼓励或夸夸（≤120 字）</span>
      <textarea id="commentTextInput" class="form-textarea" maxlength="120" rows="2" placeholder="涂得真好看！"></textarea>
    </label>
    <p class="form-error" id="commentError" hidden></p>
    <div class="modal-bean-actions">
      <button type="button" id="commentSubmitBtn" data-bean="sendComment" aria-label="发送留言">发送留言</button>
      <button type="button" id="commentCloseBtn" data-bean="closeBtn" aria-label="关闭">关闭</button>
    </div>`);

  const listEl = $("#commentsList");
  const authorInput = $("#commentAuthorInput");
  const anonBox = $("#commentAnonCheckbox");
  const textInput = $("#commentTextInput");
  const errEl = $("#commentError");
  const submitBtn = $("#commentSubmitBtn");
  $("#commentCloseBtn").onclick = () => modal.close();
  anonBox.onchange = () => {
    authorInput.disabled = anonBox.checked;
    if (anonBox.checked) authorInput.value = "";
  };

  async function refreshComments() {
    if (!listEl) return;
    try {
      const res = await json("/api/shared/" + encodeURIComponent(currentWorkId) + "/comments", {
        cache: "no-store",
        timeoutMs: 8000,
      });
      const items = Array.isArray(res?.items) ? res.items : [];
      const totalCount = Number.isFinite(Number(res?.totalCount)) ? Number(res.totalCount) : items.length;
      workItem.commentsCount = totalCount;
      const cardCount = document.querySelector(`.shared-card[data-shared-id="${CSS.escape ? CSS.escape(currentWorkId) : currentWorkId}"] .shared-comment-count`);
      if (cardCount) cardCount.textContent = String(totalCount);
      if (current?.sharedItem && String(current.sharedItem.id) === currentWorkId) {
        current.sharedItem.commentsCount = totalCount;
        const playCommentCount = $("#playCommentCount");
        if (playCommentCount) playCommentCount.textContent = String(totalCount);
      }
      const cached = sharedWorksCache.find(w => String(w.id) === currentWorkId);
      if (cached) cached.commentsCount = totalCount;

      listEl.replaceChildren();
      if (!items.length) {
        const empty = document.createElement("p");
        empty.className = "modal-note";
        empty.textContent = "还没有留言，快来抢个沙发吧！";
        listEl.append(empty);
        return;
      }
      for (const c of items) {
        const row = document.createElement("div");
        row.className = "comment-item";
        const head = document.createElement("div");
        head.className = "comment-head";
        const author = document.createElement("span");
        author.className = "comment-author";
        author.textContent = c.isAnonymous ? "匿名小伙伴" : (c.author || "匿名小伙伴");
        const time = document.createElement("span");
        time.textContent = formatCommentTime(c.createdAt);
        head.append(author, time);
        const body = document.createElement("div");
        body.className = "comment-text";
        body.textContent = String(c.text || "");
        row.append(head, body);
        listEl.append(row);
      }
    } catch (err) {
      listEl.innerHTML = `<p class="modal-note">${escapeHtml(err?.message || "加载留言失败，请稍后重试")}</p>`;
    }
  }

  submitBtn.onclick = async () => {
    errEl.hidden = true;
    const text = (textInput.value || "").trim();
    if (!text) {
      errEl.textContent = "先写一点内容再发送哦（1-120 字）。";
      errEl.hidden = false;
      return;
    }
    const anonymous = Boolean(anonBox.checked);
    const author = anonymous ? "" : (authorInput.value || "").trim();
    submitBtn.disabled = true;
    notice("正在发送留言…");
    try {
      await json("/api/shared/" + encodeURIComponent(currentWorkId) + "/comments", {
        method: "POST",
        action: "comment",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({author, anonymous, text}),
        timeoutMs: 45000,
      });
      textInput.value = "";
      await refreshComments();
      notice("留言已发布");
    } catch (err) {
      errEl.textContent = err?.message || "发送失败，请稍后再试。";
      errEl.hidden = false;
    } finally {
      submitBtn.disabled = false;
    }
  };

  refreshComments();
}

// --- Shared public gallery ("大家都在涂") ---
async function renderSharedWorks() {
  const section = $("#sharedSection");
  const container = $("#sharedWorks");
  if (!section || !container) return;
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    let data = null;
    try {
      const token = getClientToken();
      const headers = token ? {"X-Client-Token": token} : {};
      const r = await fetch("/api/shared?sort=hot", {
        signal: controller.signal,
        cache: "no-store",
        headers,
      });
      if (r.status === 404 || !r.ok) {
        section.hidden = true;
        sharedWorksCache = [];
        syncHeroCarouselWithShared([]);
        return;
      }
      data = await r.json().catch(() => null);
    } finally {
      clearTimeout(timer);
    }
    const items = Array.isArray(data)
      ? data
      : Array.isArray(data?.items)
        ? data.items
        : Array.isArray(data?.works)
          ? data.works
          : Array.isArray(data?.shared)
            ? data.shared
            : [];
    sharedWorksCache = items.filter(item => item && item.id);
    syncHeroCarouselWithShared(sharedWorksCache);
    if (!sharedWorksCache.length) {
      section.hidden = true;
      container.replaceChildren();
      return;
    }
    container.replaceChildren();
    for (const item of sharedWorksCache) {
      const id = item.id;
      const title = item.title || item.name || "玩家分享画作";
      const author = item.author || "匿名小伙伴";
      const thumb = safeImageUri(item.thumbDataUrl || item.thumb || item.preview || "/icon.svg");
      const regionsCount = item.regionCount || item.total || item.regions?.length || 0;
      const likesCount = Number(item.likesCount) || 0;
      const commentsCount = Number(item.commentsCount) || 0;
      const likedByMe = Boolean(item.likedByMe);
      const card = document.createElement("div");
      card.className = "shared-card";
      card.dataset.sharedId = String(id);
      card.innerHTML = `
        <button type="button" class="shared-open">
          <div class="work-thumb">
            <img alt="">
            ${regionsCount ? `<span class="work-badge">${escapeHtml(regionsCount)} 块</span>` : ""}
          </div>
          <span class="work-meta">
            <span class="work-name">${escapeHtml(title)}</span>
            <span class="next">${htmlIcon("arrow")}</span>
          </span>
          <span class="shared-sub">
            <span class="shared-author">by ${escapeHtml(author)}</span>
          </span>
        </button>
        <div class="shared-actions">
          <div class="shared-act-group">
            <button type="button" class="shared-act-btn shared-like-btn" data-bean="like" aria-pressed="${likedByMe ? "true" : "false"}" aria-label="点赞">赞</button>
            <span class="shared-act-count shared-like-count">${escapeHtml(likesCount)}</span>
          </div>
          <div class="shared-act-group">
            <button type="button" class="shared-act-btn shared-comment-btn" data-bean="comment" aria-label="留言">留言</button>
            <span class="shared-act-count shared-comment-count">${escapeHtml(commentsCount)}</span>
          </div>
        </div>`;
      card.querySelector(".work-thumb img").src = thumb;
      card.querySelector(".shared-open").onclick = () => loadSharedWork(id, title);
      card.querySelector(".shared-like-btn").onclick = e => {
        e.stopPropagation();
        toggleSharedLike(item, card);
      };
      card.querySelector(".shared-comment-btn").onclick = e => {
        e.stopPropagation();
        openCommentsDialog(item);
      };
      container.append(card);
    }
    mountBeanButtons(container);
    section.hidden = container.children.length === 0;
  } catch {
    section.hidden = true;
  }
}

async function loadSharedWork(id, fallbackTitle) {
  const task = run = {controller: new AbortController(), photo: "/icon.svg"};
  $("#workingPhoto").src = task.photo;
  progress(-1, "正在铺开大家都在涂的画…", fallbackTitle || "公开分享画作");
  view("waiting");
  try {
    const sampleKey = "shared-" + id;
    const token = getClientToken();
    const headers = token ? {"X-Client-Token": token} : {};
    const [res, savedFilled] = await Promise.all([
      json("/api/shared/" + encodeURIComponent(id), {signal: task.controller.signal, headers}),
      storage.getSampleProgress(sampleKey),
    ]);
    if (task !== run) return;
    const level = res?.level && res.level.svg ? res.level : res;
    if (!level?.svg || !Array.isArray(level.regions)) {
      throw Error("这幅分享画作的数据不完整，请换一幅试试。");
    }
    const title = res?.title || res?.name || fallbackTitle || "玩家分享画作";
    const total = level.regions.length || 0;
    const initialFilled = savedFilled.length > 0 && savedFilled.length < total ? savedFilled : [];
    const persisted = (await openDb()) !== null;
    const cached = sharedWorksCache.find(w => String(w.id) === String(id)) || {};
    const sharedItem = {
      id: res?.id || id,
      title,
      author: res?.author || cached.author || "匿名小伙伴",
      likesCount: Number.isFinite(Number(res?.likesCount)) ? Number(res.likesCount) : (Number(cached.likesCount) || 0),
      commentsCount: Number.isFinite(Number(res?.commentsCount)) ? Number(res.commentsCount) : (Number(cached.commentsCount) || 0),
      likedByMe: typeof res?.likedByMe === "boolean" ? res.likedByMe : Boolean(cached.likedByMe),
    };
    // Public mode returns redrawDataUrl only (3-layer 2-handle); Tailscale test mode may also return originalDataUrl (4-layer 3-handle).
    play(level, title, res.originalDataUrl || null, {
      sampleId: sampleKey,
      redraw: res.redrawDataUrl || null,
      initialFilled,
      persisted,
      sharedItem,
    });
  } catch (error) {
    if (task === run) failure(error, () => loadSharedWork(id, fallbackTitle));
  }
}

function openShareWorkDialog(work) {
  if (!work?.level) return notice("未找到可分享的作品数据");
  const defaultTitle = (work.name || "我的薯豆画作").trim().slice(0, 30);
  const shareNote = "将公开作品名、显示昵称、AI 重绘图和涂色关卡。本次分享不会上传原始照片或照片预览。" +
    (latestConfig?.moderationEnabled ? "作品图片、关卡及文字会先通过 Magpie 和 DeepSeek 审核。" : "");
  dialog("公开分享给大家玩", `
    <p class="modal-note">${shareNote}</p>
    <label class="form-field">
      <span class="form-label">作品名称</span>
      <input id="shareTitleInput" class="form-input" type="text" maxlength="30" value="${escapeHtml(defaultTitle)}" placeholder="给这幅画起个名字">
    </label>
    <label class="form-field">
      <span class="form-label">昵称（可选）</span>
      <input id="shareAuthorInput" class="form-input" type="text" maxlength="20" placeholder="薯豆玩家">
    </label>
    <label class="anon-check-row">
      <input id="shareAnonCheckbox" type="checkbox">
      <span>匿名分享</span>
    </label>
    <p class="form-error" id="shareError" hidden></p>
    <div class="modal-bean-actions">
      <button type="button" id="shareSubmitBtn" data-bean="confirmShare" aria-label="确认公开分享">确认公开分享</button>
      <button type="button" id="shareCancelBtn" data-bean="noShare" aria-label="先不分享">先不分享</button>
    </div>`);
  const shareAuthorInput = $("#shareAuthorInput");
  const shareAnonCheckbox = $("#shareAnonCheckbox");
  shareAnonCheckbox.onchange = () => {
    shareAuthorInput.disabled = shareAnonCheckbox.checked;
    if (shareAnonCheckbox.checked) shareAuthorInput.value = "";
  };
  $("#shareCancelBtn").onclick = () => modal.close();
  $("#shareSubmitBtn").onclick = async () => {
    const btn = $("#shareSubmitBtn");
    const errEl = $("#shareError");
    errEl.hidden = true;
    const title = ($("#shareTitleInput").value || "").trim() || defaultTitle;
    const anonymous = Boolean(shareAnonCheckbox.checked);
    const author = anonymous ? "" : ((shareAuthorInput.value || "").trim() || "薯豆玩家");
    btn.disabled = true;
    notice("正在发布…");
    try {
      // Derive the thumbnail from the playable drawing, never from a saved photo preview.
      const thumbDataUrl = await makeThumbFromSvg(work.level.svg);
      if (!btn.isConnected || !modal.open) return;
      const payload = {
        title,
        author,
        anonymous,
        thumbDataUrl,
        redrawDataUrl: work.redrawDataUrl || "",
        level: work.level,
      };
      // Older browser records may carry redundant previews inside nested level metadata.
      const body = JSON.stringify(payload, function(key, value) {
        if (/^(photo|original)_?data_?url$/i.test(key)) return undefined;
        if (typeof value === "string" && value) {
          if (value === work.photoDataUrl || value === work.originalDataUrl) return undefined;
          if (this !== payload && /^data:image\//i.test(value)) return undefined;
        }
        return value;
      });
      await json("/api/shared", {
        method: "POST",
        action: "share",
        headers: {"Content-Type": "application/json"},
        body,
        timeoutMs: 45000,
      });
      await renderSharedWorks();
      if (!btn.isConnected || !modal.open) return;
      dialog("发布成功啦！", `
        <p>《${escapeHtml(title)}》已公开到首页「大家都在涂」画廊，大家点开就能涂同款！</p>
        <p class="modal-note">本次分享没有附带原始照片或照片预览。</p>
        <div class="modal-bean-actions">
          <button type="button" id="shareDoneBtn" data-bean="awesome" aria-label="太棒了">太棒了</button>
        </div>`);
      $("#shareDoneBtn").onclick = () => modal.close();
    } catch (err) {
      errEl.textContent = err?.message || "分享失败，请稍后再试。";
      errEl.hidden = false;
      btn.disabled = false;
    }
  };
}

// --- Persistent Settings & Feedback ---
async function compressFeedbackImage(file) {
  if (!file) return "";
  if (file.type === "image/svg+xml" || (file.type && !file.type.startsWith("image/"))) {
    throw Error("请选择 JPG、PNG 或 WebP 图片。");
  }
  const src = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = src;
    await img.decode().catch(() => { throw Error("无法读取这张图片，请换一张 JPG/PNG 重试。"); });
    const maxDim = 1280;
    const k = Math.min(1, maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(img.naturalWidth * k));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * k));
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const maxBytes = 4 * 1024 * 1024;
    for (const q of [0.85, 0.72, 0.56]) {
      const dataUrl = canvas.toDataURL("image/jpeg", q);
      if (dataUrl.length <= maxBytes) return dataUrl;
    }
    throw Error("压缩后图片仍超过 4MB，请换一张更小的图片。");
  } finally {
    URL.revokeObjectURL(src);
  }
}

function openFeedbackDialog() {
  let attachedImage = "";
  const ctxPage = activeView || "home";
  const ctxTitle = current?.title || "";
  const ctxJobId = lastJobId || storage.getPending()?.id || "";
  dialog("提交问题反馈", `
    <div class="form-field">
      <span class="form-label">问题分类</span>
      <div class="radio-grid">
        <label class="radio-chip"><input type="radio" name="fbCat" value="bad_art" checked>图片转化不好看</label>
        <label class="radio-chip"><input type="radio" name="fbCat" value="ui_bug">页面有 Bug</label>
        <label class="radio-chip"><input type="radio" name="fbCat" value="wait_issue">等待太久或异常</label>
        <label class="radio-chip"><input type="radio" name="fbCat" value="other">其他建议</label>
      </div>
    </div>
    <label class="form-field">
      <span class="form-label">问题描述</span>
      <textarea id="fbMessage" class="form-textarea" maxlength="1000" placeholder="告诉薯豆哪里不好用或需要改进…"></textarea>
    </label>
    <div class="form-field">
      <span class="form-label">上传截图或图片（可选，自动压缩 ≤1280px / ≤4MB）</span>
      <div class="fb-upload-row">
        <button type="button" id="fbImageBtn" data-bean="pickImg" aria-label="选择图片">选择图片</button>
        <span class="fb-hint" id="fbFileState">未选择图片</span>
        <input type="file" accept="image/*" id="fbImageInput" hidden>
      </div>
      <div class="fb-preview" id="fbPreviewWrap" hidden>
        <img id="fbPreviewImg" alt="反馈图片预览">
        <button type="button" class="fb-remove" id="fbRemoveImgBtn" aria-label="移除图片">${htmlIcon("close")}</button>
      </div>
    </div>
    <p class="form-error" id="fbError" hidden></p>
    <div class="modal-bean-actions">
      <button type="button" id="fbSubmitBtn" data-bean="submitFeedback" aria-label="提交反馈">提交反馈</button>
      <button type="button" id="fbCancelBtn" data-bean="cancel" aria-label="取消">取消</button>
    </div>`);
  const errEl = $("#fbError");
  const fileInput = $("#fbImageInput");
  const previewWrap = $("#fbPreviewWrap");
  const previewImg = $("#fbPreviewImg");
  const fileState = $("#fbFileState");
  $("#fbCancelBtn").onclick = () => modal.close();
  $("#fbImageBtn").onclick = () => fileInput.click();
  $("#fbRemoveImgBtn").onclick = () => {
    attachedImage = "";
    fileInput.value = "";
    previewImg.removeAttribute("src");
    previewWrap.hidden = true;
    fileState.textContent = "未选择图片";
  };
  fileInput.onchange = async e => {
    errEl.hidden = true;
    const file = e.target.files?.[0];
    if (!file) return;
    fileState.textContent = "正在压缩图片…";
    try {
      const dataUrl = await compressFeedbackImage(file);
      attachedImage = dataUrl;
      previewImg.src = safeImageUri(dataUrl);
      previewWrap.hidden = false;
      fileState.textContent = `已准备（${Math.round((dataUrl.length * 0.75) / 1024)} KB）`;
    } catch (err) {
      attachedImage = "";
      fileInput.value = "";
      previewWrap.hidden = true;
      fileState.textContent = "未选择图片";
      errEl.textContent = err?.message || "图片处理失败。";
      errEl.hidden = false;
    }
  };
  $("#fbSubmitBtn").onclick = async () => {
    errEl.hidden = true;
    const category = content.querySelector('input[name="fbCat"]:checked')?.value || "other";
    const message = ($("#fbMessage").value || "").trim();
    if (!message && !attachedImage) {
      errEl.textContent = "请填写一点描述或上传一张图片后再提交哦。";
      errEl.hidden = false;
      return;
    }
    const btn = $("#fbSubmitBtn");
    btn.disabled = true;
    notice("正在提交反馈…");
    try {
      const payload = {
        category,
        text: message,
        page: ctxPage,
        title: ctxTitle,
        jobId: ctxJobId,
        ...(attachedImage ? {imageDataUrl: attachedImage} : {}),
      };
      const res = await json("/api/feedback", {
        method: "POST",
        action: "feedback",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
        timeoutMs: 20000,
      });
      const rawId = res?.id || res?.feedbackId || res?.feedback_id || "";
      const fbId = rawId
        ? (String(rawId).startsWith("fb-") ? String(rawId) : `fb-${rawId}`)
        : "fb-已收到";
      dialog("反馈已送达", `
        <p>收到啦！反馈编号 <b>${escapeHtml(fbId)}</b>，我们会尽快看。</p>
        <p class="modal-note">已自动附带当前页面（${escapeHtml(ctxPage)}）${ctxTitle ? `和作品《${escapeHtml(ctxTitle)}》` : ""}信息。</p>
        <div class="modal-bean-actions">
          <button type="button" id="fbDoneBtn" data-bean="ok" aria-label="好的">好的</button>
        </div>`);
      $("#fbDoneBtn").onclick = () => modal.close();
    } catch (err) {
      errEl.textContent = err?.message || "提交失败，请稍后再试。";
      errEl.hidden = false;
      btn.disabled = false;
    }
  };
}

function showUpdateBanner(nextBuildId) {
  if (updateBannerEl) {
    updateBannerEl.hidden = false;
    return;
  }
  const bar = document.createElement("div");
  bar.id = "updateBanner";
  bar.setAttribute("role", "status");
  bar.style.cssText = [
    "position:fixed",
    "left:50%",
    "bottom:18px",
    "transform:translateX(-50%)",
    "z-index:1200",
    "display:flex",
    "align-items:center",
    "gap:10px",
    "max-width:calc(100vw - 28px)",
    "padding:10px 14px",
    "border-radius:999px",
    "background:#3b2718",
    "color:#fff4dd",
    "box-shadow:0 8px 24px rgba(59,39,24,.28)",
    "font-size:14px",
    "line-height:1.3",
  ].join(";");
  const text = document.createElement("span");
  text.textContent = nextBuildId
    ? `发现新版本（${nextBuildId.slice(0, 8)}），刷新后生效（保留我的画夹）`
    : "发现新版本，刷新后生效（保留我的画夹）";
  const refreshBtn = document.createElement("button");
  refreshBtn.type = "button";
  refreshBtn.textContent = "立即刷新";
  refreshBtn.style.cssText = [
    "border:none",
    "border-radius:999px",
    "padding:6px 12px",
    "background:#f7c038",
    "color:#3b2718",
    "font-weight:700",
    "font-size:13px",
    "cursor:pointer",
    "white-space:nowrap",
  ].join(";");
  refreshBtn.onclick = () => forceRefreshApp();
  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.setAttribute("aria-label", "稍后再说");
  closeBtn.textContent = "×";
  closeBtn.style.cssText = [
    "border:none",
    "background:transparent",
    "color:#fff4dd",
    "font-size:18px",
    "line-height:1",
    "padding:0 4px",
    "cursor:pointer",
    "opacity:.8",
  ].join(";");
  closeBtn.onclick = () => { bar.hidden = true; };
  bar.append(text, refreshBtn, closeBtn);
  document.body.append(bar);
  updateBannerEl = bar;
}

function applyServerBuildId(nextBuildId) {
  if (typeof nextBuildId !== "string" || !nextBuildId.trim()) return;
  serverBuildId = nextBuildId.trim();
  const isNew = Boolean(LOCAL_BUILD_ID && serverBuildId !== LOCAL_BUILD_ID);
  if (!isNew) return;
  updateAvailable = true;
  showUpdateBanner(serverBuildId);
  if (!updateNoticed) {
    updateNoticed = true;
    notice("发现新版本，点击刷新即可更新（保留我的画夹）");
  }
  const verEl = $("#settingsBuildVersion");
  if (verEl) {
    verEl.textContent = `${LOCAL_BUILD_ID} · 发现新版本`;
    verEl.style.color = "#c2410c";
  }
  const refreshBtn = $("#settingsForceRefreshBtn");
  if (refreshBtn && !refreshBtn.disabled) {
    const label = refreshBtn.querySelector("span");
    if (label) label.textContent = "发现新版本 · 立即刷新";
    refreshBtn.setAttribute("aria-label", "发现新版本 · 立即刷新");
  }
}

async function checkForAppUpdate({force = false} = {}) {
  const now = Date.now();
  if (!force && now - lastBuildCheckAt < BUILD_CHECK_INTERVAL_MS) return null;
  lastBuildCheckAt = now;
  try {
    const data = await json("/api/status", {cache: "no-store", timeoutMs: 5000});
    if (data?.buildId) applyServerBuildId(data.buildId);
    return data;
  } catch {
    return null;
  }
}

async function forceRefreshApp() {
  try {
    if (typeof window !== "undefined" && "caches" in window && window.caches?.keys) {
      const keys = await window.caches.keys();
      await Promise.all(keys.map(k => window.caches.delete(k).catch(() => false)));
    }
  } catch {}
  try {
    if (typeof navigator !== "undefined" && navigator.serviceWorker?.getRegistrations) {
      const regs = await navigator.serviceWorker.getRegistrations();
      await Promise.all(regs.map(r => r.unregister().catch(() => false)));
    }
  } catch {}
  const sep = location.pathname.includes("?") ? "&" : "?";
  location.replace(`${location.pathname}${sep}_refresh=${Date.now()}`);
}

async function openSettingsDialog() {
  const versionText = LOCAL_BUILD_ID
    ? (updateAvailable ? `${LOCAL_BUILD_ID} · 发现新版本` : LOCAL_BUILD_ID)
    : "dev";
  const cfg = latestConfig || await refreshConfig().catch(() => null);
  const canSwitchModel = cfg?.modelSwitchAllowed === true && Array.isArray(cfg?.models) && cfg.models.length > 0;
  const activeModelId = cfg?.activeModel || (cfg?.cloud ? "seedream" : "h3");
  const modelSwitchHtml = canSwitchModel
    ? `<div class="settings-section" id="settingsModelSection">
        <p class="settings-section-title">后端生图模型</p>
        <div class="settings-model-list" id="settingsModelList">
          ${cfg.models.map(m => {
            const id = String(m.id || "");
            const label = String(m.label || id);
            const avail = m.available !== false;
            const checked = id === activeModelId;
            return `<label class="settings-model-item${avail ? "" : " is-disabled"}">
              <span><input type="radio" name="settingsModel" value="${escapeHtml(id)}"${checked ? " checked" : ""}${avail ? "" : " disabled"}> ${escapeHtml(label)}</span>
              <span class="settings-val">${avail ? (checked ? "使用中" : "切换") : "未就绪"}</span>
            </label>`;
          }).join("")}
        </div>
        <p class="form-error" id="settingsModelError" hidden></p>
      </div>`
    : "";

  const allowWaitDemo = cfg?.modelSwitchAllowed === true;
  const waitDemoHtml = allowWaitDemo
    ? `<div class="settings-section" id="settingsWaitDemoSection" style="display:flex;justify-content:center">
        <button type="button" id="settingsWaitDemoBtn" data-bean="waitDemo" aria-label="进度预览">进度预览</button>
      </div>`
    : "";

  dialog("画室设置", `
    <div class="settings-card">
      <div class="settings-row">
        <span>本机「我的画夹」</span>
        <span class="settings-val" id="settingsWorksCount">统计中…</span>
      </div>
      <div class="settings-row">
        <span>画室实时状态</span>
        <span class="settings-val" id="settingsStudioStatus">查询中…</span>
      </div>
      <div class="settings-row">
        <span>程序版本</span>
        <span class="settings-val" id="settingsBuildVersion"${updateAvailable ? ' style="color:#c2410c"' : ""}>${escapeHtml(versionText)}</span>
      </div>
    </div>
    <div class="settings-refresh-wrap">
      <button type="button" id="settingsForceRefreshBtn" data-bean="refresh" aria-label="${updateAvailable ? "发现新版本 · 立即刷新" : "检查更新 / 强制刷新"}">${updateAvailable ? "发现新版本 · 立即刷新" : "强制刷新"}</button>
    </div>
    <p class="modal-note">清理网页缓存并强制加载最新版，不会丢失「我的画夹」作品和涂色进度。</p>
    <div class="settings-section">
      <p class="settings-section-title">涂色辅助工具显示</p>
      <label class="settings-toggle-row">
        <span class="settings-toggle-text">
          <strong>同色全涂</strong>
          <span>开启后点色卡或同号块，一键涂满该颜色的全部区域</span>
        </span>
        <input type="checkbox" id="settingsShowSameColor"${toolPrefs.showSameColor ? " checked" : ""}>
      </label>
      <label class="settings-toggle-row">
        <span class="settings-toggle-text">
          <strong>定位色块</strong>
          <span>显示定位按钮，找不到未填小块时立刻帮你闪光定位</span>
        </span>
        <input type="checkbox" id="settingsShowLocate"${toolPrefs.showLocate ? " checked" : ""}>
      </label>
    </div>
    ${modelSwitchHtml}
    <div class="settings-section">
      <div class="settings-actions">
        <button type="button" id="settingsOnboardingBtn" data-bean="replayTour" aria-label="重看新手引导">重看新手引导</button>
        <button type="button" id="settingsFeedbackBtn" data-bean="submitFeedback" aria-label="提交问题反馈">提交问题反馈</button>
      </div>
      <div class="settings-actions" style="margin-top:8px">
        <button type="button" id="settingsClearSamplesBtn" data-bean="clearSamples" aria-label="清空示例进度">清空示例进度</button>
        <button type="button" id="settingsHelpBtn" data-bean="help" aria-label="使用说明">使用说明</button>
      </div>
    </div>
    ${waitDemoHtml}`);

  $("#settingsShowSameColor").onchange = e => {
    saveToolPrefs({...toolPrefs, showSameColor: Boolean(e.target.checked)});
    notice(e.target.checked ? "已显示「同色全涂」" : "已隐藏「同色全涂」");
  };
  $("#settingsShowLocate").onchange = e => {
    saveToolPrefs({...toolPrefs, showLocate: Boolean(e.target.checked)});
    notice(e.target.checked ? "已显示「定位色块」" : "已隐藏「定位色块」");
  };
  if (canSwitchModel) {
    const modelErr = $("#settingsModelError");
    for (const radio of content.querySelectorAll('input[name="settingsModel"]')) {
      radio.onchange = async e => {
        const nextModel = e.target.value;
        if (!nextModel) return;
        if (modelErr) modelErr.hidden = true;
        const radios = [...content.querySelectorAll('input[name="settingsModel"]')];
        for (const r of radios) r.disabled = true;
        try {
          const res = await json("/api/model", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({model: nextModel}),
            timeoutMs: 10000,
          });
          await refreshConfig();
          const chosenLabel = latestConfig?.models?.find(m => m.id === (res?.activeModel || nextModel))?.label || nextModel;
          notice(`已切换生图模型：${chosenLabel}`);
          for (const itemEl of content.querySelectorAll(".settings-model-item")) {
            const inp = itemEl.querySelector("input");
            const badge = itemEl.querySelector(".settings-val");
            if (inp && badge) {
              const isCur = inp.value === (res?.activeModel || nextModel);
              inp.checked = isCur;
              badge.textContent = itemEl.classList.contains("is-disabled") ? "未就绪" : (isCur ? "使用中" : "切换");
            }
          }
        } catch (err) {
          if (modelErr) {
            modelErr.textContent = err?.message || "切换模型失败，请稍后重试。";
            modelErr.hidden = false;
          }
        } finally {
          for (const r of radios) {
            if (!r.closest(".settings-model-item")?.classList.contains("is-disabled")) {
              r.disabled = false;
            }
          }
        }
      };
    }
  }
  $("#settingsOnboardingBtn").onclick = () => {
    modal.close();
    if (activeView === "play") {
      runOnboardingWithHooks({force: true});
    } else {
      loadTutorialLevel({easterEgg: false});
    }
  };
  if (allowWaitDemo) {
    $("#settingsWaitDemoBtn")?.addEventListener("click", () => {
      modal.close();
      openWaitProgressDemo();
    });
  }
  $("#settingsFeedbackBtn").onclick = () => openFeedbackDialog();
  $("#settingsHelpBtn").onclick = () => $("#helpBtn").onclick();
  $("#settingsForceRefreshBtn").onclick = async () => {
    const btn = $("#settingsForceRefreshBtn");
    if (btn) {
      btn.disabled = true;
      const span = btn.querySelector("span");
      if (span) span.textContent = "正在清理缓存并刷新…";
    }
    await forceRefreshApp();
  };
  $("#settingsClearSamplesBtn").onclick = async () => {
    const sampleIds = samples.map(([id]) => id);
    await storage.clearSampleProgress(sampleIds);
    notice("已清空示例图涂色进度");
  };
  storage.listWorks().then(works => {
    const el = $("#settingsWorksCount");
    if (el) el.textContent = `${works.length} 幅作品`;
  }).catch(() => {});
  json("/api/status", {cache: "no-store", timeoutMs: 5000}).then(d => {
    if (d?.buildId) applyServerBuildId(d.buildId);
    const el = $("#settingsStudioStatus");
    if (!el) return;
    const s = d?.studio;
    if (!s) {
      el.textContent = "画室在线";
      return;
    }
    const working = (s.redrawing || 0) + (s.vectorizing || 0);
    const queued = s.queued || 0;
    el.textContent = (working + queued) <= 0
      ? "空闲中，随时可传图"
      : `处理中 ${working} 人 · 排队 ${queued} 人`;
  }).catch(() => {
    const el = $("#settingsStudioStatus");
    if (el) el.textContent = "暂无法获取";
  });
}

$("#quickSettingsBtn")?.addEventListener("click", () => openSettingsDialog());
$("#playSettingsBtn")?.addEventListener("click", () => openSettingsDialog());
$("#waitFeedbackBtn")?.addEventListener("click", () => openFeedbackDialog());
$("#playInfoBtn")?.addEventListener("click", () => runOnboardingWithHooks({force: true}));
$("#shareWork")?.addEventListener("click", async () => {
  if (!current?.workId) return;
  const work = await storage.getWork(current.workId);
  if (!work) return notice("未找到本机保存的这幅画作");
  openShareWorkDialog(work);
});

let cat;
function catLevel() {
  cat ??= json("/samples/p03.json").catch(e => { cat = null; throw e; });
  return cat;
}
const sampleLevelCache = new Map();
function getSampleLevelCached(id) {
  if (id === "p03") return catLevel();
  if (!sampleLevelCache.has(id)) {
    sampleLevelCache.set(id, json("/samples/" + id + ".json").catch(e => {
      sampleLevelCache.delete(id);
      throw e;
    }));
  }
  return sampleLevelCache.get(id);
}

const wipe = $("#wipe");
if (wipe) {
  wipe.oninput = () => $("#compare")?.style.setProperty("--cut", wipe.value + "%");
}

// --- Hero carousel (built-in samples + hot public shared works) ---
const HERO_ROTATE_MS = 5000;
let heroSlides = [];
let heroIndex = 0;
let heroTimer = null;
let heroPaused = false;
let heroBound = false;

function buildHeroSlides(sharedItems = []) {
  const hotShared = [...sharedItems]
    .filter(item => item && item.id)
    .sort((a, b) => (Number(b.likesCount) || 0) - (Number(a.likesCount) || 0) || (Number(b.commentsCount) || 0) - (Number(a.commentsCount) || 0))
    .slice(0, 5)
    .map(item => ({
      kind: "shared",
      key: "shared:" + item.id,
      sharedId: item.id,
      title: item.title || item.name || "玩家分享画作",
      meta: `by ${item.author || "匿名小伙伴"} · ${Number(item.likesCount) || 0} 赞`,
      image: safeImageUri(item.thumbDataUrl || item.thumb || item.preview || "/icon.svg"),
    }));
  const builtIn = samples.slice(0, 6).map(([id, name]) => ({
    kind: "sample",
    key: "sample:" + id,
    sampleId: id,
    title: name,
    meta: "全风格示例 · 左右拖动对比线稿",
    image: `/samples/${id}.webp`,
  }));
  // Lead with curated full-style showcase (starting with puffin bird p06),
  // promoting community shared works once they reach >= 5 likes.
  const hasPopularShared = hotShared.some(s => {
    const raw = sharedItems.find(x => x.id === s.sharedId);
    return (Number(raw?.likesCount) || 0) >= 5;
  });
  return hasPopularShared ? [...hotShared, ...builtIn] : [...builtIn, ...hotShared];
}

function renderHeroSlide(index) {
  if (!heroSlides.length) return;
  heroIndex = ((index % heroSlides.length) + heroSlides.length) % heroSlides.length;
  const slide = heroSlides[heroIndex];
  const img = $("#compare img.full");
  const lineArt = $("#lineArt");
  const split = $(".split");
  const titleEl = $("#heroSlideTitle");
  const metaEl = $("#heroSlideMeta");
  const dotsEl = $("#heroDots");
  const snapshotBox = $(".snapshot");
  const snapshotImg = $(".snapshot img");

  if (img) {
    img.src = slide.image;
    img.alt = slide.title;
  }
  if (titleEl) titleEl.textContent = slide.title;
  if (metaEl) metaEl.textContent = slide.meta;
  if (snapshotBox) {
    if (slide.kind === "sample") {
      snapshotBox.hidden = false;
      if (snapshotImg) {
        snapshotImg.src = `/samples/${slide.sampleId}.jpg`;
        snapshotImg.alt = `${slide.title}原始照片`;
      }
    } else {
      snapshotBox.hidden = true;
    }
  }

  if (slide.kind === "sample") {
    if (lineArt) lineArt.hidden = false;
    if (split) split.hidden = false;
    if (wipe) wipe.hidden = false;
    const activeKey = slide.key;
    getSampleLevelCached(slide.sampleId).then(({svg}) => {
      if (heroSlides[heroIndex]?.key !== activeKey) return;
      const line = blank(drawing(svg));
      for (const path of line.querySelectorAll("[id]")) path.removeAttribute("id");
      lineArt?.replaceChildren(line);
    }).catch(() => {
      if (heroSlides[heroIndex]?.key !== activeKey) return;
      if (lineArt) lineArt.hidden = true;
      if (wipe) wipe.hidden = true;
      if (split) split.hidden = true;
    });
  } else {
    if (lineArt) {
      lineArt.replaceChildren();
      lineArt.hidden = true;
    }
    if (split) split.hidden = true;
    if (wipe) wipe.hidden = true;
  }

  if (dotsEl) {
    dotsEl.replaceChildren();
    heroSlides.forEach((s, i) => {
      const dot = document.createElement("button");
      dot.type = "button";
      dot.className = "hero-dot" + (i === heroIndex ? " is-active" : "");
      dot.setAttribute("aria-label", `切换到 ${s.title}`);
      dot.setAttribute("aria-current", i === heroIndex ? "true" : "false");
      dot.onclick = () => renderHeroSlide(i);
      dotsEl.append(dot);
    });
  }
}

function startHeroTimer() {
  if (heroTimer) clearInterval(heroTimer);
  if (heroSlides.length <= 1) return;
  heroTimer = setInterval(() => {
    if (!heroPaused && activeView === "home") {
      renderHeroSlide(heroIndex + 1);
    }
  }, HERO_ROTATE_MS);
}

function syncHeroCarouselWithShared(sharedItems = []) {
  const prevKey = heroSlides[heroIndex]?.key || "";
  heroSlides = buildHeroSlides(sharedItems);
  const keepIdx = heroSlides.findIndex(s => s.key === prevKey);
  renderHeroSlide(keepIdx >= 0 ? keepIdx : 0);
  startHeroTimer();
}

function initHeroCarousel() {
  heroSlides = buildHeroSlides(sharedWorksCache);
  renderHeroSlide(0);
  if (!heroBound) {
    heroBound = true;
    const carousel = $("#heroCarousel") || $("#compare");
    if (carousel) {
      carousel.addEventListener("mouseenter", () => { heroPaused = true; });
      carousel.addEventListener("mouseleave", () => { heroPaused = false; });
      carousel.addEventListener("touchstart", () => { heroPaused = true; }, {passive: true});
      carousel.addEventListener("touchend", () => { heroPaused = false; }, {passive: true});
      carousel.addEventListener("focusin", () => { heroPaused = true; });
      carousel.addEventListener("focusout", () => { heroPaused = false; });
    }
    $("#heroPrev")?.addEventListener("click", () => renderHeroSlide(heroIndex - 1));
    $("#heroNext")?.addEventListener("click", () => renderHeroSlide(heroIndex + 1));
    $("#heroPlayBtn")?.addEventListener("click", () => {
      const slide = heroSlides[heroIndex];
      if (!slide) return;
      if (slide.kind === "shared") loadSharedWork(slide.sharedId, slide.title);
      else loadSample(slide.sampleId, slide.title);
    });
  }
  startHeroTimer();
}
let waitClock = null;
let waitEta = {redrawSec: 22, h3Sec: 45, vectorizeSec: 12};
let waitState = {startedAt: 0, phase: "idle", phaseAt: 0, pct: 0, splitPct: 65, h3Fallback: false};

function computeSplitPct(eta = waitEta) {
  const r = Math.max(4, Number(waitState.h3Fallback ? eta?.h3Sec : eta?.redrawSec) || 22);
  const v = Math.max(3, Number(eta?.vectorizeSec) || 12);
  return Math.max(28, Math.min(86, Math.round(10 + 86 * (r / (r + v)))));
}

function updateWaitEta(eta) {
  if (!eta || typeof eta !== "object") return;
  const r = Number(eta.redrawSec);
  const h3 = Number(eta.h3Sec);
  const v = Number(eta.vectorizeSec);
  if (Number.isFinite(r) && r > 0) waitEta.redrawSec = r;
  if (Number.isFinite(h3) && h3 > 0) waitEta.h3Sec = h3;
  if (Number.isFinite(v) && v > 0) waitEta.vectorizeSec = v;
  const split = computeSplitPct(waitEta);
  waitState.splitPct = split;
  const zone = $(".bean-progress-zone");
  if (zone) zone.style.setProperty("--split", split + "%");
  const s1 = $("#etaStage1Label");
  const s2 = $("#etaStage2Label");
  if (s1) {
    s1.textContent = waitState.h3Fallback
      ? `本地 H3 约 ${Math.round(waitEta.h3Sec)}s`
      : `画线稿 ${Math.round(waitEta.redrawSec)}s`;
  }
  if (s2) s2.textContent = `切色块 ${Math.round(waitEta.vectorizeSec)}s`;
}

function setWaitGif(kind) {
  const gif = $("#waitMascotGif");
  if (!gif) return;
  const path = kind === "vectorizing"
    ? "/assets/mascot/stage2-svg-slice.gif"
    : "/assets/mascot/stage1-ai-draw.gif";
  const nextUrl = assetUrl(path);
  if (gif.getAttribute("src") !== nextUrl) {
    gif.setAttribute("src", nextUrl);
  }
}

function fmtDuration(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function setWaitPct(pct) {
  const clamped = Math.max(waitState.pct, Math.min(100, Math.round(pct)));
  waitState.pct = clamped;
  $("#waitProgress").style.width = clamped + "%";
  $("#waitPct").textContent = clamped + "%";
  const zone = $(".bean-progress-zone");
  if (zone) zone.style.setProperty("--pct", clamped + "%");
}

function forceWaitPct(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  waitState.pct = clamped;
  $("#waitProgress").style.width = clamped + "%";
  $("#waitPct").textContent = clamped + "%";
  const zone = $(".bean-progress-zone");
  if (zone) zone.style.setProperty("--pct", clamped + "%");
}

function updateStudioBusy(studio) {
  const el = $("#waitBusy");
  if (!studio) return;
  const working = (studio.redrawing || 0) + (studio.vectorizing || 0);
  const queued = studio.queued || 0;
  const active = studio.active || (working + queued);
  if (active <= 0) {
    el.textContent = "画室当前空闲，马上开画";
  } else if (queued > 0) {
    el.textContent = `当前 ${working} 人在画 · 排队 ${queued} 人`;
  } else {
    el.textContent = `当前 ${working} 人正在生成中`;
  }
}

function startWaitClock(startedAt = Date.now()) {
  stopWaitClock();
  $("#detail")?.classList.remove("is-h3-fallback");
  waitState = {startedAt, phase: "prep", phaseAt: Date.now(), pct: 10, splitPct: 65, h3Fallback: false};
  waitState.splitPct = computeSplitPct(waitEta);
  updateWaitEta(waitEta);
  setWaitGif("redrawing");
  $("#waitTelemetry").hidden = false;
  $("#waitProgress").style.width = "10%";
  $("#waitPct").textContent = "10%";
  const zone = $(".bean-progress-zone");
  if (zone) zone.style.setProperty("--pct", "10%");
  $("#waitBusy").textContent = "正在连接薯豆画室…";
  const tick = () => {
    const now = Date.now();
    const totalSec = (now - waitState.startedAt) / 1000;
    const phaseSec = (now - waitState.phaseAt) / 1000;
    $("#waitTimer").textContent = "已用时 " + fmtDuration(totalSec);
    const sp = waitState.splitPct || computeSplitPct(waitEta);
    if (waitState.phase === "redrawing") {
      // Smoothly fit stage 1: 10% -> splitPct using active stage ETA (cloud vs slower serial H3)
      const stage1Sec = waitState.h3Fallback ? waitEta.h3Sec : waitEta.redrawSec;
      const tau = Math.max(6, stage1Sec * 0.65);
      const span = Math.max(12, sp - 12);
      const est = 12 + span * (1 - Math.exp(-phaseSec / tau));
      setWaitPct(Math.min(sp - 1, est));
    } else if (waitState.phase === "vectorizing") {
      // Smoothly fit stage 2: splitPct -> 96% using server vectorizeSec ETA
      const tau = Math.max(4, waitEta.vectorizeSec * 0.6);
      const span = Math.max(8, 96 - sp);
      const est = sp + span * (1 - Math.exp(-phaseSec / tau));
      setWaitPct(Math.min(96, est));
    }
  };
  tick();
  waitClock = setInterval(tick, 300);
}

function setWaitPhase(phase, minPct) {
  if (waitState.phase !== phase) {
    waitState.phase = phase;
    waitState.phaseAt = Date.now();
  }
  if (typeof minPct === "number") setWaitPct(minPct);
}

function stopWaitClock(hide = true) {
  if (waitClock) {
    clearInterval(waitClock);
    waitClock = null;
  }
  if (hide) $("#waitTelemetry").hidden = true;
}

function setBeanLabel(btn, text) {
  if (!btn) return;
  btn.setAttribute("aria-label", text);
  if (btn.querySelector("img.bean-art")) {
    const sr = btn.querySelector(".sr-only");
    if (sr) sr.textContent = text;
  } else {
    btn.textContent = text;
  }
}

function progress(step, stage, detail) {
  $("#tryAgain").hidden = true;
  setBeanLabel($("#cancel"), "退出（不留痕）");
  $("#stage").textContent = stage;
  $("#detail").textContent = detail;
  $(".steps").hidden = step < 0;
  [...$(".steps").children].forEach((child,i) => child.classList.toggle("active",i <= step));
  $(".develop .scanbar").hidden = false;
}
function failure(error, retry) {
  stopWaitClock(true);
  $("#detail")?.classList.remove("is-h3-fallback");
  progress(-1, "薯豆这次没画好", error instanceof TypeError ? "连接中断，请检查网络后重试。" : error.message);
  $(".develop .scanbar").hidden = true;
  setBeanLabel($("#cancel"), "返回首页");
  const tryBtn = $("#tryAgain");
  if (tryBtn) {
    if (!tryBtn.dataset.bean) {
      tryBtn.dataset.bean = "retry";
      tryBtn.classList.remove("primary");
      mountBeanButtons(tryBtn);
    }
    tryBtn.hidden = false;
    tryBtn.onclick = retry;
  }
}

function runOnboardingWithHooks(opts = {}) {
  return runOnboarding({
    ...opts,
    onOpenTutorialLevel: () => loadTutorialLevel({easterEgg: false}),
    onUnlockEasterEgg: () => loadTutorialLevel({easterEgg: true}),
  });
}

async function loadTutorialLevel({easterEgg = false} = {}) {
  const url = assetUrl("/assets/levels/tutorial-meadow.json");
  try {
    const level = await json(url, {cache: "no-store"});
    if (!level?.svg || !Array.isArray(level.regions)) {
      throw Error("海报教学关数据格式不正确。");
    }
    if (easterEgg) {
      document.body.dataset.tutorialLevel = "egg";
      play(level, "彩蛋·薯豆草地海报", null, {
        initialFilled: [],
        persisted: false,
        tutorialMode: "egg",
      });
      notice("🎉 隐藏彩蛋已解锁：亲手涂满整张薯豆草地海报！");
    } else {
      const initialFilled = Array.isArray(level.meta?.tutorialInitialFilled)
        ? level.meta.tutorialInitialFilled
        : [];
      document.body.dataset.tutorialLevel = "1";
      play(level, "薯豆海报教学", null, {
        initialFilled,
        persisted: false,
        tutorialMode: "1",
      });
    }
  } catch (err) {
    notice(err?.message || "加载海报教学关失败，请稍后重试。");
  }
}

function play(level, name, photo, {workId = null, sampleId = null, redraw = null, initialFilled = [], persisted = false, sharedItem = null, tutorialMode = null} = {}) {
  cleanupWaitDemo();
  stopWaitClock(true);
  if (current?.flushProgress) current.flushProgress();
  if (player) {
    player.destroy();
    player = null;
  }
  if (current) {
    URL.revokeObjectURL(current.svg);
    if (current.source) URL.revokeObjectURL(current.source);
    if (current.png) URL.revokeObjectURL(current.png);
    current = null;
  }
  view("play");
  const svgUrl = text => URL.createObjectURL(new Blob([text],{type:"image/svg+xml"}));
  const svg = svgUrl(level.svg);
  const source = level.sourceSvg ? svgUrl(level.sourceSvg) : null;
  let saveTimer = null;
  let latestState = null;
  let finishReported = false;
  const eventKind = sharedItem ? "shared" : (sampleId ? "sample" : (tutorialMode ? "tutorial" : "upload"));
  const eventLevelId = String(sharedItem?.id || sampleId || workId || "custom").slice(0, 64);
  const flushProgress = () => {
    if (!latestState) return;
    clearTimeout(saveTimer);
    saveTimer = null;
    const {filled, completed} = latestState;
    latestState = null;
    if (workId) storage.updateWorkProgress(workId, filled, completed);
    else if (sampleId) storage.saveSampleProgress(sampleId, filled, completed);
  };
  const onProgress = (filled, completed) => {
    latestState = {filled, completed};
    if (completed && !finishReported) {
      finishReported = true;
      reportStudioEvent("play_finish", eventKind, eventLevelId);
    }
    clearTimeout(saveTimer);
    saveTimer = setTimeout(flushProgress, 250);
  };
  try {
    player = startGame(level, name, {photo, redraw, source, result: svg, initialFilled, onProgress});
    reportStudioEvent("play_start", eventKind, eventLevelId);
    const titleEl = $("#title");
    if (titleEl) {
      const fullName = String(name || "").trim();
      const chars = [...fullName];
      titleEl.textContent = chars.length > 6 ? chars.slice(0, 6).join("") + "…" : fullName;
      titleEl.title = fullName;
    }
    current = {svg, source, workId, sampleId, title: name, persisted, sharedItem, flushProgress};
    $("#shareWork").hidden = !workId;
    syncPlaySocialBar(sharedItem);
    updatePlayToolLabels();
    applyToolPrefs();
    setTimeout(() => {
      if (activeView !== "play") return;
      if (tutorialMode === "egg") return;
      runOnboardingWithHooks({force: tutorialMode === "1"});
    }, 350);
  } catch (error) {
    URL.revokeObjectURL(svg);
    if (source) URL.revokeObjectURL(source);
    view("waiting");
    throw error;
  }
}

async function forget(url) {
  if (!url) return;
  try {
    const headers = await writeHeaders();
    await fetch(url, {method:"DELETE", headers, keepalive:true});
  } catch { /* Unclaimed jobs are also removed by the server's expiry sweep. */ }
}
function home({cancelPending = false} = {}) {
  cleanupWaitDemo();
  stopWaitClock(true);
  delete document.body.dataset.tutorialLevel;
  if (run) {
    run.controller.abort();
    if (cancelPending) {
      storage.clearPending();
      forget(run.url);
    }
    if (run.photo?.startsWith("blob:")) URL.revokeObjectURL(run.photo);
  }
  run = null;
  $("#tryAgain").onclick = null;
  $("#workingPhoto").removeAttribute("src");
  if (current?.flushProgress) current.flushProgress();
  player?.destroy();
  player = null;
  if (current) {
    URL.revokeObjectURL(current.svg);
    if (current.source) URL.revokeObjectURL(current.source);
    if (current.png) URL.revokeObjectURL(current.png);
    current = null;
  }
  content.replaceChildren();
  $("#shareWork").hidden = true;
  const playSocialBar = $("#playSocialBar");
  if (playSocialBar) playSocialBar.hidden = true;
  view("home");
  renderMyWorks();
  renderSharedWorks();
  renderStudioStats();
}
$("#cancel").onclick = () => home({cancelPending: true});
$("#leave").onclick = () => {
  if (current?.persisted || !player?.inProgress) {
    const hadProgress = !!player?.inProgress;
    const isWork = !!current?.workId;
    home();
    if (hadProgress && isWork) notice("已自动保存到本机「我的画夹」");
    return;
  }
  dialog("退出这幅画？", `<p>当前设备无法自动保存，这次的填色进度不会保留。</p>
    <div class="modal-bean-actions">
      <button type="button" data-bean="exitHome" data-confirm aria-label="退出并返回首页">退出并返回首页</button>
      <button type="button" data-bean="continuePlay" data-keep-playing aria-label="继续填色">继续填色</button>
    </div>`);
  $("#content [data-keep-playing]").onclick = () => modal.close();
  $("[data-confirm]").onclick = () => { modal.close(); home(); };
};
window.addEventListener("pagehide", () => {
  if (current?.flushProgress) current.flushProgress();
});

async function loadSample(id, name) {
  const task = run = {controller:new AbortController(), photo:"/samples/" + id + ".jpg"};
  $("#workingPhoto").src = task.photo;
  progress(-1,"正在铺开画纸…",name);
  view("waiting");
  try {
    const [level, savedFilled] = await Promise.all([
      id === "p03" ? catLevel() : json("/samples/" + id + ".json",{signal:task.controller.signal}),
      storage.getSampleProgress(id),
    ]);
    if (task !== run) return;
    const total = level.regions?.length || 0;
    const initialFilled = savedFilled.length > 0 && savedFilled.length < total ? savedFilled : [];
    const persisted = (await openDb()) !== null;
    play(level, name, task.photo, {sampleId: id, redraw: "/samples/" + id + ".webp", initialFilled, persisted});
  } catch (error) {
    if (task === run) failure(error, () => loadSample(id,name));
  }
}

// Reduce large camera photos on-device, preserving orientation and dropping metadata.
function toBlob(canvas, format, quality) {
  return new Promise((resolve,reject) => canvas.toBlob(
    blob => blob ? resolve(blob) : reject(Error("暂时无法处理这张图片。")),format,quality));
}
async function normalize(file, src) {
  if (file.size > 40*1024*1024) throw Error("原图过大，请换一张小于 40 MB 的照片。");
  if (file.type === "image/svg+xml" || (file.type && !file.type.startsWith("image/")))
    throw Error("请使用 JPG、PNG 或 WebP 图片。");
  const img = new Image();
  img.src = src;
  await Promise.race([
    img.decode().catch(() => { throw Error("浏览器无法打开这张图片，请换用 JPG、PNG 或 WebP（如苹果实况/HEIC 可先截屏再传）。"); }),
    new Promise((_, reject) => setTimeout(() => reject(Error("读取原图超时，请换一张 JPG/PNG 或截屏后重试。")), 15000)),
  ]);
  const canvas = document.createElement("canvas");
  const k = Math.min(1,1600/Math.max(img.naturalWidth,img.naturalHeight));
  canvas.width = Math.max(1,Math.round(k*img.naturalWidth));
  canvas.height = Math.max(1,Math.round(k*img.naturalHeight));
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.drawImage(img,0,0,canvas.width,canvas.height);
  const uploadBlob = await toBlob(canvas, "image/jpeg", .94);

  // Compact local copy (<= 720px) for offline photo comparison in "我的画夹".
  const rk = Math.min(1, 720 / Math.max(canvas.width, canvas.height));
  const refCanvas = document.createElement("canvas");
  refCanvas.width = Math.max(1, Math.round(canvas.width * rk));
  refCanvas.height = Math.max(1, Math.round(canvas.height * rk));
  refCanvas.getContext("2d").drawImage(canvas, 0, 0, refCanvas.width, refCanvas.height);
  const photoDataUrl = refCanvas.toDataURL("image/jpeg", 0.8);
  return {uploadBlob, photoDataUrl};
}
function confirmCloudUpload(photo, config) {
  dialog("确认上传照片？", `
    <img class="upload-preview" alt="选中的照片">
    <p>${photoNotice(config)}</p>
    ${config.moderationEnabled ? '<p class="modal-note">公开分享时，作品图片、关卡和文字会另行审核。留言也需审核后才会展示。</p>' : ""}
    <div class="modal-bean-actions">
      <button type="button" id="cloudConsent" data-bean="agreeUp" aria-label="同意上传">同意上传</button>
      <button type="button" id="cloudCancel" data-bean="cancelUp" aria-label="取消上传">取消上传</button>
    </div>`);
  $("#content img").src = photo;
  return new Promise(resolve => {
    let agreed = false;
    modal.addEventListener("close", () => resolve(agreed), {once:true});
    $("#cloudCancel").onclick = () => modal.close();
    $("#cloudConsent").onclick = () => { agreed = true; modal.close(); };
  });
}

async function pollJob(task, jobId, workName, photoDataUrl, onRetry) {
  lastJobId = jobId || lastJobId;
  const {signal} = task.controller;
  const url = "/api/jobs/" + jobId;
  task.url = url;
  let failures = 0;
  try {
    while (!signal.aborted) {
      let result;
      try {
        result = await json(url, {signal});
        failures = 0;
      } catch (error) {
        if (error instanceof TypeError && ++failures < 6) {
          $("#detail").textContent = "正在重新连接画室…";
          await new Promise(resolve => setTimeout(resolve, 2000));
          continue;
        }
        throw error;
      }
      if (task !== run) return;
      const isH3 = result.fallback === "h3";
      if (isH3) {
        if (!waitState.h3Fallback) {
          waitState.h3Fallback = true;
          waitState.phaseAt = Date.now();
        }
        if (Number.isFinite(Number(result.h3EtaSec)) && Number(result.h3EtaSec) > 0) {
          waitEta.h3Sec = Number(result.h3EtaSec);
        }
      }
      if (result.eta) updateWaitEta(result.eta);
      if (result.studio && !isH3) updateStudioBusy(result.studio);
      if (typeof result.elapsed === "number" && result.elapsed > 0) {
        const serverStart = Date.now() - result.elapsed * 1000;
        if (serverStart < waitState.startedAt) waitState.startedAt = serverStart;
      }
      const detailEl = $("#detail");
      if (detailEl) detailEl.classList.toggle("is-h3-fallback", isH3 && result.status !== "vectorizing");
      const h3ReasonLead = "云端重绘暂时不可用，已切换至本地 H3 模型重绘。";
      switch (result.status) {
        case "ready": {
          setWaitPhase("done", 100);
          const level = {
            version: result.version,
            width: result.width,
            height: result.height,
            hasInk: result.hasInk,
            svg: result.svg,
            ...(result.sourceSvg ? {sourceSvg: result.sourceSvg} : {}),
            palette: result.palette,
            regions: result.regions,
            autoRegions: result.autoRegions || [],
            meta: result.meta || {},
          };
          const thumbDataUrl = await makeThumbFromSvg(level.svg);
          let redrawDataUrl = "";
          try {
            const pr = await fetch(url + "/preview.jpg", {signal});
            if (pr.ok) {
              redrawDataUrl = await blobToDataUrl(await pr.blob());
            }
          } catch {}
          const rawAutoTitle = typeof result.autoTitle === "string"
            ? result.autoTitle.replace(/[\r\n\t]+/g, " ").replace(/\s+/g, " ").trim()
            : "";
          const finalName = (rawAutoTitle.length >= 1 && rawAutoTitle.length <= 10)
            ? rawAutoTitle
            : workName;
          const workId = "work-" + jobId;
          const saved = await storage.saveWork({
            id: workId,
            name: finalName,
            createdAt: Date.now(),
            level,
            photoDataUrl: photoDataUrl || "",
            redrawDataUrl,
            thumbDataUrl,
            filled: [],
            total: level.regions.length,
            doneCount: 0,
            completed: false,
          });
          storage.clearPending();
          // Delete server copy only after persisting locally.
          forget(url);
          task.url = null;
          renderMyWorks();
          play(level, finalName, photoDataUrl || task.photo || thumbDataUrl, {
            workId: saved ? workId : null,
            redraw: redrawDataUrl || null,
            initialFilled: [],
            persisted: !!saved,
          });
          if (saved) notice("已自动保存到本机「我的画夹」");
          return;
        }
        case "error":
          storage.clearPending();
          throw Error(result.error);
        case "queued":
          if (result.phase === "reviewing") {
            setWaitPhase("reviewing", 10);
            progress(0, "薯豆正在审核照片…", "通过后开始重绘，你也可以退出换图。");
            break;
          }
          setWaitGif("redrawing");
          setWaitPhase("queued", isH3 ? 16 : 10);
          if (isH3) {
            const ahead = Number(result.h3Ahead ?? result.ahead) || 0;
            const estSec = Math.round((ahead + 1) * (waitEta.h3Sec || 45));
            progress(
              0,
              "已转本地 H3 排队中…",
              `${h3ReasonLead}本地 H3 仅支持单张串行处理，耗时和排队时间会明显变长` +
                (ahead > 0 ? `（前面还有 ${ahead} 幅，预计约 ${estSec} 秒）` : `（即将开始，预计约 ${estSec} 秒）`) +
                `，请耐心等待或点下方退出换图。`
            );
            $("#waitBusy").textContent = ahead > 0
              ? `本地 H3 单通道串行 · 前面排队 ${ahead} 幅（耗时较长）`
              : "本地 H3 单通道串行 · 即将开始绘制（耗时较长）";
          } else {
            progress(0, "薯豆画线稿中…", result.ahead ? `前面还有 ${result.ahead} 幅在排队` : "正在准备画笔");
          }
          break;
        case "redrawing":
          setWaitGif("redrawing");
          setWaitPhase("redrawing", isH3 ? 20 : 14);
          if (isH3) {
            const estSec = Math.round(waitEta.h3Sec || 45);
            progress(
              1,
              "本地 H3 单通道重绘中…",
              `${h3ReasonLead}本地 H3 仅支持单张串行，耗时比云端更长（预计约 ${estSec} 秒），请耐心等待哦~`
            );
            $("#waitBusy").textContent = "本地 H3 单通道串行重绘中 · 耗时较长请耐心等待";
          } else {
            progress(1, "薯豆画线稿中…", `预计约 ${Math.round(waitEta.redrawSec)} 秒`);
          }
          break;
        case "vectorizing":
          setWaitGif("vectorizing");
          setWaitPhase("vectorizing", waitState.splitPct || computeSplitPct(waitEta));
          progress(2, "薯豆切色块中…", `预计约 ${Math.round(waitEta.vectorizeSec)} 秒`);
          if (isH3) $("#waitBusy").textContent = "本地 H3 重绘完成，正在切色块…";
          if ($("#workingPhoto").getAttribute("src") === task.photo || !$("#workingPhoto").getAttribute("src")) {
            $("#workingPhoto").src = url + "/preview.jpg";
          }
          break;
        default:
          storage.clearPending();
          throw Error("生成中断，请重新尝试。");
      }
      const baseWait = (result.status === "queued" && result.ahead > 0) ? 2600 : 1600;
      await new Promise(resolve => setTimeout(resolve, baseWait + Math.floor(Math.random() * 400)));
    }
  } catch (error) {
    if (task !== run) return;
    storage.clearPending();
    forget(task.url);
    task.url = null;
    failure(error, onRetry || (() => home({cancelPending: true})));
  }
}

async function upload(file, preEdited = null) {
  await configReady;
  if (!file || run || modal.open) return;
  if (!latestConfig) return notice(unavailable);

  let edited = preEdited;
  if (!edited) {
    try {
      edited = await openPhotoEditor(file);
    } catch (err) {
      return notice(err?.message || "无法打开图片编辑器，请换一张图片重试。");
    }
    if (!edited) return;
  }

  const {uploadBlob, photoDataUrl} = edited;
  const workName = makeWorkTitle(file.name);
  const startedAt = Date.now();
  const previewSrc = photoDataUrl || URL.createObjectURL(uploadBlob);
  const task = run = {controller:new AbortController(), photo: previewSrc};
  const {signal} = task.controller;
  $("#workingPhoto").src = task.photo;
  startWaitClock(startedAt);
  progress(-1,"薯豆正在准备照片…","照片已编辑完成，即将上传。");
  view("waiting");
  json("/api/status", {signal, timeoutMs: 5000}).then(d => {
    if (task !== run) return;
    if (d?.studio) updateStudioBusy(d.studio);
    if (d?.eta) updateWaitEta(d.eta);
  }).catch(() => {});
  try {
    setWaitPhase("consent", 8);
    const config = await writeConfig();
    if (run !== task) return;
    const needsConsent = config.cloud || config.moderationEnabled;
    if (needsConsent) {
      if (!await confirmCloudUpload(task.photo, config)) return home({cancelPending: true});
    }
    const headers = await writeHeaders("upload", signal, config);
    if (needsConsent) headers["X-Cloud-Consent"] = "seedream-v1";
    setWaitPhase("uploading", 10);
    progress(0,"薯豆正在上传照片…",config.moderationEnabled ? "审核通过后开始重绘，完成后自动保存到本机画夹。" : "生成的作品会自动保存到本机画夹。");
    const job = await uploadBinary("/api/jobs", uploadBlob, headers, signal, pct => {
      if (task !== run) return;
      setWaitPct(10 + Math.round(pct * 0.14));
      $("#stage").textContent = pct < 100 ? `正在上传照片 ${pct}%` : "照片已送达，正在确认任务…";
    });
    if (run !== task) return forget("/api/jobs/" + job.id);
    storage.savePending({id: job.id, name: workName, photoDataUrl, startedAt});
    await pollJob(task, job.id, workName, photoDataUrl, () => { home({cancelPending: true}); upload(file, edited); });
  } catch (error) {
    if (task !== run) return;
    storage.clearPending();
    forget(task.url);
    task.url = null;
    failure(error, () => { home({cancelPending: true}); upload(file, edited); });
  }
}

async function resumePendingIfAny() {
  const pending = storage.getPending();
  if (!pending || run) return;
  const task = run = {controller: new AbortController(), photo: pending.photoDataUrl || "/icon.svg"};
  $("#workingPhoto").src = task.photo;
  startWaitClock(pending.startedAt || Date.now());
  setWaitGif("redrawing");
  setWaitPhase("redrawing", 14);
  progress(1, "薯豆画线稿中…", "正在续接刚才那幅画");
  view("waiting");
  await pollJob(task, pending.id, pending.name, pending.photoDataUrl, () => home({cancelPending: true}));
}

$("#choose").onclick = () => $("#file").click();
$("#file").onchange = e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (file) upload(file);
};
$("#cameraChoose")?.addEventListener("click", () => $("#cameraFile")?.click());
$("#cameraFile")?.addEventListener("change", e => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (file) upload(file);
});
window.addEventListener("dragover", e => {
  e.preventDefault();
  if (!run && !modal.open && e.dataTransfer.types.includes("Files")) $("#drop").hidden = false;
});
window.addEventListener("dragleave", e => { if (!e.relatedTarget) $("#drop").hidden = true; });
window.addEventListener("drop", e => {
  e.preventDefault();
  $("#drop").hidden = true;
  if (!run && !modal.open) upload(e.dataTransfer.files[0]);
});

async function makePNG(svgUrl) {
  const image = new Image();
  image.src = svgUrl;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.getContext("2d").drawImage(image,0,0);
  return URL.createObjectURL(await toBlob(canvas,"image/png"));
}
$("#save").onclick = async () => {
  const work = current;
  dialog("保存作品",'<img alt="完成的画"><a class="download" download="薯豆的涂色游戏.svg">' + htmlIcon("down") + '下载矢量图 SVG</a>');
  const svgLink = $("#content a");
  svgLink.href = work.svg;
  $("#content img").src = work.svg;
  try {
    work.png ??= await makePNG(work.svg);
    if (work !== current) return URL.revokeObjectURL(work.png);
    const png = svgLink.cloneNode(true);
    png.href = work.png;
    png.download = "薯豆的涂色游戏.png";
    png.lastChild.textContent = "保存图片 PNG";
    svgLink.before(png);
    $("#content img").src = work.png;
  } catch { notice("图片导出失败，仍可下载 SVG。"); }
};

// --- Multi-action lively hero mascot ---
const MASCOT_BASE = "/assets/mascot/";
const MASCOT_CLICK_CYCLE = ["shudou-cheer.svg", "shudou-peek.svg", "shudou.svg"];
let mascotClickIdx = -1;
let mascotBound = false;
let mascotBounceTimer = null;

function setHeroMascotPose(fileName, poseClass = "") {
  const img = $(".shudou-mascot-hero");
  if (!img) return;
  const nextSrc = assetUrl(MASCOT_BASE + fileName);
  if (img.getAttribute("src") !== nextSrc) {
    img.setAttribute("src", nextSrc);
  }
  img.classList.remove("is-bounce", "is-camera");
  if (poseClass) {
    void img.offsetWidth;
    img.classList.add(poseClass);
  }
}

function initMascotHero() {
  if (mascotBound) return;
  mascotBound = true;
  const img = $(".shudou-mascot-hero");
  const chooseBtn = $("#choose");
  const cameraBtn = $("#cameraChoose");
  // Preload all 6 poses for instant pose switching.
  for (const name of ["shudou.svg", "shudou-brush.svg", "shudou-camera.svg", "shudou-wait.svg", "shudou-cheer.svg", "shudou-peek.svg"]) {
    const pre = new Image();
    pre.src = assetUrl(MASCOT_BASE + name);
  }
  if (img) {
    const showCamera = () => setHeroMascotPose("shudou-camera.svg", "is-camera");
    const restoreBrush = () => setHeroMascotPose("shudou-brush.svg", "");
    for (const btn of [chooseBtn, cameraBtn]) {
      if (!btn) continue;
      btn.addEventListener("mouseenter", showCamera);
      btn.addEventListener("mouseleave", restoreBrush);
      btn.addEventListener("focus", showCamera);
      btn.addEventListener("blur", restoreBrush);
    }
  }
  if (img) {
    const cyclePose = () => {
      mascotClickIdx = (mascotClickIdx + 1) % MASCOT_CLICK_CYCLE.length;
      setHeroMascotPose(MASCOT_CLICK_CYCLE[mascotClickIdx], "is-bounce");
      clearTimeout(mascotBounceTimer);
      mascotBounceTimer = setTimeout(() => {
        img.classList.remove("is-bounce");
      }, 520);
    };
    img.addEventListener("click", cyclePose);
    img.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        cyclePose();
      }
    });
  }
}

// --- Tailscale-only Wait Progress Simulator (zero API / backend calls) ---
let waitDemoTimer = null;
let waitDemoState = {playing: false, speed: 1, pct: 0, elapsedSec: 0, mode: "queued"};

function cleanupWaitDemo() {
  if (waitDemoTimer) {
    clearInterval(waitDemoTimer);
    waitDemoTimer = null;
  }
  waitDemoState.playing = false;
  document.getElementById("waitDemoPanel")?.remove();
}

function applyWaitDemoVisual(mode, pct) {
  const splitPct = computeSplitPct(waitEta);
  waitDemoState.mode = mode;
  waitDemoState.pct = Math.max(0, Math.min(100, Math.round(pct)));
  const slider = $("#waitDemoSlider");
  const pctLabel = $("#waitDemoSliderPct");
  if (slider) slider.value = String(waitDemoState.pct);
  if (pctLabel) pctLabel.textContent = waitDemoState.pct + "%";
  const panel = document.getElementById("waitDemoPanel");
  if (panel) {
    for (const btn of panel.querySelectorAll("[data-demo-state]")) {
      btn.classList.toggle("is-active", btn.dataset.demoState === mode);
    }
  }

  $("#waitTelemetry").hidden = false;
  const zone = $(".bean-progress-zone");
  if (zone) zone.style.setProperty("--split", splitPct + "%");
  updateWaitEta(waitEta);

  if (mode === "error") {
    $("#waitTimer").textContent = "已用时 " + fmtDuration(waitDemoState.elapsedSec || 18);
    progress(-1, "薯豆这次没画好", "模拟异常：连接中断，请点击「再试一次」恢复。");
    $(".develop .scanbar").hidden = true;
    setBeanLabel($("#cancel"), "返回首页");
    const tryBtn = $("#tryAgain");
    if (tryBtn) {
      if (!tryBtn.dataset.bean) {
        tryBtn.dataset.bean = "retry";
        mountBeanButtons(tryBtn);
      }
      tryBtn.hidden = false;
      tryBtn.onclick = () => {
        waitDemoState.elapsedSec = 0;
        applyWaitDemoVisual("redrawing", 14);
      };
    }
    $("#waitBusy").textContent = "模拟状态：生图失败重试";
    return;
  }

  if (mode === "queued") {
    setWaitGif("redrawing");
    progress(0, "薯豆画线稿中…", "正在准备画笔");
    forceWaitPct(waitDemoState.pct);
    $("#waitBusy").textContent = "画室当前空闲，马上开画";
  } else if (mode === "busy") {
    setWaitGif("redrawing");
    progress(0, "薯豆画线稿中…", "前面还有 3 幅在排队");
    forceWaitPct(waitDemoState.pct);
    $("#waitBusy").textContent = "当前 2 人在画 · 排队 3 人";
  } else if (mode === "vectorizing" || waitDemoState.pct >= splitPct) {
    setWaitGif("vectorizing");
    progress(2, waitDemoState.pct >= 100 ? "画作已准备就绪！" : "薯豆切色块中…", waitDemoState.pct >= 100 ? "即将进入涂色画布（模拟预览）" : `预计约 ${Math.round(waitEta.vectorizeSec)} 秒`);
    forceWaitPct(waitDemoState.pct);
    $("#waitBusy").textContent = "当前 1 人正在生成中";
  } else {
    setWaitGif("redrawing");
    progress(1, "薯豆画线稿中…", `预计约 ${Math.round(waitEta.redrawSec)} 秒`);
    forceWaitPct(waitDemoState.pct);
    $("#waitBusy").textContent = "当前 1 人正在生成中";
  }
  $("#waitTimer").textContent = "已用时 " + fmtDuration(waitDemoState.elapsedSec);
}

function openWaitProgressDemo() {
  if (latestConfig?.modelSwitchAllowed !== true) return;
  cleanupWaitDemo();
  stopWaitClock(false);
  waitDemoState = {playing: true, speed: 1, pct: 0, elapsedSec: 0, mode: "queued"};
  waitState = {startedAt: Date.now(), phase: "queued", phaseAt: Date.now(), pct: 0, splitPct: computeSplitPct(waitEta)};
  $("#workingPhoto").src = assetUrl("/samples/p06.jpg");
  view("waiting");

  const panel = document.createElement("div");
  panel.id = "waitDemoPanel";
  panel.setAttribute("role", "region");
  panel.setAttribute("aria-label", "模拟进度条控制台");
  panel.innerHTML = `
    <div class="wdp-head">
      <span class="wdp-title">进度预览控制台（纯本地模拟）</span>
      <div class="wdp-head-actions">
        <button type="button" class="wdp-btn is-primary" id="waitDemoPlayBtn">暂停</button>
        <button type="button" class="wdp-btn" id="waitDemoSpeedBtn">1×</button>
        <button type="button" class="wdp-btn is-exit" id="waitDemoExitBtn">退出模拟</button>
      </div>
    </div>
    <div class="wdp-slider-row">
      <input type="range" id="waitDemoSlider" min="0" max="100" value="0" aria-label="模拟进度滑杆">
      <span class="wdp-pct" id="waitDemoSliderPct">0%</span>
    </div>
    <div class="wdp-states">
      <button type="button" class="wdp-btn" data-demo-state="queued">排队</button>
      <button type="button" class="wdp-btn" data-demo-state="redrawing">阶段1画线稿</button>
      <button type="button" class="wdp-btn" data-demo-state="vectorizing">阶段2切色块</button>
      <button type="button" class="wdp-btn" data-demo-state="busy">拥堵排队</button>
      <button type="button" class="wdp-btn" data-demo-state="error">失败重试</button>
    </div>`;
  document.body.append(panel);

  const playBtn = $("#waitDemoPlayBtn");
  const speedBtn = $("#waitDemoSpeedBtn");
  const exitBtn = $("#waitDemoExitBtn");
  const slider = $("#waitDemoSlider");

  const syncPlayBtn = () => {
    if (playBtn) playBtn.textContent = waitDemoState.playing ? "暂停" : "播放";
  };

  playBtn.onclick = () => {
    if (waitDemoState.mode === "error" || waitDemoState.pct >= 100) {
      waitDemoState.pct = 0;
      waitDemoState.elapsedSec = 0;
      waitDemoState.mode = "queued";
    }
    waitDemoState.playing = !waitDemoState.playing;
    syncPlayBtn();
  };

  const speeds = [1, 2, 4];
  speedBtn.onclick = () => {
    const idx = speeds.indexOf(waitDemoState.speed);
    waitDemoState.speed = speeds[(idx + 1) % speeds.length];
    speedBtn.textContent = `${waitDemoState.speed}×`;
  };

  exitBtn.onclick = () => {
    cleanupWaitDemo();
    home();
  };

  slider.oninput = () => {
    waitDemoState.playing = false;
    syncPlayBtn();
    const val = Number(slider.value) || 0;
    const splitPct = computeSplitPct(waitEta);
    const nextMode = val < 10 ? "queued" : (val < splitPct ? "redrawing" : "vectorizing");
    applyWaitDemoVisual(nextMode, val);
  };

  for (const btn of panel.querySelectorAll("[data-demo-state]")) {
    btn.onclick = () => {
      const state = btn.dataset.demoState;
      const splitPct = computeSplitPct(waitEta);
      waitDemoState.playing = false;
      syncPlayBtn();
      if (state === "queued") applyWaitDemoVisual("queued", 6);
      else if (state === "busy") applyWaitDemoVisual("busy", 4);
      else if (state === "redrawing") applyWaitDemoVisual("redrawing", Math.max(18, Math.round(splitPct * 0.55)));
      else if (state === "vectorizing") applyWaitDemoVisual("vectorizing", Math.min(92, splitPct + 12));
      else if (state === "error") applyWaitDemoVisual("error", waitDemoState.pct || 42);
    };
  }

  applyWaitDemoVisual("queued", 0);
  syncPlayBtn();

  waitDemoTimer = setInterval(() => {
    if (!waitDemoState.playing || activeView !== "waiting") return;
    const stepPct = 1.6 * waitDemoState.speed;
    waitDemoState.elapsedSec += 0.3 * waitDemoState.speed;
    const nextPct = Math.min(100, waitDemoState.pct + stepPct);
    const splitPct = computeSplitPct(waitEta);
    const nextMode = nextPct < 10 ? "queued" : (nextPct < splitPct ? "redrawing" : "vectorizing");
    applyWaitDemoVisual(nextMode, nextPct);
    if (nextPct >= 100) {
      waitDemoState.playing = false;
      syncPlayBtn();
    }
  }, 240);
}

// Prevent iOS Safari / WeChat WebView double-tap & whole-page pinch zoom without breaking button clicks or #board PointerEvents pinch-zoom.
function installNoZoomGuards() {
  document.addEventListener("dblclick", e => {
    if (e.target?.closest?.("input, textarea")) return;
    e.preventDefault();
  });
  for (const type of ["gesturestart", "gesturechange", "gestureend"]) {
    document.addEventListener(type, e => {
      e.preventDefault();
    }, {passive: false});
  }
}

function reportStudioEvent(event, kind, levelId) {
  try {
    fetch("/api/event", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({event, kind, levelId}),
      keepalive: true,
    }).catch(() => {});
  } catch {}
}

async function renderStudioStats() {
  const sec = $("#studioStats");
  if (!sec) return;
  try {
    const res = await fetch("/api/stats", {cache: "no-store"});
    if (!res.ok) return;
    const d = await res.json();
    if (!d || !d.ok) return;
    const setText = (sel, txt) => {
      const el = $(sel);
      if (el) el.textContent = txt;
    };
    setText("#statVisitors", String(d.uniqueVisitors ?? 0));
    setText("#statVisitsSub", `累计访问 ${d.totalVisits ?? 0} 次`);
    setText("#statPlays", String(d.totalPlays ?? 0));
    setText("#statFinishes", String(d.totalFinishes ?? 0));
    setText("#statUploads", String(d.totalUploads ?? 0));
    setText("#statShared", String(d.sharedWorks ?? 0));
    const t = d.today || {};
    setText(
      "#statToday",
      `今日访客 ${t.uniqueVisitors ?? 0} · 今日游玩 ${t.plays ?? 0} · 今日创作 ${t.uploads ?? 0}`,
    );
  } catch {}
}

// Initialize bean UI, multi-action mascot, local & shared galleries, hero carousel, tool prefs, check app version, and resume any interrupted upload job on startup.
installNoZoomGuards();
injectV4Styles();
mountBeanButtons(document);
updatePlayToolLabels();
applyToolPrefs();
for (const sel of ["#see", "#bolt"]) {
  const el = $(sel);
  if (el) syncBeanState(el, el.getAttribute("aria-pressed") === "true");
}
initMascotHero();
initHeroCarousel();
renderMyWorks().then(() => resumePendingIfAny());
renderSharedWorks();
renderStudioStats();
checkForAppUpdate({force: true});
configReady.then(cfg => {
  if (cfg?.modelSwitchAllowed === true && new URLSearchParams(location.search).get("demo") === "wait") {
    openWaitProgressDemo();
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") checkForAppUpdate();
});
