/**
 * 《薯豆的涂色游戏》— v6 真实海报教学关新手引导（零外部依赖 ES 模块）
 * 导出：
 * - ONBOARDING_STORAGE_KEY = 'shudou_onboarding_v1'
 * - runOnboarding({ force = false, onStepChange = null, onOpenTutorialLevel = null, onUnlockEasterEgg = null } = {})
 * - hasSeenOnboarding()
 * - resetOnboarding()
 *
 * 特性：
 * - 去掉套皮弹窗假海报，直接在真实 #play 涂色界面上分步引导
 *   （同时适配普通画作和真实海报教学关 document.body.dataset.tutorialLevel === "1"）。
 * - 多动作放大薯豆（118px 独立大立绘 + 动态姿势切换）：
 *   * Step 1（#paletteWrap）：/assets/mascot/shudou-peek.svg（好奇摇摆）
 *   * Step 2（#board）：/assets/mascot/shudou-brush.svg（举画笔指画布）；
 *     实时监听 #board #fills .painted 增长，涂满后切为 shudou-cheer.svg 蹦跳欢呼并在 0.9s 后推进。
 *   * Step 3–6（#undo / #bolt / #hint / #see）：交替使用 shudou-peek / shudou-cheer / shudou-brush。
 * - 统一扁平绘本风气泡：暖棕描边 #796352，干净无重投影，与 v6 扁平豆豆按钮风格一致。
 * - 内置隐藏彩蛋：连续点击气泡大号薯豆 3 次（第 1、2 次抖动提示痒痒），
 *   或在真实海报教学关点击画布小蜜蜂 #posterEasterBee，立即弹出欢呼彩蛋条、
 *   清理引导并调用 onUnlockEasterEgg()。
 */

export const ONBOARDING_STORAGE_KEY = 'shudou_onboarding_v1';
const STYLE_ID = 'shudou-onboarding-style';
const EGG_TOAST_ID = 'shudou-ob-egg-toast';

const MASCOT_PEEK_SRC = '/assets/mascot/shudou-peek.svg';
const MASCOT_BRUSH_SRC = '/assets/mascot/shudou-brush.svg';
const MASCOT_CHEER_SRC = '/assets/mascot/shudou-cheer.svg';

const BOARD_ADVANCE_MS = 900;
const CLICK_ADVANCE_MS = 120;
const EGG_TOAST_MS = 4200;

const PRESET_STEPS = [
  {
    id: 'palette',
    selector: '#paletteWrap',
    title: '先选一个颜色编号',
    text: '底部数字色卡对应画布上的相同数字。',
    mascot: MASCOT_PEEK_SRC,
    anim: 'peek',
    pad: 8,
    radius: 18,
  },
  {
    id: 'board',
    selector: '#board',
    title: '点同号色块填色',
    text: '轻点画布上带斜纹的同号区域，亲手涂上第一块颜色吧！双指可放大看细节。',
    tutorialTitle: '这一瓣留给你！',
    tutorialText: '这一瓣留给你！点画布上标着 1 的白色花瓣涂满它～',
    mascot: MASCOT_BRUSH_SRC,
    anim: 'bob',
    pad: 6,
    radius: 16,
  },
  {
    id: 'undo',
    selector: '#undo',
    title: '点错了可以撤销',
    text: '涂错或后悔时，点一下就能退回上一步。',
    mascot: MASCOT_PEEK_SRC,
    anim: 'peek',
    pad: 8,
    radius: 999,
  },
  {
    id: 'bolt',
    selector: '#bolt',
    title: '同色全涂（可在设置开关）',
    text: '打开后点一次色卡或色块，就能一口气涂满这个颜色的全部区域！',
    mascot: MASCOT_CHEER_SRC,
    anim: 'cheer',
    pad: 8,
    radius: 999,
  },
  {
    id: 'hint',
    selector: '#hint',
    title: '定位色块（可在设置开关）',
    text: '找不到剩下哪一小块没涂？点它立刻帮你飞过去闪光定位！',
    mascot: MASCOT_BRUSH_SRC,
    anim: 'bob',
    pad: 8,
    radius: 999,
  },
  {
    id: 'see',
    selector: '#see',
    title: '多层对比器',
    text: '点「对照」拖动上/中/下土豆手柄即可顺滑对比！自己的照片和示例支持四层三线（①原图 → ②AI重绘 → ③SVG结果 → ④当前绘制）；公网看他人公开作品支持三层两线（①AI重绘 → ②SVG结果 → ③当前绘制），保护原图隐私。',
    mascot: MASCOT_CHEER_SRC,
    anim: 'cheer',
    pad: 8,
    radius: 999,
  },
];

let activeCleanup = null;

export function hasSeenOnboarding() {
  try {
    return window.localStorage.getItem(ONBOARDING_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

export function resetOnboarding() {
  try {
    window.localStorage.removeItem(ONBOARDING_STORAGE_KEY);
  } catch {
    // ignore storage errors in private mode
  }
}

function markSeen() {
  try {
    window.localStorage.setItem(ONBOARDING_STORAGE_KEY, '1');
  } catch {
    // ignore storage errors in private mode
  }
}

function isTutorialLevel() {
  return Boolean(document.body && document.body.dataset && document.body.dataset.tutorialLevel === '1');
}

function injectStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = STYLE_ID;
  style.textContent = `
@keyframes shudou-ob-pop {
  0% { opacity: 0; transform: scale(0.94) translateY(8px); }
  100% { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes shudou-ob-bob {
  0%, 100% { transform: translateY(0) rotate(-2deg); }
  50% { transform: translateY(-6px) rotate(1.5deg); }
}
@keyframes shudou-ob-peek-sway {
  0%, 100% { transform: rotate(-5deg) translateY(0); }
  50% { transform: rotate(5deg) translateY(-4px); }
}
@keyframes shudou-ob-cheer-hop {
  0%, 100% { transform: translateY(0) scale(1); }
  40% { transform: translateY(-10px) scale(1.04) rotate(-2deg); }
  70% { transform: translateY(-3px) scale(1.01) rotate(2deg); }
}
@keyframes shudou-ob-tickle {
  0% { transform: rotate(0deg) scale(1); }
  20% { transform: rotate(-10deg) scale(1.06); }
  45% { transform: rotate(9deg) scale(1.04); }
  70% { transform: rotate(-6deg) scale(1.02); }
  100% { transform: rotate(0deg) scale(1); }
}
@keyframes shudou-ob-celebrate {
  0% { transform: scale(1); }
  35% { transform: scale(1.025); }
  100% { transform: scale(1); }
}
.shudou-ob-root {
  --ob-paper: var(--paper, #fef9f3);
  --ob-card: var(--card, #fffcf5);
  --ob-ink: #523e31;
  --ob-muted: #7f6a5a;
  --ob-outline: #796352;
  --ob-accent: #ff7867;
  --ob-accent-deep: #b84f44;
  --ob-potato: #fbe3bb;
  --ob-bean: #cfe8b8;
  --ob-bean-deep: #9fd08a;
  position: fixed;
  inset: 0;
  z-index: 99990;
  pointer-events: none;
  font-family: var(--font-cloud, "Yuanti SC", "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif);
}
.shudou-ob-root * {
  box-sizing: border-box;
}
.shudou-ob-svg {
  position: fixed;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  display: block;
}
.shudou-ob-blocker {
  position: fixed;
  pointer-events: auto;
  background: transparent;
  touch-action: none;
}
.shudou-ob-ring {
  position: fixed;
  pointer-events: none;
  border: 2.5px solid #fbe3bb;
  box-shadow: 0 0 0 3px #ff7867;
  transition: left 0.22s ease-out, top 0.22s ease-out, width 0.22s ease-out, height 0.22s ease-out, border-radius 0.22s ease-out;
}
.shudou-ob-bubble {
  position: fixed;
  pointer-events: auto;
  width: min(344px, calc(100vw - 24px));
  background: #fffcf5;
  color: var(--ob-ink);
  border: 2.5px solid var(--ob-outline);
  border-radius: 22px;
  padding: 15px 15px 13px;
  box-shadow: none;
  transition: left 0.22s ease-out, top 0.22s ease-out, border-color 0.2s ease, background 0.2s ease;
  z-index: 2;
  overflow: visible;
}
.shudou-ob-bubble.is-celebrate {
  border-color: #d96959;
  background: #fff8f2;
  animation: shudou-ob-celebrate 0.42s ease;
}
.shudou-ob-mascot-big {
  position: absolute;
  top: -86px;
  right: -2px;
  width: 118px;
  height: 118px;
  object-fit: contain;
  pointer-events: auto;
  cursor: pointer;
  user-select: none;
  -webkit-user-select: none;
  -webkit-tap-highlight-color: transparent;
  transform-origin: 55% 88%;
  z-index: 3;
}
.shudou-ob-mascot-big.anim-bob {
  animation: shudou-ob-bob 2.8s ease-in-out infinite;
}
.shudou-ob-mascot-big.anim-peek {
  animation: shudou-ob-peek-sway 2.6s ease-in-out infinite;
}
.shudou-ob-mascot-big.anim-cheer {
  animation: shudou-ob-cheer-hop 1.1s ease-in-out infinite;
}
.shudou-ob-mascot-big.anim-tickle {
  animation: shudou-ob-tickle 0.46s ease-in-out 1;
}
.shudou-ob-arrow {
  position: absolute;
  width: 14px;
  height: 14px;
  background: #fffcf5;
  border: 2.5px solid var(--ob-outline);
  transform: rotate(45deg);
  pointer-events: none;
}
.shudou-ob-bubble.is-celebrate .shudou-ob-arrow {
  background: #fff8f2;
  border-color: #d96959;
}
.shudou-ob-arrow.is-top {
  top: -9px;
  border-right: none;
  border-bottom: none;
}
.shudou-ob-arrow.is-bottom {
  bottom: -9px;
  border-left: none;
  border-top: none;
}
.shudou-ob-head {
  padding-right: 102px;
  min-height: 44px;
}
.shudou-ob-meta {
  min-width: 0;
}
.shudou-ob-step {
  display: inline-block;
  font-size: 11.5px;
  font-weight: 800;
  color: var(--ob-accent-deep);
  background: var(--ob-potato);
  border: 1.5px solid #d7b78a;
  padding: 1px 9px;
  border-radius: 999px;
  margin-bottom: 5px;
  font-variant-numeric: tabular-nums;
}
.shudou-ob-title {
  margin: 0;
  font-size: 16px;
  font-weight: 850;
  line-height: 1.3;
  color: var(--ob-ink);
}
.shudou-ob-text {
  margin: 8px 0 12px;
  font-size: 13.5px;
  line-height: 1.56;
  color: #675243;
}
.shudou-ob-live-tip {
  display: none;
  align-items: center;
  gap: 6px;
  margin: -2px 0 11px;
  padding: 6px 10px;
  border-radius: 12px;
  background: #fff1eb;
  border: 1.5px solid #e69d8e;
  color: #9e3f34;
  font-size: 12.5px;
  font-weight: 800;
}
.shudou-ob-live-tip.is-visible {
  display: flex;
  animation: shudou-ob-pop 0.22s ease both;
}
.shudou-ob-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
.shudou-ob-actions-left {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.shudou-ob-skip {
  height: 36px;
  padding: 0 11px;
  border: 1.5px solid transparent;
  border-radius: 999px;
  background: transparent;
  color: var(--ob-muted);
  font-size: 13px;
  font-weight: 700;
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease, transform 0.12s ease;
}
.shudou-ob-skip:hover {
  background: #f5ebdc;
  color: var(--ob-ink);
}
.shudou-ob-skip:active {
  transform: scale(0.95);
}
.shudou-ob-tutorial-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 32px;
  padding: 0 12px;
  border: 2px solid var(--ob-outline);
  border-radius: 999px;
  background: #e9f5da;
  color: #3f5732;
  font-size: 12px;
  font-weight: 800;
  cursor: pointer;
  transition: transform 0.12s ease, background 0.16s ease;
}
.shudou-ob-tutorial-btn:hover {
  background: #dcf0c5;
}
.shudou-ob-tutorial-btn:active {
  transform: scale(0.95);
}
.shudou-ob-next {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 38px;
  min-width: 92px;
  padding: 0 18px;
  border: 2px solid var(--ob-outline);
  border-radius: 999px;
  background: var(--ob-potato);
  color: var(--ob-ink);
  font-size: 13.5px;
  font-weight: 850;
  cursor: pointer;
  transition: transform 0.12s ease, background 0.16s ease;
}
.shudou-ob-next:hover {
  background: #f8d8a5;
}
.shudou-ob-next.is-start {
  background: var(--ob-bean-deep);
  color: #2f4725;
}
.shudou-ob-next.is-start:hover {
  background: #8ec578;
}
.shudou-ob-next:active {
  transform: scale(0.95);
}

/* ====== 隐藏彩蛋欢呼条 ====== */
.shudou-ob-egg-toast {
  position: fixed;
  left: 50%;
  top: 20px;
  transform: translateX(-50%);
  z-index: 99995;
  display: flex;
  align-items: center;
  gap: 10px;
  width: min(380px, calc(100vw - 24px));
  padding: 10px 14px 10px 10px;
  border: 2.5px solid #796352;
  border-radius: 20px;
  background: #fff9ec;
  color: #523e31;
  font-family: var(--font-cloud, "Yuanti SC", "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif);
  font-size: 13.5px;
  font-weight: 800;
  line-height: 1.45;
  cursor: pointer;
  animation: shudou-ob-pop 0.28s ease both;
}
.shudou-ob-egg-toast img {
  flex: none;
  width: 64px;
  height: 64px;
  object-fit: contain;
  animation: shudou-ob-cheer-hop 1.1s ease-in-out infinite;
}

@media (max-width: 420px) {
  .shudou-ob-bubble {
    width: calc(100vw - 20px);
    padding: 14px 13px 12px;
  }
  .shudou-ob-mascot-big {
    width: 112px;
    height: 112px;
    top: -80px;
    right: -4px;
  }
  .shudou-ob-head {
    padding-right: 96px;
  }
}
`;
  document.head.appendChild(style);
}

function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

function getViewport() {
  const vv = window.visualViewport;
  if (vv) {
    return {
      width: Math.max(240, vv.width),
      height: Math.max(240, vv.height),
      offsetLeft: vv.offsetLeft || 0,
      offsetTop: vv.offsetTop || 0,
    };
  }
  return {
    width: Math.max(240, window.innerWidth || document.documentElement.clientWidth || 390),
    height: Math.max(240, window.innerHeight || document.documentElement.clientHeight || 844),
    offsetLeft: 0,
    offsetTop: 0,
  };
}

function isTargetVisible(el) {
  if (!el || !el.isConnected) return false;
  let cur = el;
  while (cur && cur.nodeType === 1) {
    if (cur.hasAttribute('hidden')) return false;
    const cs = window.getComputedStyle(cur);
    if (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0') {
      return false;
    }
    cur = cur.parentElement;
  }
  const rect = el.getBoundingClientRect();
  return rect.width > 2 && rect.height > 2;
}

function buildRoundedRectPath(x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  const right = x + w;
  const bottom = y + h;
  return [
    `M${x + radius},${y}`,
    `H${right - radius}`,
    `Q${right},${y} ${right},${y + radius}`,
    `V${bottom - radius}`,
    `Q${right},${bottom} ${right - radius},${bottom}`,
    `H${x + radius}`,
    `Q${x},${bottom} ${x},${bottom - radius}`,
    `V${y + radius}`,
    `Q${x},${y} ${x + radius},${y}`,
    'Z',
  ].join(' ');
}

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function getPaintedCount() {
  return document.querySelectorAll('#board #fills .painted').length;
}

function setMascotPose(imgEl, src, animClass, altText) {
  if (imgEl.getAttribute('src') !== src) {
    imgEl.src = src;
  }
  if (altText) {
    imgEl.alt = altText;
  }
  imgEl.style.display = '';
  imgEl.classList.remove('anim-bob', 'anim-peek', 'anim-cheer', 'anim-tickle');
  if (animClass) {
    void imgEl.offsetWidth;
    imgEl.classList.add(animClass);
  }
}

function showEasterEggToast() {
  const prev = document.getElementById(EGG_TOAST_ID);
  if (prev) prev.remove();

  const toast = makeEl('div', 'shudou-ob-egg-toast');
  toast.id = EGG_TOAST_ID;
  toast.setAttribute('role', 'status');
  toast.setAttribute('aria-live', 'polite');

  const img = document.createElement('img');
  img.src = MASCOT_CHEER_SRC;
  img.alt = '欢呼的薯豆';
  img.draggable = false;
  img.addEventListener('error', () => {
    img.style.display = 'none';
  });

  const msg = makeEl('span', '', '🎉 发现薯豆隐藏彩蛋！已解锁完整空白版《薯豆草地海报》涂色关！');
  toast.append(img, msg);
  document.body.appendChild(toast);

  let timer = window.setTimeout(() => {
    toast.remove();
  }, EGG_TOAST_MS);

  toast.addEventListener('click', () => {
    clearTimeout(timer);
    timer = 0;
    toast.remove();
  });
}

/**
 * 启动薯豆 v6 真实海报教学关新手引导
 * @param {Object} [options]
 * @param {boolean} [options.force=false] - 是否忽略已读标记强制重播
 * @param {Function|null} [options.onStepChange=null] - 步骤切换回调
 * @param {Function|null} [options.onOpenTutorialLevel=null] - 点击「进海报教学关」回调
 * @param {Function|null} [options.onUnlockEasterEgg=null] - 触发隐藏彩蛋回调
 * @returns {Promise<{completed: boolean, skipped: boolean, alreadySeen: boolean, shownSteps: number, easterEggUnlocked?: boolean}>}
 */
export function runOnboarding({
  force = false,
  onStepChange = null,
  onOpenTutorialLevel = null,
  onUnlockEasterEgg = null,
} = {}) {
  if (!force && hasSeenOnboarding()) {
    return Promise.resolve({
      completed: false,
      skipped: false,
      alreadySeen: true,
      shownSteps: 0,
    });
  }

  // 若已有未结束的引导层，先彻底清理防重叠死锁
  if (typeof activeCleanup === 'function') {
    activeCleanup({ silent: true });
    activeCleanup = null;
  }

  injectStyles();

  // 收集当前可见的真实局内指引步骤
  const activeSteps = [];
  for (const step of PRESET_STEPS) {
    const el = document.querySelector(step.selector);
    if (isTargetVisible(el)) {
      activeSteps.push({ ...step, el });
    }
  }

  const totalSteps = activeSteps.length;
  if (totalSteps === 0) {
    markSeen();
    return Promise.resolve({
      completed: true,
      skipped: false,
      alreadySeen: false,
      shownSteps: 0,
    });
  }

  return new Promise((resolve) => {
    let index = 0;
    let settled = false;
    let rafId = 0;
    let advanceTimer = 0;
    let tickleTimer = 0;
    let boardObserver = null;
    let boardBasePainted = 0;
    let boardPaintedDone = false;
    let mascotTapCount = 0;
    let currentMascotSrc = MASCOT_PEEK_SRC;
    let currentMascotAnim = 'anim-peek';

    // 根容器
    const root = makeEl('div', 'shudou-ob-root');
    root.setAttribute('role', 'dialog');
    root.setAttribute('aria-modal', 'true');
    root.setAttribute('aria-label', '薯豆新手引导');

    // SVG evenodd 挖空蒙版
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('class', 'shudou-ob-svg');
    svg.setAttribute('aria-hidden', 'true');
    const maskPath = document.createElementNS(SVG_NS, 'path');
    maskPath.setAttribute('fill', 'rgba(54, 42, 34, 0.48)');
    maskPath.setAttribute('fill-rule', 'evenodd');
    svg.appendChild(maskPath);

    const bTop = makeEl('div', 'shudou-ob-blocker');
    const bBottom = makeEl('div', 'shudou-ob-blocker');
    const bLeft = makeEl('div', 'shudou-ob-blocker');
    const bRight = makeEl('div', 'shudou-ob-blocker');
    const ring = makeEl('div', 'shudou-ob-ring');

    // 引导气泡
    const bubble = makeEl('div', 'shudou-ob-bubble');
    const arrow = makeEl('span', 'shudou-ob-arrow');

    const mascotBig = makeEl('img', 'shudou-ob-mascot-big');
    mascotBig.src = MASCOT_PEEK_SRC;
    mascotBig.alt = '薯豆小伙伴';
    mascotBig.draggable = false;
    mascotBig.setAttribute('role', 'button');
    mascotBig.setAttribute('tabindex', '0');
    mascotBig.setAttribute('aria-label', '点一点薯豆');
    mascotBig.addEventListener('error', () => {
      mascotBig.style.display = 'none';
    });

    const head = makeEl('div', 'shudou-ob-head');
    const meta = makeEl('div', 'shudou-ob-meta');
    const stepBadge = makeEl('span', 'shudou-ob-step');
    const titleEl = makeEl('h3', 'shudou-ob-title');
    meta.append(stepBadge, titleEl);
    head.appendChild(meta);

    const textEl = makeEl('p', 'shudou-ob-text');
    const liveTip = makeEl('div', 'shudou-ob-live-tip');

    const actions = makeEl('div', 'shudou-ob-actions');
    const actionsLeft = makeEl('div', 'shudou-ob-actions-left');
    const skipBtn = makeEl('button', 'shudou-ob-skip', '跳过');
    skipBtn.type = 'button';

    const tutorialBtn = makeEl('button', 'shudou-ob-tutorial-btn', '进海报教学关');
    tutorialBtn.type = 'button';
    tutorialBtn.hidden = true;

    actionsLeft.append(skipBtn, tutorialBtn);

    const nextBtn = makeEl('button', 'shudou-ob-next', '下一步');
    nextBtn.type = 'button';
    actions.append(actionsLeft, nextBtn);

    bubble.append(arrow, mascotBig, head, textEl, liveTip, actions);
    root.append(svg, bTop, bBottom, bLeft, bRight, ring, bubble);
    document.body.appendChild(root);

    function emitStepChange(payload) {
      if (typeof onStepChange !== 'function') return;
      try {
        onStepChange(payload);
      } catch {
        // ignore user callback errors
      }
    }

    function clearAdvanceTimer() {
      if (advanceTimer) {
        clearTimeout(advanceTimer);
        advanceTimer = 0;
      }
    }

    function clearTickleTimer() {
      if (tickleTimer) {
        clearTimeout(tickleTimer);
        tickleTimer = 0;
      }
    }

    function disconnectBoardObserver() {
      if (boardObserver) {
        boardObserver.disconnect();
        boardObserver = null;
      }
    }

    function triggerEasterEgg() {
      if (settled) return;
      showEasterEggToast();
      complete(true, false, false, true);
      if (typeof onUnlockEasterEgg === 'function') {
        try {
          onUnlockEasterEgg();
        } catch {
          // ignore user callback errors
        }
      }
    }

    function handleMascotTap(ev) {
      if (ev) {
        ev.preventDefault();
        ev.stopPropagation();
      }
      if (settled) return;
      mascotTapCount += 1;
      if (mascotTapCount >= 3) {
        triggerEasterEgg();
        return;
      }
      setMascotPose(mascotBig, currentMascotSrc, 'anim-tickle', '被痒到的薯豆');
      liveTip.textContent = '哎呀痒痒的～再点头顶小土豆试试？';
      liveTip.classList.add('is-visible');
      scheduleLayout();

      clearTickleTimer();
      tickleTimer = window.setTimeout(() => {
        tickleTimer = 0;
        if (!settled) {
          setMascotPose(mascotBig, currentMascotSrc, currentMascotAnim);
        }
      }, 480);
    }

    function currentHoleRect(step) {
      const vp = getViewport();
      const r = step.el.getBoundingClientRect();
      const pad = step.pad || 8;
      const left = clamp(r.left - pad, 4, vp.width - 12);
      const top = clamp(r.top - pad, 4, vp.height - 12);
      const right = clamp(r.right + pad, left + 8, vp.width - 4);
      const bottom = clamp(r.bottom + pad, top + 8, vp.height - 4);
      return {
        left,
        top,
        right,
        bottom,
        width: right - left,
        height: bottom - top,
        radius: Math.min(step.radius || 14, (right - left) / 2, (bottom - top) / 2),
        vp,
      };
    }

    function updateLayout() {
      if (settled) return;
      const step = activeSteps[index];
      if (!step || !isTargetVisible(step.el)) {
        nextStep();
        return;
      }

      const hole = currentHoleRect(step);
      const { vp } = hole;

      // 更新 SVG evenodd 挖空路径
      svg.setAttribute('viewBox', `0 0 ${vp.width} ${vp.height}`);
      const outer = `M0,0 H${vp.width} V${vp.height} H0 Z`;
      const inner = buildRoundedRectPath(hole.left, hole.top, hole.width, hole.height, hole.radius);
      maskPath.setAttribute('d', `${outer} ${inner}`);

      // 更新 4 块防误触遮挡区域
      bTop.style.left = '0px';
      bTop.style.top = '0px';
      bTop.style.width = `${vp.width}px`;
      bTop.style.height = `${Math.max(0, hole.top)}px`;

      bBottom.style.left = '0px';
      bBottom.style.top = `${hole.bottom}px`;
      bBottom.style.width = `${vp.width}px`;
      bBottom.style.height = `${Math.max(0, vp.height - hole.bottom)}px`;

      bLeft.style.left = '0px';
      bLeft.style.top = `${hole.top}px`;
      bLeft.style.width = `${Math.max(0, hole.left)}px`;
      bLeft.style.height = `${Math.max(0, hole.height)}px`;

      bRight.style.left = `${hole.right}px`;
      bRight.style.top = `${hole.top}px`;
      bRight.style.width = `${Math.max(0, vp.width - hole.right)}px`;
      bRight.style.height = `${Math.max(0, hole.height)}px`;

      ring.style.left = `${hole.left}px`;
      ring.style.top = `${hole.top}px`;
      ring.style.width = `${hole.width}px`;
      ring.style.height = `${hole.height}px`;
      ring.style.borderRadius = `${hole.radius}px`;

      // 定位引导气泡，为右上角 118px 独立大立绘薯豆预留顶部安全空间
      const bRect = bubble.getBoundingClientRect();
      const bw = bRect.width || Math.min(344, vp.width - 24);
      const bh = bRect.height || 170;
      const gap = 14;
      const margin = 12;
      const mascotHeadroom = 86;

      const targetCenterX = hole.left + hole.width / 2;
      let bubbleLeft = clamp(targetCenterX - bw / 2, margin, Math.max(margin, vp.width - bw - margin));

      const spaceBelow = vp.height - hole.bottom - gap - margin;
      const spaceAbove = hole.top - gap - margin;

      let bubbleTop;
      arrow.style.display = 'block';
      arrow.classList.remove('is-top', 'is-bottom');

      if (step.id === 'board') {
        arrow.style.display = 'none';
        if (vp.width >= 900) {
          bubbleLeft = Math.max(margin, 18);
          bubbleTop = clamp(hole.bottom - bh - 18, mascotHeadroom, Math.max(mascotHeadroom, vp.height - bh - margin));
        } else {
          bubbleLeft = clamp((vp.width - bw) / 2, margin, Math.max(margin, vp.width - bw - margin));
          bubbleTop = clamp(hole.bottom - bh - 10, mascotHeadroom, Math.max(mascotHeadroom, vp.height - bh - margin));
        }
      } else if (spaceBelow >= bh && hole.bottom + gap >= mascotHeadroom) {
        bubbleTop = hole.bottom + gap;
        arrow.classList.add('is-top');
      } else if (spaceAbove >= bh + mascotHeadroom) {
        bubbleTop = hole.top - bh - gap;
        arrow.classList.add('is-bottom');
      } else if (spaceBelow >= bh) {
        bubbleTop = Math.max(hole.bottom + gap, mascotHeadroom);
        arrow.classList.add('is-top');
      } else if (spaceAbove >= bh) {
        bubbleTop = Math.max(margin + 12, hole.top - bh - gap);
        arrow.classList.add('is-bottom');
      } else {
        bubbleTop = clamp((vp.height - bh) / 2 + 22, mascotHeadroom, Math.max(mascotHeadroom, vp.height - bh - margin));
        arrow.style.display = 'none';
      }

      bubbleTop = clamp(
        bubbleTop,
        Math.min(mascotHeadroom, Math.max(margin, vp.height - bh - margin)),
        Math.max(margin, vp.height - bh - margin)
      );
      bubble.style.left = `${bubbleLeft}px`;
      bubble.style.top = `${bubbleTop}px`;
      arrow.style.left = `${clamp(targetCenterX - bubbleLeft - 7, 18, Math.max(18, bw - 56))}px`;
    }

    function scheduleLayout() {
      if (rafId || settled) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        updateLayout();
      });
    }

    function triggerBoardPaintedCelebration() {
      if (settled || boardPaintedDone) return;
      boardPaintedDone = true;
      disconnectBoardObserver();

      currentMascotSrc = MASCOT_CHEER_SRC;
      currentMascotAnim = 'anim-cheer';
      setMascotPose(mascotBig, MASCOT_CHEER_SRC, 'anim-cheer', '开心欢呼的薯豆');

      liveTip.textContent = '涂好啦！就是这么简单～';
      liveTip.classList.add('is-visible');
      bubble.classList.remove('is-celebrate');
      void bubble.offsetWidth;
      bubble.classList.add('is-celebrate');
      scheduleLayout();

      clearAdvanceTimer();
      advanceTimer = window.setTimeout(() => {
        advanceTimer = 0;
        if (!settled) nextStep();
      }, BOARD_ADVANCE_MS);
    }

    function setupBoardPaintWatcher(boardEl) {
      disconnectBoardObserver();
      boardPaintedDone = false;
      boardBasePainted = getPaintedCount();
      if (typeof MutationObserver !== 'function') return;
      const target = boardEl.querySelector('#fills') || boardEl;
      boardObserver = new MutationObserver(() => {
        if (settled) return;
        const step = activeSteps[index];
        if (!step || step.id !== 'board') return;
        if (getPaintedCount() > boardBasePainted) {
          triggerBoardPaintedCelebration();
        }
      });
      boardObserver.observe(target, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['class'],
      });
    }

    function showStep(i) {
      disconnectBoardObserver();
      clearTickleTimer();
      index = i;
      const step = activeSteps[index];
      if (!step) {
        complete(true, false);
        return;
      }

      try {
        const r = step.el.getBoundingClientRect();
        const vp = getViewport();
        if (r.top < 0 || r.bottom > vp.height) {
          step.el.scrollIntoView({ behavior: 'smooth', block: 'center', inline: 'nearest' });
        }
      } catch {
        // ignore
      }

      const isLast = index === totalSteps - 1;
      const inTutorial = isTutorialLevel();
      const isBoard = step.id === 'board';

      stepBadge.textContent = `${index + 1} / ${totalSteps}`;
      titleEl.textContent = isBoard && inTutorial && step.tutorialTitle ? step.tutorialTitle : step.title;
      textEl.textContent = isBoard && inTutorial && step.tutorialText ? step.tutorialText : step.text;
      liveTip.textContent = '';
      liveTip.classList.remove('is-visible');
      bubble.classList.remove('is-celebrate');

      currentMascotSrc = step.mascot || MASCOT_BRUSH_SRC;
      currentMascotAnim = step.anim === 'peek' ? 'anim-peek' : step.anim === 'cheer' ? 'anim-cheer' : 'anim-bob';
      setMascotPose(mascotBig, currentMascotSrc, currentMascotAnim, '薯豆小伙伴');

      tutorialBtn.hidden = !(isBoard && !inTutorial && typeof onOpenTutorialLevel === 'function');

      if (isLast) {
        nextBtn.textContent = '开始涂色';
        nextBtn.classList.add('is-start');
      } else {
        nextBtn.textContent = '下一步';
        nextBtn.classList.remove('is-start');
      }

      if (isBoard) {
        setupBoardPaintWatcher(step.el);
      }

      emitStepChange({
        index,
        total: totalSteps,
        id: step.id,
        selector: step.selector,
        title: titleEl.textContent,
        element: step.el,
        tutorialLevel: inTutorial,
      });

      updateLayout();
      scheduleLayout();
    }

    function nextStep() {
      clearAdvanceTimer();
      disconnectBoardObserver();
      if (index + 1 >= totalSteps) {
        complete(true, false);
      } else {
        showStep(index + 1);
      }
    }

    function onDocumentClickCapture(ev) {
      if (settled) return;
      const target = ev.target;
      if (!target) return;

      // 优先检查真实海报教学关小蜜蜂彩蛋
      if (isTutorialLevel() && typeof target.closest === 'function' && target.closest('#posterEasterBee')) {
        ev.preventDefault();
        ev.stopPropagation();
        triggerEasterEgg();
        return;
      }

      if (bubble.contains(target)) return;
      const step = activeSteps[index];
      if (!step || !step.el || !step.el.contains(target)) return;

      if (step.id === 'board') {
        window.setTimeout(() => {
          if (settled) return;
          const cur = activeSteps[index];
          if (cur && cur.id === 'board' && getPaintedCount() > boardBasePainted) {
            triggerBoardPaintedCelebration();
          }
        }, 80);
        return;
      }

      // 其他步骤：让原按钮点击先执行，再自动推进
      clearAdvanceTimer();
      advanceTimer = window.setTimeout(() => {
        advanceTimer = 0;
        if (!settled) nextStep();
      }, CLICK_ADVANCE_MS);
    }

    function onKeyDown(ev) {
      if (ev.key === 'Escape' || ev.key === 'Esc') {
        ev.preventDefault();
        complete(false, true);
      }
    }

    function teardown() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      clearAdvanceTimer();
      clearTickleTimer();
      disconnectBoardObserver();
      window.removeEventListener('resize', scheduleLayout);
      window.removeEventListener('orientationchange', scheduleLayout);
      window.removeEventListener('scroll', scheduleLayout, true);
      window.removeEventListener('keydown', onKeyDown, true);
      document.removeEventListener('click', onDocumentClickCapture, true);
      if (window.visualViewport) {
        window.visualViewport.removeEventListener('resize', scheduleLayout);
        window.visualViewport.removeEventListener('scroll', scheduleLayout);
      }
      root.remove();
      if (activeCleanup === cleanupFn) {
        activeCleanup = null;
      }
    }

    function complete(completed, skipped, silent = false, easterEggUnlocked = false) {
      if (settled) return;
      settled = true;
      if (!silent) {
        markSeen();
      }
      teardown();
      const result = {
        completed,
        skipped,
        alreadySeen: false,
        shownSteps: totalSteps,
      };
      if (easterEggUnlocked) {
        result.easterEggUnlocked = true;
      }
      resolve(result);
    }

    const cleanupFn = ({ silent = true } = {}) => complete(false, true, silent);
    activeCleanup = cleanupFn;

    // 绑定事件
    skipBtn.addEventListener('click', () => complete(false, true));
    nextBtn.addEventListener('click', () => nextStep());
    tutorialBtn.addEventListener('click', () => {
      if (settled) return;
      complete(false, true, true);
      if (typeof onOpenTutorialLevel === 'function') {
        try {
          onOpenTutorialLevel();
        } catch {
          // ignore user callback errors
        }
      }
    });
    mascotBig.addEventListener('click', handleMascotTap);
    mascotBig.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') {
        handleMascotTap(ev);
      }
    });

    window.addEventListener('resize', scheduleLayout);
    window.addEventListener('orientationchange', scheduleLayout);
    window.addEventListener('scroll', scheduleLayout, true);
    window.addEventListener('keydown', onKeyDown, true);
    document.addEventListener('click', onDocumentClickCapture, true);
    if (window.visualViewport) {
      window.visualViewport.addEventListener('resize', scheduleLayout);
      window.visualViewport.addEventListener('scroll', scheduleLayout);
    }

    // 直接在真实 #play 涂色界面启动 Step 1
    showStep(0);
  });
}
