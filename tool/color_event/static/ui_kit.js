// Modular declarative v5 potato / edamame / pea button engine for Shudou Coloring Game.
// All button artwork points to /assets/buttons_v5/*.svg with automatic ?v=<app-build>.

const BUILD_ID =
  (typeof document !== "undefined" &&
    document.querySelector('meta[name="app-build"]')?.content?.trim()) ||
  "";

export function assetUrl(path) {
  if (!path || typeof path !== "string") return "";
  if (!BUILD_ID || /^(data:|blob:|https?:)/.test(path)) return path;
  if (/[?&]v=/.test(path)) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}v=${encodeURIComponent(BUILD_ID)}`;
}

export const BEAN_BUTTONS = {
  // Tier 1: Single sprouted potato pure icon buttons
  settings: {
    src: "/assets/buttons_v5/icon-settings.svg",
    activeSrc: "",
    width: 48,
    mobileWidth: 44,
    alt: "设置",
    kind: "icon-potato",
  },
  close: {
    src: "/assets/buttons_v5/icon-close.svg",
    activeSrc: "",
    width: 42,
    mobileWidth: 38,
    alt: "关闭",
    kind: "icon-potato",
  },
  info: {
    src: "/assets/buttons_v5/icon-info.svg",
    activeSrc: "",
    width: 44,
    mobileWidth: 40,
    alt: "玩法引导",
    kind: "icon-potato",
  },
  back: {
    src: "/assets/buttons_v5/icon-back.svg",
    activeSrc: "",
    width: 46,
    mobileWidth: 42,
    alt: "返回",
    kind: "icon-potato",
  },
  like: {
    src: "/assets/buttons_v5/icon-like.svg",
    activeSrc: "/assets/buttons_v5/icon-like-active.svg",
    width: 38,
    mobileWidth: 36,
    alt: "点赞",
    kind: "icon-potato",
  },
  comment: {
    src: "/assets/buttons_v5/icon-comment.svg",
    activeSrc: "",
    width: 38,
    mobileWidth: 36,
    alt: "留言",
    kind: "icon-potato",
  },

  // Tier 2: Smooth 2~4 segment edamame pod buttons
  share: {
    src: "/assets/buttons_v5/eda-share.svg",
    activeSrc: "",
    width: 96,
    mobileWidth: 80,
    alt: "分享",
    kind: "eda",
  },
  undo: {
    src: "/assets/buttons_v5/eda-undo.svg",
    activeSrc: "",
    width: 92,
    mobileWidth: 76,
    alt: "撤销",
    kind: "tool",
  },
  compare: {
    src: "/assets/buttons_v5/eda-compare.svg",
    activeSrc: "/assets/buttons_v5/eda-compare-active.svg",
    width: 96,
    mobileWidth: 78,
    alt: "对照",
    kind: "tool",
  },
  save: {
    src: "/assets/buttons_v5/eda-save.svg",
    activeSrc: "",
    width: 94,
    mobileWidth: 76,
    alt: "保存",
    kind: "eda",
  },
  closeBtn: {
    src: "/assets/buttons_v5/eda-close.svg",
    activeSrc: "",
    width: 92,
    mobileWidth: 78,
    alt: "关闭",
    kind: "eda",
  },
  cancel: {
    src: "/assets/buttons_v5/eda-cancel.svg",
    activeSrc: "",
    width: 92,
    mobileWidth: 78,
    alt: "取消",
    kind: "eda",
  },
  ok: {
    src: "/assets/buttons_v5/eda-ok.svg",
    activeSrc: "",
    width: 92,
    mobileWidth: 78,
    alt: "好的",
    kind: "eda",
  },
  again: {
    src: "/assets/buttons_v5/eda-again.svg",
    activeSrc: "",
    width: 112,
    mobileWidth: 90,
    alt: "再玩吧",
    kind: "eda",
  },
  playSame: {
    src: "/assets/buttons_v5/eda-play-same.svg",
    activeSrc: "",
    width: 102,
    mobileWidth: 88,
    alt: "涂同款",
    kind: "eda",
  },
  awesome: {
    src: "/assets/buttons_v5/eda-awesome.svg",
    activeSrc: "",
    width: 112,
    mobileWidth: 96,
    alt: "太棒了",
    kind: "eda",
  },
  keep: {
    src: "/assets/buttons_v5/eda-keep.svg",
    activeSrc: "",
    width: 112,
    mobileWidth: 96,
    alt: "先留着",
    kind: "eda",
  },
  bolt: {
    src: "/assets/buttons_v5/eda-same-color.svg",
    activeSrc: "/assets/buttons_v5/eda-same-color-active.svg",
    width: 116,
    mobileWidth: 92,
    alt: "同色全涂",
    kind: "tool",
  },
  hint: {
    src: "/assets/buttons_v5/eda-locate.svg",
    activeSrc: "/assets/buttons_v5/eda-locate-active.svg",
    width: 112,
    mobileWidth: 88,
    alt: "定位色块",
    kind: "tool",
  },
  shareWork: {
    src: "/assets/buttons_v5/eda-public-share.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 102,
    alt: "公开分享",
    kind: "eda",
  },
  refresh: {
    src: "/assets/buttons_v5/eda-refresh.svg",
    activeSrc: "",
    width: 146,
    mobileWidth: 132,
    alt: "强制刷新",
    kind: "eda",
  },
  waitFeedback: {
    src: "/assets/buttons_v5/eda-feedback.svg",
    activeSrc: "",
    width: 136,
    mobileWidth: 122,
    alt: "卡住反馈",
    kind: "eda",
  },
  sendComment: {
    src: "/assets/buttons_v5/eda-send-comment.svg",
    activeSrc: "",
    width: 132,
    mobileWidth: 118,
    alt: "发送留言",
    kind: "eda",
  },
  guide: {
    src: "/assets/buttons_v5/eda-guide.svg",
    activeSrc: "",
    width: 132,
    mobileWidth: 118,
    alt: "使用说明",
    kind: "eda",
  },
  clear: {
    src: "/assets/buttons_v5/eda-clear.svg",
    activeSrc: "",
    width: 132,
    mobileWidth: 118,
    alt: "清空重置",
    kind: "eda",
  },
  help: {
    src: "/assets/buttons_v5/eda-help.svg",
    activeSrc: "",
    width: 132,
    mobileWidth: 118,
    alt: "帮助说明",
    kind: "eda",
  },
  split4: {
    src: "/assets/buttons_v5/eda-split4.svg",
    activeSrc: "",
    width: 114,
    mobileWidth: 96,
    alt: "均分四格",
    kind: "eda",
  },
  split3: {
    src: "/assets/buttons_v5/eda-split3.svg",
    activeSrc: "",
    width: 114,
    mobileWidth: 96,
    alt: "均分三格",
    kind: "eda",
  },
  split2: {
    src: "/assets/buttons_v5/eda-split2.svg",
    activeSrc: "",
    width: 114,
    mobileWidth: 96,
    alt: "均分两格",
    kind: "eda",
  },
  reset: {
    src: "/assets/buttons_v5/eda-reset.svg",
    activeSrc: "",
    width: 120,
    mobileWidth: 102,
    alt: "重置",
    kind: "eda",
  },
  noShare: {
    src: "/assets/buttons_v5/eda-no-share.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 110,
    alt: "暂不分享",
    kind: "eda",
  },
  delConfirm: {
    src: "/assets/buttons_v5/eda-del-confirm.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 110,
    alt: "确认删除",
    kind: "eda",
  },
  pickImg: {
    src: "/assets/buttons_v5/eda-pick-img.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 110,
    alt: "选择图片",
    kind: "eda",
  },
  cancelUp: {
    src: "/assets/buttons_v5/eda-cancel-up.svg",
    activeSrc: "",
    width: 138,
    mobileWidth: 122,
    alt: "取消上传",
    kind: "eda",
  },
  retry: {
    src: "/assets/buttons_v5/eda-retry.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 110,
    alt: "再试一次",
    kind: "eda",
  },
  continuePlay: {
    src: "/assets/buttons_v5/eda-continue.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 110,
    alt: "继续涂色",
    kind: "eda",
  },
  nextStep: {
    src: "/assets/buttons_v5/eda-next-step.svg",
    activeSrc: "",
    width: 112,
    mobileWidth: 96,
    alt: "下一步",
    kind: "eda",
  },
  waitDemo: {
    src: "/assets/buttons_v5/eda-wait-demo.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 110,
    alt: "进度预览",
    kind: "eda",
  },
  posterTour: {
    src: "/assets/buttons_v5/eda-poster-tour.svg",
    activeSrc: "",
    width: 126,
    mobileWidth: 110,
    alt: "海报教学",
    kind: "eda",
  },

  // Tier 3: 5~6 pea long open pod buttons
  upload: {
    src: "/assets/buttons_v5/pea-upload.svg",
    activeSrc: "",
    width: 268,
    mobileWidth: 244,
    alt: "上传照片",
    kind: "cta",
  },
  exitClean: {
    src: "/assets/buttons_v5/pea-exit-clean.svg",
    activeSrc: "",
    width: 158,
    mobileWidth: 140,
    alt: "退出不留痕",
    kind: "pea",
  },
  startPlay: {
    src: "/assets/buttons_v5/pea-start-play.svg",
    activeSrc: "",
    width: 162,
    mobileWidth: 144,
    alt: "跟薯豆开涂",
    kind: "pea",
  },
  agreeUp: {
    src: "/assets/buttons_v5/eda-agree-up.svg",
    activeSrc: "",
    width: 138,
    mobileWidth: 122,
    alt: "同意上传",
    kind: "eda",
  },
  exitHome: {
    src: "/assets/buttons_v5/pea-exit-home.svg",
    activeSrc: "",
    width: 162,
    mobileWidth: 144,
    alt: "退出并返回",
    kind: "pea",
  },
  editorOk: {
    src: "/assets/buttons_v5/pea-editor-ok.svg",
    activeSrc: "",
    width: 184,
    mobileWidth: 158,
    alt: "开始让薯豆画",
    kind: "pea",
  },
  confirmShare: {
    src: "/assets/buttons_v5/pea-confirm-share.svg",
    activeSrc: "",
    width: 180,
    mobileWidth: 156,
    alt: "确认公开分享",
    kind: "pea",
  },
  submitFeedback: {
    src: "/assets/buttons_v5/eda-fb-4.svg",
    activeSrc: "",
    width: 132,
    mobileWidth: 118,
    alt: "问题反馈",
    kind: "eda",
  },
  replayTour: {
    src: "/assets/buttons_v5/eda-tour-4.svg",
    activeSrc: "",
    width: 132,
    mobileWidth: 118,
    alt: "新手引导",
    kind: "eda",
  },
  clearSamples: {
    src: "/assets/buttons_v5/eda-clear-4.svg",
    activeSrc: "",
    width: 132,
    mobileWidth: 118,
    alt: "清空示例",
    kind: "eda",
  },
  copyLink: {
    src: "/assets/buttons_v5/pea-copy-link.svg",
    activeSrc: "",
    width: 180,
    mobileWidth: 156,
    alt: "复制游戏链接",
    kind: "pea",
  },
  camera: {
    src: "/assets/buttons_v5/eda-camera.svg",
    activeSrc: "",
    width: 138,
    mobileWidth: 116,
    alt: "拍照上传",
    kind: "eda",
  },
  tabCrop: {
    src: "/assets/buttons_v5/eda-tab-crop.svg",
    activeSrc: "/assets/buttons_v5/eda-tab-crop-active.svg",
    width: 116,
    mobileWidth: 102,
    alt: "裁切旋转",
    kind: "eda",
  },
  tabTone: {
    src: "/assets/buttons_v5/eda-tab-tone.svg",
    activeSrc: "/assets/buttons_v5/eda-tab-tone-active.svg",
    width: 116,
    mobileWidth: 102,
    alt: "简易调色",
    kind: "eda",
  },
  ratioFree: {
    src: "/assets/buttons_v5/eda-ratio-free.svg",
    activeSrc: "/assets/buttons_v5/eda-ratio-free-active.svg",
    width: 78,
    mobileWidth: 68,
    alt: "自由",
    kind: "eda",
  },
  ratio11: {
    src: "/assets/buttons_v5/pot-ratio-11.svg",
    activeSrc: "/assets/buttons_v5/pot-ratio-11-active.svg",
    width: 48,
    mobileWidth: 42,
    alt: "1:1",
    kind: "icon-potato",
  },
  ratio43: {
    src: "/assets/buttons_v5/pot-ratio-43.svg",
    activeSrc: "/assets/buttons_v5/pot-ratio-43-active.svg",
    width: 48,
    mobileWidth: 42,
    alt: "4:3",
    kind: "icon-potato",
  },
  ratio34: {
    src: "/assets/buttons_v5/pot-ratio-34.svg",
    activeSrc: "/assets/buttons_v5/pot-ratio-34-active.svg",
    width: 48,
    mobileWidth: 42,
    alt: "3:4",
    kind: "icon-potato",
  },
  rotLeft: {
    src: "/assets/buttons_v5/eda-rot-left.svg",
    activeSrc: "",
    width: 96,
    mobileWidth: 84,
    alt: "左转",
    kind: "eda",
  },
  rotRight: {
    src: "/assets/buttons_v5/eda-rot-right.svg",
    activeSrc: "",
    width: 96,
    mobileWidth: 84,
    alt: "右转",
    kind: "eda",
  },
  reset2: {
    src: "/assets/buttons_v5/eda-reset-2.svg",
    activeSrc: "",
    width: 78,
    mobileWidth: 68,
    alt: "重置",
    kind: "eda",
  },
};

const observedPressed = new WeakSet();
const observedZoom = new WeakSet();

function setImgSrc(img, path) {
  if (!img || !path) return;
  const url = assetUrl(path);
  if (img.getAttribute("src") !== url) {
    img.setAttribute("src", url);
  }
}

export function syncBeanState(btn, isActive) {
  if (!btn || !btn.dataset) return;
  const spec = BEAN_BUTTONS[btn.dataset.bean];
  if (!spec) return;
  const active = Boolean(isActive);
  btn.classList.toggle("is-active", active);
  const art = btn.querySelector("img.bean-art");
  if (art && spec.activeSrc) {
    setImgSrc(art, active ? spec.activeSrc : spec.src);
  }
}

function syncZoomFitClass(btn) {
  if (!btn) return;
  const labelText = (btn.textContent || "").trim() || "1×";
  const isDefault = /^1(\.0)?×$/.test(labelText);
  btn.classList.toggle("is-zoomed", !isDefault);
}

function observeZoomTrio(root) {
  if (!root || typeof root.querySelector !== "function") return;
  const fitBtn = root.id === "fit" ? root : root.querySelector(".zoom-edamame #fit, #fit");
  if (!fitBtn) return;
  syncZoomFitClass(fitBtn);
  if (!observedZoom.has(fitBtn) && typeof MutationObserver !== "undefined") {
    observedZoom.add(fitBtn);
    const mo = new MutationObserver(() => syncZoomFitClass(fitBtn));
    mo.observe(fitBtn, {childList: true, characterData: true, subtree: true});
  }
}

function mountOneButton(btn) {
  if (!btn || btn.nodeType !== 1) return;
  const key = btn.dataset.bean;
  const spec = BEAN_BUTTONS[key];
  if (!spec) return;

  btn.classList.add("bean-btn", `bean-kind-${spec.kind || "default"}`);
  btn.style.setProperty("--bean-w", `${spec.width}px`);
  btn.style.setProperty("--bean-mw", `${spec.mobileWidth || spec.width}px`);
  if (!btn.getAttribute("aria-label") && spec.alt) {
    btn.setAttribute("aria-label", spec.alt);
  }

  // Keep game.js's contract for #see intact: it queries `use` and `span` inside #see.
  const needsSvgHook = btn.id === "see";
  const existingText =
    btn.querySelector(".sr-only")?.textContent?.trim() ||
    btn.querySelector("span")?.textContent?.trim() ||
    btn.textContent?.trim() ||
    spec.alt ||
    "";

  if (!btn.querySelector("img.bean-art")) {
    const existingSvgUseHref = btn.querySelector("use")?.getAttribute("href") || "#photo";
    const img = document.createElement("img");
    img.className = "bean-art";
    img.alt = "";
    img.draggable = false;
    const isPressed = btn.getAttribute("aria-pressed") === "true";
    setImgSrc(img, spec.activeSrc && isPressed ? spec.activeSrc : spec.src);

    const sr = document.createElement("span");
    sr.className = "sr-only";
    sr.textContent = existingText;

    const nodes = [img, sr];
    if (needsSvgHook) {
      const svgHook = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svgHook.setAttribute("aria-hidden", "true");
      svgHook.setAttribute("class", "sr-only");
      const useHook = document.createElementNS("http://www.w3.org/2000/svg", "use");
      useHook.setAttribute("href", existingSvgUseHref);
      svgHook.append(useHook);
      nodes.push(svgHook);
    }
    btn.replaceChildren(...nodes);
  } else {
    const isPressed = btn.getAttribute("aria-pressed") === "true";
    syncBeanState(btn, isPressed);
  }

  if (spec.activeSrc && !observedPressed.has(btn) && typeof MutationObserver !== "undefined") {
    observedPressed.add(btn);
    const mo = new MutationObserver(() => {
      syncBeanState(btn, btn.getAttribute("aria-pressed") === "true");
    });
    mo.observe(btn, {attributes: true, attributeFilter: ["aria-pressed"]});
  }
}

export function mountBeanButtons(root = document) {
  if (!root || typeof root.querySelectorAll !== "function") return;
  if (root.matches?.("[data-bean]")) {
    mountOneButton(root);
  }
  const nodes = root.querySelectorAll("[data-bean]");
  for (const btn of nodes) {
    mountOneButton(btn);
  }
  observeZoomTrio(root);
}
