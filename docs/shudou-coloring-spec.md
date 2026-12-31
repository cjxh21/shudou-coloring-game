# 薯豆的涂色游戏 · 项目统一规范

算法与产品迭代的候选项、局部密度评测和本地 H3 对照见 [照片转 SVG 后续实验](svg-coloring-roadmap.md)。其中的实验选项不改变当前游戏接口约定。

> 本文档为本项目（含黑客松参赛 Web 版与后续客户端演进）的**唯一口径规范**，统一项目命名、核心玩法、前端交互展示与后端算法接口契约。凡代码、页面、海报、演示文稿及各并行开发会话涉及命名或接口约定，均以本文为准。

---

## 1. 品牌与命名统一

| 项 | 统一标准 |
|---|---|
| **正式中文名** | **薯豆的涂色游戏**（固定；取代此前草拟的《还差一笔》） |
| **一句介绍** | 把任意照片变成可亲手完成的 SVG 数字填色游戏 |
| **导出文件名** | `薯豆的涂色游戏.png` / `薯豆的涂色游戏.svg` |
| **当前公网试玩入口** | https://shudou-ff5588.cjxh.fun/ |
| **核心代码目录** | Web 参赛版：`tool/color_event/`；矢量化与合并算法：`tool/svg_s2e/`；原生客户端：`lib/games/color_by_number/` |

---

## 2. 产品定位与核心玩法

**流程一句话**：用户上传任意照片 → AI 艺术化重绘 → 自研 SVG 矢量化、描边分离、颜色聚类与邻域合并 → 生成数字填色关卡 → 玩家选色号、找数字、逐块填涂 → 完成后隐藏辅助描边并保存高清 PNG / 矢量 SVG。

### 必须严格守住的三条玩法边界

1. **一色号对应唯一颜色**：调色板编号 `1..K` 与十六进制色值 1 对 1 绑定；同一色号下所有色块填出的颜色必须完全一致，不允许出现深浅差异。
2. **一色块对应唯一色号、独立填涂**：画布上每个可点击的封闭区域只属于一个色号；点击某块只填该块本身，不自动连带填充其他同号或异色区域（例如左耳与右耳同为 2 号，也须分别点击）。
3. **真黑色块与辅助分割线分离**：
   - 画面语义里的黑色（如宠物鼻子、瞳孔、黑色衣物）是**可填涂的黑色色块**；
   - 填色过程中的细灰轮廓线仅作辅助分割：未填色时显示细线与数字，**相邻两块都填完后两者之间的辅助线消失**，全部填完呈现干净的无多余描边彩色矢量插画。

### 档位策略

- 当前阶段采用**单一自适应默认档**。示例与上传共用 64 色上限，简单图片按需用更少的颜色。先合并有共边且没有明显分隔线的近色碎块，再对全图聚类。独立区域可以共用色号。

---

## 3. 前端展示与交互规范（`tool/color_event/static/`）

- **首页**：展示《薯豆的涂色游戏》品牌、上传照片入口（支持相册选择与拖拽）、原图/线稿拖动对比、6 张开箱即玩的预制试玩关卡、扫码分享入口。
- **底部数字调色板（`#palette`）**：
  - 横向原生滑动（`scroll-snap`），色卡按亮度自动反色数字，显示该色剩余块数与进度条；
  - 某色号全部填完后打勾置灰并自动切换到下一个未完成色号；进入新关卡时滚动位置归零回到 1 号色。
- **画布交互（`#board`）**：
  - 选中某色号时，画布上该色所有未填区域以斜纹 + 加粗辅助线高亮；
  - 点对当前色号填色并隐去该块数字与辅助线；点错短闪红并提示「这块是 N 号色」；
  - 支持 `1×`–`12×` 双指缩放、滚轮缩放与拖动。辅助线固定为 1 CSS px，选中色号高亮线固定为 1.35 CSS px。数字放在每个色块的内切圆心附近，默认隐藏过小色块数字，放大后逐级浮现。
- **辅助工具**：
  - **撤销**：支持单块与批量填涂回退；
  - **定位（提示）**：自动缩放居中到当前色号的一块未填区域并闪烁；
  - **⚡一键开关**（默认关闭）：对齐原版 Flutter 的辅助/演示开关，开启后点击色卡或同号块可一键填完该色；
  - **对照与导出**支持同位置拖动分隔线，左边选原始 SVG 或照片，右边选填色完成或当前进度。退出时保持视野和进度，通关后可下载 PNG 与无辅助线的成品 SVG。

---

## 4. 后端算法接口契约（前后端解耦协议）

后端生成拆分为**三段独立、可热替换的管道**，算法侧迭代时前端零改动：

```text
用户照片 JPG
  └─▶ [1] AI 重绘        COLOR_EVENT_REDRAW + prompt.txt     ──▶ 重绘 PNG
        └─▶ [2] 矢量化/合并  COLOR_EVENT_VECTORIZER / POSTPROCESS ──▶ 标准单色 SVG
              └─▶ [3] 关卡打包  vectorizer.pack_level(svg)（框架内置）──▶ Level v2 JSON
```

### 可插拔入口

| 阶段 | 配置 / 环境变量 | 接口签名 | 默认实现 |
|---|---|---|---|
| 重绘提示词 | `COLOR_PROMPT_FILE` | UTF-8 文本，保留 `<Picture 1>`（每单热加载） | 云端 `prompt_seedream.txt`，本机 `prompt.txt` |
| 重绘模型 | `COLOR_EVENT_REDRAW` | `fn(source_jpg: Path, dest_png: Path) -> None` | 试用部署为 VibeToken Seedream 5.0 Flash。未开启云端的开发实例保留本机 H3 |
| 矢量化引擎 | `COLOR_EVENT_VECTORIZER` | `fn(redraw_png: Path) -> str`（SVG）或 `dict`（Level v2） | 默认 `tool.svg_s2e.paint_level:build_level`，启用游戏参数，直接输出 Level v2，保留冻结版 `74958cb` 可选 |
| 颜色聚类与合并 | `COLOR_EVENT_POSTPROCESS` | `fn(svg: str, redraw_png: Path) -> str`；可设 `none` 或 `paint_merge:balanced\|smooth\|palette` | `74958cb` 下默认 `paint_merge:balanced`；自定义引擎默认 `none` |

### 算法输出 SVG 极简契约

任何新算法只要输出满足以下 4 条的 SVG，即可直接接入：

1. 根 `<svg>` 带整数 `width`、`height`（`1..8192`）和 `viewBox`，仅含纯几何元素（`svg / g / path / rect`），不含 `<image>`、脚本或外链。
2. `<g id="fills">` 的直接子 `<path>` 为可填色块，每块带唯一非负整数 `data-region-idx` 与单一六位十六进制 `fill="#RRGGBB"`（同色号色块填色必须完全一致）；可选附带 `data-color-id`（正整数，同号不可映射多个色值）与 `data-members`。
3. `<g id="ink">` **可选**（推荐输出无 `#ink` 的干净矢量图，由前端 `#guides` 层负责填涂过程中的可消失辅助线）。
4. 框架层 `pack_level(svg)` 自动完成：最大内切圆心 `(x, y, r)` 计算、调色板 `1..K` 编排、0 像素完全遮挡块自动归入 `autoRegions`（杜绝无法点击的卡关死块）以及全量契约校验。

### Level v2 JSON 结构

```json
{
  "version": 2,
  "width": 1024,
  "height": 1535,
  "hasInk": false,
  "svg": "<svg ...>...</svg>",
  "sourceSvg": "<svg ...>...</svg>",
  "palette": [{"id": 1, "hex": "#f2ece4", "count": 12}],
  "regions": [{"id": 4, "colorId": 1, "x": 512.3, "y": 240.8, "r": 38.4, "area": 6420.1}],
  "autoRegions": [],
  "meta": {
    "engine": "svg_s2e.paint_level",
    "redrawModel": "bytedance/seedream-5.0-flash",
    "regionCount": 189,
    "autoRegionCount": 0,
    "colorCount": 17
  }
}
```

---

默认引擎返回的 `sourceSvg` 保存合并前的矢量图，尺寸与 viewBox 和 `svg` 一致，遵守相同的纯几何校验规则。旧引擎可省略该字段，此时对照左侧可选关卡 SVG 或照片。

## 5. 验收与常用命令

```powershell
$python = "C:/ProgramData/miniconda3/python.exe"

# 1. 校验任意算法输出 SVG / 重绘 PNG 是否满足 Level v2 契约
& $python -B tool/color_event/vectorizer.py --check path/to/output.svg

# 2. 跑全量单元与契约测试
& $python -B -m unittest -v tool.color_event.test_server tool.color_event.test_redraw tool.color_event.test_vectorizer

# 3. 刷新首页 6 张预制试玩关卡
& $python -B tool/color_event/build_samples.py

# 4. 手机端（390px）与桌面端全流程 E2E 验收（含 6 张试玩图 + 真实上传）
& $python -B tool/color_event/smoke.py --url https://shudou-ff5588.cjxh.fun --gallery
# 云端真实上传会计费，需明确开启。默认可改用本地 smoke_vibetoken.py 回放。
& $python -B tool/color_event/smoke.py --url https://shudou-ff5588.cjxh.fun --allow-cloud --upload tool/svg_s2e/photo_bench/codex_10/p03_original.jpg
```
