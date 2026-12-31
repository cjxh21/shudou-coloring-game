# 薯豆的涂色游戏 · Web 参赛版

项目统一命名、玩法标准与接口总规范见 [docs/shudou-coloring-spec.md](../../docs/shudou-coloring-spec.md)。

独立部署的任意图片转 SVG 数字填色游戏 Web 版（选色号 → 找画布数字 → 逐块填涂 → 完成后隐藏辅助描边并导出 PNG / 矢量 SVG）。页面、上传队列和导出在同一域名下运行，不影响原 8788 工作台。

## 运行

从仓库根目录执行。使用 Python 3.12（本机 Miniconda 环境）、CairoSVG 及 `build/color_event_deps`。

```powershell
$python = "C:/ProgramData/miniconda3/python.exe"
uv pip install --python $python --target build/color_event_deps "aiohttp>=3.12,<4" "qrcode>=8,<9"
& $python -B tool/color_event/build_samples.py
& $python -B tool/color_event/server.py --host 127.0.0.1 --port 17637
```

试玩画册使用十张已缓存的 Seedream 无描边重绘图，重建不调用模型。可用 `build_samples.py --outlined --out build/outlined_samples` 复测旧描边输入，或加 `--legacy` 选用全套旧 Codex 输入。两种参数互斥。在 `--out` 指定的隔离目录验收后再更新部署。实测结果见[关卡与算法对照](../../docs/svg-speedup-results.md)。

当前试用部署使用 [VibeToken Seedream 5.0 Flash](VIBETOKEN.md)。设置本机 API 配置后，在新进程里显式启用云端并指定累计调用上限。示例中的 7 次包含一次上线验证。启动前确认已有额度和预算。

```powershell
$env:PUBLIC_URL = "https://shudou-ff5588.cjxh.fun"
$env:COLOR_ALLOW_CLOUD = "1"
$env:COLOR_CLOUD_LIMIT = "100"
$env:COLOR_CLOUD_CONCURRENCY = "6"
$env:COLOR_VECTORIZE_WORKERS = "6"
& $python -B tool/color_event/server.py --host (tailscale ip -4) --port 17637
```

## 后端算法接口契约与热替换指南

通过 `GET /api/config` 获取当前模型和默认矢量化引擎。云端模式下网页逐张确认，上传使用 `X-Cloud-Consent: seedream-v1`。服务端拒绝未确认的旧客户端。上传任务结束后清理本机临时文件，第三方的处理与保留规则独立于本站。

```text
原图 JPG
  └─▶ [1] redraw (COLOR_EVENT_REDRAW + prompt.txt) ──▶ 重绘 PNG
        └─▶ [2] Seedream 用 fidelity_game.build_level，H3 用 paint_level.build_level(game=True)
                  └─▶ 自动配色 Level v2 ──▶ validate_level
                  另支持 SVG 插件 ──▶ postprocess ──▶ pack_level ──▶ validate_level
```

| 阶段 / 位置 | 环境变量或配置 | 函数签名与说明 | 生效方式 |
| --- | --- | --- | --- |
| AI 重绘提示词 | `COLOR_PROMPT_FILE`（云端 `prompt_seedream_fidelity.txt`，本地 `prompt.txt`） | 显式指定提示词时默认沿用旧描边入口。自定义无描边提示词请同时指定 fidelity_game 或 flat_game | 文本每单热加载，改配置需重启 |
| AI 重绘模型 | `COLOR_EVENT_REDRAW=包.模块:函数` | `fn(source_jpg: Path, dest_png: Path) -> None` | 重启服务 |
| 矢量化引擎 | `COLOR_EVENT_VECTORIZER=包.模块:函数` | 云端默认 `tool.svg_s2e.fidelity_game:build_level`。设为 `tool.svg_s2e.flat_game:build_level` 且不覆盖提示词，即可恢复旧版分区和 `prompt_seedream_flat.txt`。描边版为 `tool.svg_s2e.paint_level:build_level` | 重启服务 |
| 颜色聚类与合并 | `COLOR_EVENT_POSTPROCESS` | 默认在 `74958cb` 下跑 `paint_merge:balanced`；自定义引擎下默认 `none`。可设 `none`、`paint_merge:balanced\|smooth\|palette` 或 `包.模块:函数` `fn(svg: str, redraw_png: Path) -> str` | 重启服务 |
| 关卡打包与校验 | `vectorizer.pack_level` / `validate_level` | 框架自动计算每个色块最大内切圆心 `(x, y, r)`、编排调色板 `1..K`、把 0 像素完全遮挡块归入 `autoRegions` 防卡关 | 内置 |

### 算法输出 SVG 契约（极简要求）

你开发好的新算法只要输出满足以下 4 条的 SVG，前端就能零适配直接用：

1. 根 `<svg>` 带整数 `width`、`height`（`1..8192`）和 `viewBox`，纯几何元素（仅 `svg / g / path / rect`，无 `<image>` / 脚本 / 外链）。
2. `<g id="fills">` 的直接子 `<path>` 为可填色块，每块带唯一非负整数 `data-region-idx` 和单一六位十六进制 `fill="#RRGGBB"`（同色号块已归并为完全一致的 hex）。可选带 `data-color-id`（正整数，同号必须同 hex）和 `data-members`。
3. `<g id="ink">` **可选**（推荐使用无 `#ink` 的干净矢量输出，真黑色鼻子/瞳孔作为普通黑色 `#fills` 色块；填色过程中的细分割线由前端 `#guides` 层自动绘制，相邻两块填完自动消失）。
4. 更换算法后，运行自检命令验证契约。按需运行 `build_samples.py` 刷新首页十张试玩图。

```powershell
# 校验单个算法输出 SVG 或重绘 PNG 是否完全符合前端契约
& $python -B tool/color_event/vectorizer.py --check path/to/output.svg
& $python -B tool/color_event/vectorizer.py --check tool/svg_s2e/photo_bench/codex_10/p04_redraw.png
```

### Level v2 JSON 结构（前后端协议）

云端新上传用自然眼型提示词与 `fidelity_game.build_level`。先高保真分区，按局部对比度合并近色碎片，再筛选最多 48 色，合并有共边的同色区域。共享边拟合后按色号覆盖面积排列。独立区域保留自己的点击目标，特别小且同色另有可点区域的细节在完成时自动补色。十张画册仍用 `flat_game`，旧存档和已分享作品无需重算。CLI 默认与 H3 保留 64 色描边入口。

公网默认配置的 `vectorizer` 为 `svg_s2e.fidelity`，每个关卡的实际引擎见 `meta.engine`。若高保真转换、校验失败或关卡大到无法分享，使用已生成的 PNG 在本机回退一次至 `flat_game`。此时 `meta.fallbackFrom` 为 `svg_s2e.fidelity`，不重试生图。高保真分区需要 C++17 或已编译的 `fidelity_graph` 库。上线前用 `python -B -m unittest tool.color_event.test_flat_upload` 检查真实队列、缓存回放和回退，测试不使用付费模型。

可选的 `sourceSvg` 保存共享边拟合的 SVG，须与成品 `svg` 的尺寸及 viewBox 一致。无描边引擎在拟合前已合并并配色，两侧成图可能看起来相同。旧描边引擎保留合并前的原始墨线。两张图均通过纯几何校验。“对照”默认左侧原始 SVG，右侧填色完成，左右还可切换为照片与当前进度。旧关卡缺少原始图时，左侧标为“关卡 SVG”。游戏普通线宽 1 CSS px，高亮 1.35 CSS px，缩放范围 1 到 12 倍。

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
  "meta": {"engine": "svg_s2e.paint_level", "redrawModel": "bytedance/seedream-5.0-flash", "regionCount": 189, "autoRegionCount": 0, "colorCount": 17}
}
```

## 验证

```powershell
& $python -B -m unittest -v tool.color_event.test_server tool.color_event.test_redraw tool.color_event.test_vectorizer tool.color_event.test_vibetoken_image tool.svg_s2e.test_paint_level tool.svg_s2e.test_paint_merge
& $python -B tool/color_event/build_samples.py
& $python -B tool/color_event/smoke.py --url http://localhost:17637 --gallery --out build/color-event-gallery
& $python -B tool/color_event/smoke_compare.py --url http://localhost:17637 --sample p04 --out build/color-event-compare
# 云端真实上传会计费。离线验证见 VIBETOKEN.md。
& $python -B tool/color_event/smoke.py --url http://localhost:17637 --allow-cloud --upload tool/svg_s2e/photo_bench/codex_10/p03_original.jpg --out build/color-event-upload
```
