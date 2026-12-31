# 从重绘图生成选色填涂关卡

## 接入

输入一张平涂重绘 PNG，默认根据画面决定色数。返回值是 [Web 端 Level v2](../color_event/README.md) 所需的字典，包含成品 SVG、调色板和可独立点击的区域。手机端可以另存一份现有 Flutter `decodePicture` 能读取的关卡。以下 Python 示例从仓库根目录运行。

```python
from pathlib import Path
from tool.svg_s2e.paint_level import build_level, prepare_redraw
from tool.svg_s2e.paint_flutter import to_flutter_picture

src = Path("tool/svg_s2e/photo_bench/dog_ink/p04_redraw.png")
level = build_level(src)
picture = to_flutter_picture(level)
```

Web 的可插拔入口为 `tool.svg_s2e.paint_level:build_level`。确保仓库根目录在 Python 的模块搜索路径中。此入口已经完成聚类和打包，Web 直接校验 Level v2 即可。只在本地验证进程中选择引擎的示例为

```powershell
python -B -c "import os,runpy; os.environ['COLOR_EVENT_VECTORIZER']='tool.svg_s2e.paint_level:build_level'; runpy.run_module('tool.color_event.vectorizer',run_name='__main__')" --check tool/svg_s2e/photo_bench/dog_ink/p04_redraw.png
```

网站示例与上传都调用 `build_level(src, game=True)`。该入口默认使用 `mode="game"` 和 `max_colors=64`，色数按内容自动减少。可选字段 `sourceSvg` 是同次矢量化的原始输出，保留合并前的分区、原色和墨线，供对照查看。存档和导出仍使用成品 `svg`。离线默认仍为 `balanced`，不设色数上限。

游戏模式保留墨线、弱线和遮挡检查。以 390 像素图宽估算面积 A 和周长 P，对于 A < 25、2A/P < 2 的小块，如果邻块至少有两倍面积，且共边长度占小块周长至少 20%，局部允许的色差放宽至 CIE76 的 15。周长至少 30 且 P²/(4πA) 大于 6 的细长结构可能是窗格或茎秆，局部阈值保持为 9。组内任意两种原色的距离不得超过 15，两个面积都达到 25 的块之间最多相差 11，以免小块把两大块渐变串在一起。色板压缩单独进行，`meta.colorError` 只量化此步的误差。

同一张图对比不同色数时可以复用几何、可见面积和提示点。

```python
prepared = prepare_redraw(src, mode="balanced")
auto = prepared.level()
fine = prepared.level(merge_distance=5)
limited = prepared.level(max_colors=48)
original = prepared.level(merge_distance=0)
```

- `mode` 决定哪些共边区域能合并。`balanced` 保护有墨线、明显暗槽和颜色差异的边界，`smooth` 更积极，`palette` 保留原分区。相同色号的离散区域仍然各点各的。
- `merge_distance` 是全图色号的 CIE Lab 欧氏距离阈值，默认 7，值越小保留越多色调。0 保留区域合并后各块的代表色。若要同时保留原分区，使用 `mode="palette"`。
- `max_colors` 是可选上限。无限制时，先从最大可见区域取色，再从离现有色号较远的颜色中按面积折算优先级，最后在原有色值中选择更接近组内加权均值的代表。保留色间距，限制最坏色差。设置较低的上限可能突破色差目标。设置很大的上限也不会强行凑齐色号。
- 对已经生成的、可信的冻结版固定线宽 SVG，可直接用 `level_from_svg(svg, rgb=rgb)` 或 `prepare_svg`。传入同尺寸 RGB 数组可复查弱边界。只接受本项目原始平面导出格式，路径为绝对 M/L/C/A/Z，原始编号为正整数。其他来源的 SVG 应先做格式转换与安全校验。

## 前端取数

| 字段 | 约定 |
| --- | --- |
| `id` | 按版本、SVG 几何与顺序、色号和填色生成。改名可续填，换配色隔离进度。 |
| `palette[]` | `id` 为从 1 连续编号的色号，`hex` 为填色，`count` 为目标数，`indices` 为 `regions` 的零基数组下标。 |
| `regions[]` | `id` 对应 `#fills path[data-region-idx]`，可跳号。可见底色为 0。`colorId` 对应色号，`members` 记录合并前的路径编号。 |
| `x,y,r,area` | SVG 坐标系的提示点、保守半径估计和可见面积估计。距离变换找初值，再按曲线细分轮廓、奇偶填充和遮挡顺序复核，给细缝和窄区重新找点。 |
| `autoRegions` | 本入口对零可见采样的路径移除点击编号，它们不计入进度，原始编号另存 `meta.excludedRegionIds`。因此该数组为空。 |
| `meta` | `sourceColorCount` 为共边合并后的 RGB 种数。`colorError` 含可见面积加权平均色差、最大色差和超过本次阈值的面积比例。 |

先选色号，再判断命中区的 `colorId`，每次只记录该块。提示、剩余数量和可选的整色填涂都可以从 `indices` 派生。渲染时用白底线稿加细辅助线，上色后隐藏辅助线，色块间保留各自的路径。Flutter 存档使用数组下标，导出时保留绘制顺序，用曲线渲染，用自适应细分的多边形验点。无法验证的孔洞和无法命中的块会使 Flutter 导出报错。

## 这次的对照

同一份双金毛重绘，含可见底色共 594 块，区块形状不随色数变化。色差针对本次压缩前的 552 种区域代表色，不衡量照片重绘或 SVG 描摹的误差。

| 色号数 | 仅使用一次的色号 | 平均 ΔE76 | 最大 ΔE76 |
| ---: | ---: | ---: | ---: |
| 24 | 0 | 2.50 | 23.40 |
| 36 | 2 | 2.14 | 15.46 |
| 48 | 9 | 1.98 | 10.55 |
| 64 自动 | 13 | 1.93 | 6.90 |
| 96 精细 | 22 | 1.08 | 4.93 |
| 552 聚类前 | 528 | 0 | 0 |

其余 10 张重绘有 4,977 个目标，自动配色为 19 至 135 色，12 个原始编号在 1,560 像素宽的归属图中没有可见采样。双金毛在 390×750 Flutter 测试画布上有 104 块提示半径小于 1 逻辑像素，312 块低于现有编号显示面积阈值。能精确定位和自动点完不代表用手指容易涂。

## 复测

从仓库根目录运行。需要本机已有的重绘文件、CairoSVG、OpenCV、NumPy、Pillow。首次使用缺少本地快照时，程序从 Git 版本 `74958cb` 还原并校验冻结引擎。浏览器测试还需要 Selenium 与本机 Chrome 驱动。

```powershell
python -B tool/svg_s2e/paint_level.py tool/svg_s2e/photo_bench/dog_ink/p04_redraw.png tool/svg_s2e/outputs/example.json --flutter tool/svg_s2e/outputs/example.flutter.json
python -B tool/svg_s2e/prepare_paint_levels.py --ten
flutter test --no-pub tool/svg_s2e/paint_level_flutter_test.dart
flutter test --no-pub --dart-define=PAINT_LEVEL_ID=dogs_24 tool/svg_s2e/paint_level_flutter_test.dart
Set-Location tool/svg_s2e
python -B -m unittest -v test_paint_level test_paint_merge test_paint_flutter test_paint_regions
python -B demo/smoke_paint.py --url http://<LAN_IP>:8788 --stage outputs/paint_levels/site --out outputs/paint_levels/proof_live
```

生成脚本仅写入 `outputs/paint_levels`。最后一条验证已发布的同版 QA 文件，检查实际网页点中对象、错色、续填、撤销、半涂、完成图和窄屏触摸。双金毛可用 `/qa/paint.html?level=dogs_auto` 与 `?level=dogs_fine` 直接对照。
