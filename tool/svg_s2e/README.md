# 涂色页的 SVG 矢量化与往返测试

继续开发、从压缩上下文接手或安排协作时先读 [矢量化开发约定](AGENTS.md)。独立探索者只读约定，在提交初始候选前不读本页和历史实现。

在 `tool/svg_s2e` 下运行。依赖 Python 3.10+、NumPy、OpenCV、Pillow、CairoSVG 和 Cairo。原评测器的独立负例自检另用 vtracer。

## 生成可填色 SVG

```powershell
$python = 'C:\ProgramData\miniconda3\python.exe'
& $python roundtrip_svg_engine.py roundtrip_bench/track_b/png_512/b02_bezier_petals.png --track B --stroke-mode fixed --stroke-width 1.6 -o outputs/petals.svg --json
```

- 游戏素材用 `fixed`。每个区域有独立的 `data-region-idx` 和显式闭合的 `path`，嵌套区域通过 `evenodd` 挖孔。描边带 `non-scaling-stroke`。只隐藏 `#fills` 就能查看线稿。区域编号只在当前 SVG 内有效。
- 往返测试用 `scaled`。按图像估计线宽，随图缩放。完整轮廓可以通过 `use` 复用，内层颜色按包含关系覆盖外层。直线封口可借用 SVG 的隐式填充闭合规则。该模式适合预览，独立命中测试请用 `fixed`。
- `--track A` 处理黑白线稿，`--track B` 处理带填色的图。自动检测基于饱和度，灰色填色图请显式选 B。真实 H3 图另有 `profile="h3"` 分割参数，见 `deploy_roundtrip_h3.py`。

## 计算过程

1. 对填色图，`planar_svg.py` 从低梯度色块内部出发，扩展到墨线与相邻色块的分界。H3 输入由 `h3_partition.py` 额外检测暗色实心区域与狭窄亮部。
2. `planar_graph.py` 在像素角点建立半边，压缩度为 2 的链。正负编号表示同一条边的两个方向。面沿右侧遍历，外圈和孔洞方向相反。
3. 沿法线测墨线中心与宽度，按实际落笔区间切分边，共用交点。`planar_fit.py` 对每条边只拟合一次，选择直线、椭圆弧或三次贝塞尔。反向使用时交换控制点或翻转圆弧扫向。只在剩余墨线里找眉毛等开放笔画。
4. 短边合并前先对整个闭环拟合圆，保留被辐条分段的轮毂。圆环在交点处按共享端点切成弧。仅当原图能测到两笔之间的亮缝时，才拆开错误粘连的内外圆。四角都有相切圆弧证据时，才把外框拟合为圆角矩形。
5. 纯线稿复用 `centerline_svg.py` 的骨架和链提取。沿法线细化线心后调用同一个几何拟合器。

## 验证和预览

```powershell
& $python -m unittest -v test_planar_graph test_eye_quality test_roundtrip_diagnostics
& $python run_roundtrip_bench.py --variant all
& $python eye_quality.py
& $python curve_stress.py --variant all
& $python deploy_roundtrip_h3.py --out-dir outputs/planar_post_check
```

原有的 24 张线稿和 6 张填色图保持不变。新增鹈鹕骑自行车、海底章鱼、蒸汽火车和 5 张曲线专项图。38 张图各有 512、1024、512 加噪三种输入，共 114 次 SVG → PNG → SVG。矢量化只读取 PNG，生成完毕后才与原始 SVG 比较。单独跑填色组可用 `--res png_512 --track track_b`，面板保留另一轨结果。日常验证不需要重建数据。只更新新增样本的 PNG 和清单可运行 `& $python roundtrip_bench/build_dataset.py --extensions-only`。

[本机面板](http://127.0.0.1:8788/) 和 [Tailscale 面板](http://<LAN_IP>:8788/) 读取同一套结果。可直达 [眼睛](http://<LAN_IP>:8788/#roundtrip/b04_eye_nested) 和 [鹈鹕骑自行车](http://<LAN_IP>:8788/#roundtrip/b07_pelican_bicycle)。默认保留 SVG 原始线宽，放大和拖动时同步对照三张图。旧清单使用绝对路径，搬迁整个目录后需更新清单的根路径。

### 如何看指标

- **段数**同时显示评测器统计的总段数、原图总段数和还原后墨线段数。填色路径也会增加总段数。一条曲线被多个交点分段后，可能仍然是同一段圆弧。
- **拟合**看原始线稿 IoU，再看统一线宽下的双向距离。后者在 512 像素画布上以 2 倍分辨率渲染，保留遮挡关系。P95 取两个方向的第 95 百分位中较大者。距离超过 2 像素的原图墨线占比为漏笔率，反向为多笔率。
- **闭合**分别检查填色路径和渲染后墨线围出的区域。复用开放路径的填色只有在直线封口被实际描边覆盖时才计作闭合。闭合路径数无法判断是否多分出小块，须对照原图闭环数。骨架端点数对抗锯齿和交点很敏感。
- **待复核**在闭环或端点数变化、存在未闭合填色、P95 超过 1 像素、最大偏差超过 4 像素、多笔或漏笔超过 1% 时显示。原评测器的 PASS 标准保持不变。
- **专项回归**通过 `eye_quality.py` 在 4 倍渲染下检查眉尾多线、眉弧和眼皮折痕的平滑度、虹膜、高光和圆角等 17 项。`curve_stress.py` 复用 B10–B14 的真值，额外检查框内中心线、探针颜色和闭环数。两项专项测试失败会返回非零状态。

默认批量结果在 `outputs/roundtrip_eval`、`outputs/curve_stress`，面板补充数据在 `qa/roundtrip_metrics_*.json`。H3 脚本从本机 `outputs/<id>/<id>_h3_outlined.png` 读取四张输入。去掉 `--out-dir` 会更新 H3 预览。三个批处理脚本都支持 `--out-dir` 隔离输出。生成结果和本机 H3 输入未纳入 Git。

## 这次复测的边界

| 输入 | 线稿通过 | 填色通过 | 线稿平均 IoU | 填色平均 CIEDE2000 | 曲线附加测试 | 待复核 |
|---|---:|---:|---:|---:|---:|---:|
| 512 | 24/24 | 14/14 | 0.9707 | 0.491 | 5/5 | 11/38 |
| 1024 | 24/24 | 14/14 | 0.9779 | 0.483 | 5/5 | 10/38 |
| 512 加噪 | 24/24 | 14/14 | 0.9666 | 0.805 | 5/5 | 11/38 |

114 次转换中有 32 次触发复核。以 512 版为例，眼睛通过 17 项局部检查，栅格闭环数一致，但骨架端点数仍有差异。鹈鹕的 103 个填色区域全部闭合，墨线渲染后却围出 104 个区域，原图为 101 个。加噪组的小区域平均保留率为 98.31%。这些测试不能保证任意曲线无自交。

H3 的 PASS 只覆盖线稿层和 SVG 结构。完整彩色图的原始检查在薄荷绿人像、小狗和星空上仍报告细长暗色填充。请同时检查 `outputs/roundtrip_h3_deploy_summary.json` 中的 `eval_is_single_stroke`、眼口细节和放大图。对比旧版时统一使用 `ciede2000_mean`，旧的 `de_lab_vs_h3` 只是近似值。
