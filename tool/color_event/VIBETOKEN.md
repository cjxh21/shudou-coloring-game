# Seedream 5.0 Flash 图像生成工具

从仓库根目录运行。需要 Python 3.12 及 `tool/color_event/requirements.txt` 里的 Pillow。当前 Web 试用部署通过 VibeToken 调用 Seedream 5.0 Flash。独立命令与云端服务均不依赖 ComfyUI。

## 配置

程序优先读取当前进程的 `VIBETOKEN_API_KEY`。Windows 也可以运行一次下方脚本，在掩码提示中粘贴密钥。它会把密钥保存在当前用户的 `%LOCALAPPDATA%\minigame-ios\vibetoken.dpapi`。换密钥时重新运行脚本。启动服务的 Windows 账号需要能读取这份配置。

```powershell
& .\tool\color_event\set_vibetoken_key.ps1
```

## 生成一张图片

以下两条命令各自发起一次计费任务。选择一条运行，输出路径应是新文件。文生图与单张参考图共用 `bytedance/seedream-5.0-flash`。参考图会发送给 VibeToken 及其模型服务，只用已获授权的非私密素材。

```powershell
$python = 'C:\ProgramData\miniconda3\python.exe'
& $python -B tool/color_event/vibetoken_image.py --prompt '白底上的橙色纸飞机，黑色细轮廓，大块纯色' --out build/seedream/plane.png
& $python -B tool/color_event/vibetoken_image.py --reference tool/svg_s2e/photo_bench/codex_10/p04_original.jpg --prompt-file tool/svg_s2e/photo_bench/dog_prompt/prompt.txt --aspect-ratio 2:3 --out build/seedream/dogs.png
```

- 默认 `--size 2K`、`--aspect-ratio auto`、`--timeout 240`（秒）。支持 1K、1.5K 和 2K。输入 JPG、PNG 或 WebP，输出 RGB PNG。
- 每次提交前检查公开目录。单张报价高于 0.12 元或查不到时停止。这个检查不能锁定平台结算价。实际扣费见 `cost_CNY`，暂未结算时显示 `pending`。
- 记录命令开头的 `request_id`。超时或下载失败时，用下面的命令找回已有任务。它只发 GET，不会再次生成。直接重跑生成命令会发起新任务。平台文档说明生成图保留 7 天。

```powershell
& $python -B tool/color_event/vibetoken_image.py --resume '替换为原请求的UUID' --out build/seedream/recovered.png
```

## 验证数字填色流程

本地测试需要现有的矢量化依赖、Chrome 和试玩关卡。下面的回放脚本用下载过的结果代替平台网络响应，运行真实上传、重绘适配器、矢量化、触控填色、导出及重玩。使用自动分配的本机端口，不会再次生图。

```powershell
& $python -B -m unittest -v tool.color_event.test_vibetoken_image
& $python -B tool/color_event/smoke_vibetoken.py --reference tool/svg_s2e/photo_bench/codex_10/p04_original.jpg --result tool/svg_s2e/photo_bench/seedream_flash/gallery/p04.png --out build/seedream/smoke
```

## Web 游戏的试用配置

运行方式见 [README](README.md)。未设置 `COLOR_ALLOW_CLOUD=1` 的开发进程沿用 H3。开启云端后自动选择 `vibetoken_image:redraw`，照片发送前逐张确认。Web 新上传使用 `prompt_seedream_fidelity.txt`、1K 和最接近原图的宽高比。若覆盖 `COLOR_PROMPT_FILE`，请同时指定与提示词匹配的矢量化引擎。显式设为 `tool.svg_s2e.flat_game:build_level` 时使用旧版 `prompt_seedream_flat.txt`，设为 `tool.svg_s2e.paint_level:build_level` 时使用 `prompt_seedream.txt`。本地分区失败会复用同一张重绘，不自动重试生图。用户主动重试仍需确认并可能计费。

`COLOR_CLOUD_LIMIT` 必须是正整数。单个部署的累计尝试次数写入 `build/color_event_cloud.sqlite3`。工作线程在重绘前原子占用一次，重启不清零，失败或超时也保守计入。只记录次数。用尽后仍可试玩和导出。命令行单独生图不经过 Web 限额。

[模型参数](https://docs.vibetoken.cn/zh/bytedance-seedream-5-0-flash-api/text-to-image) · [图像 API](https://docs.vibetoken.cn/zh/api-reference/images) · [任务找回](https://docs.vibetoken.cn/zh/essentials/idempotency)
