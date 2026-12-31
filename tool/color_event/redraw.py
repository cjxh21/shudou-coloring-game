"""Local H3 redraw adapter. Only the normalized photo and a server-owned prompt enter ComfyUI."""

import io
import json
import math
import os
import tempfile
import time
import uuid
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

import websocket
from PIL import Image


def _prompt() -> str:
    # Re-read for each job so a prompt edit never changes an in-flight drawing.
    path = Path(os.getenv("COLOR_PROMPT_FILE", Path(__file__).with_name("prompt.txt")))
    prompt = path.read_text(encoding="utf-8-sig").strip()
    if not 1 <= len(prompt) <= 6000:
        raise ValueError("Invalid redraw prompt length")
    return prompt


def _prepare(source: Path, stream) -> tuple[int, int]:
    with Image.open(source, formats=["JPEG"]) as photo:
        if max(photo.size) > 1600:
            raise ValueError("Photo exceeds normalized input limit")
        image = photo.convert("RGB")
    # H3 scales the reference's short side up to 1024 even for a panorama.
    # Pad extreme ratios instead of exhausting GPU memory or cropping the subject.
    half = (max(image.size) + 1) // 2
    if min(image.size) < half:
        padded = Image.new("RGB", tuple(max(side, half) for side in image.size), "white")
        padded.paste(image, ((padded.width - image.width) // 2, (padded.height - image.height) // 2))
        image = padded
    image.info.clear()
    image.save(stream, format="PNG", compress_level=1)
    scale = math.sqrt(1_000_000 / (image.width * image.height))
    return tuple(round(side * scale / 32) * 32 for side in image.size)


def _workflow(name: str, size: tuple[int, int], prompt: str) -> dict:
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    return {
        "1": node("UNETLoader", unet_name="minimax_h3_image_pruned_w4a8.safetensors",
                  weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
                  type="minimax", device="default"),
        "3": node("VAELoader", vae_name="minimax_h3_image_vae_fp16.safetensors"),
        "11": node("LoadImage", image=f"{name} [temp]"),
        "4": node("MiniMaxH3ImageConditioning", clip=["2", 0], vae=["3", 0],
                  prompt=prompt, width=size[0], height=size[1], **{"images.image_1": ["11", 0]}),
        "5": node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": node("KSampler", model=["1", 0], positive=["4", 0], negative=["5", 0],
                  latent_image=["4", 1], seed=42, steps=6, cfg=1.0, sampler_name="euler",
                  scheduler="simple", denoise=1.0),
        "7": node("VAEDecode", samples=["6", 0], vae=["3", 0]),
        # This output node returns the full PNG over our private socket, never a gallery file.
        "8": node("SaveImageWebsocket", images=["7", 0]),
    }


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Redraw timed out")
    return seconds


def _receive(ws, job: str, deadline: float) -> bytes:
    saving = False
    while True:
        ws.settimeout(_remaining(deadline))
        msg = ws.recv()
        if not msg:
            raise RuntimeError("ComfyUI disconnected")
        if isinstance(msg, bytes):
            # ComfyUI binary header: PREVIEW_IMAGE=1, PNG=2 (big-endian uint32).
            if saving and msg.startswith(b"\x00\x00\x00\x01\x00\x00\x00\x02"):
                if len(msg) > 8 * 1024 * 1024:
                    raise ValueError("Oversized redraw")
                return msg[8:]
            continue
        event = json.loads(msg)
        data = event.get("data", {})
        if data.get("prompt_id") != job:
            continue
        if event["type"] in ("execution_error", "execution_interrupted"):
            raise RuntimeError("ComfyUI redraw failed")
        if event["type"] == "executing":
            saving = data.get("node") == "8"
            if data.get("node") is None:
                raise RuntimeError("Missing redraw")


def _generate(graph: dict, deadline: float) -> bytes:
    url = urlsplit(os.getenv("COLOR_COMFY_URL", "http://127.0.0.1:8188"))
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("Expected a local ComfyUI URL")
    port = url.port or 80
    client = str(uuid.uuid4())
    socket = websocket.create_connection(
        f"ws://127.0.0.1:{port}/ws?clientId={client}",
        timeout=min(5, _remaining(deadline)), http_no_proxy=["*"], redirect_limit=0,
    )
    with closing(socket):
        with closing(HTTPConnection("127.0.0.1", port, timeout=min(15, _remaining(deadline)))) as http:
            payload = json.dumps({"client_id": client, "prompt": graph})
            http.request("POST", "/prompt", payload, {"Content-Type": "application/json"})
            response = http.getresponse()
            if response.status != 200:
                raise RuntimeError("ComfyUI rejected the workflow")
            job = json.loads(response.read(65536))["prompt_id"]
        return _receive(socket, job, deadline)


def redraw(source: Path, dest: Path) -> None:
    """Turn one normalized JPEG into a metadata-free RGB PNG via local ComfyUI."""
    if os.getenv("COLOR_REDRAW_ENABLED", "1") != "1":
        raise RuntimeError("Redraw is disabled")
    timeout = int(os.getenv("COLOR_REDRAW_TIMEOUT", "240"))
    if not 1 <= timeout <= 600:
        raise ValueError("Invalid redraw timeout")
    deadline = time.monotonic() + timeout
    prompt = _prompt()
    root = Path(os.getenv("COLOR_COMFY_ROOT", "D:/ai/ComfyUI"))
    # Windows requires closing the temporary input before the other process reads it.
    with tempfile.NamedTemporaryFile(dir=root / "temp", prefix="color_", suffix=".png",
                                     delete_on_close=False) as ref:
        size = _prepare(source, ref)
        ref.close()
        data = _generate(_workflow(Path(ref.name).name, size, prompt), deadline)
    with Image.open(io.BytesIO(data), formats=["PNG"]) as result:
        if result.size != size:
            raise ValueError("Unexpected redraw dimensions")
        output = result.convert("RGB")
        output.info.clear()
        output.save(dest, format="PNG")
