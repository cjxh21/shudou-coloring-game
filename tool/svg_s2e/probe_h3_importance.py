"""Probe local ComfyUI H3 importance maps on one existing *_flat.png redraw."""
import argparse
import io
import json
import os
import sys
import tempfile
import time
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tool.color_event import redraw

TEMP = Path("D:/ai/ComfyUI/temp")
URL = "http://127.0.0.1:8188"
PROMPTS = {
    "heat": """Create a visual attention heatmap of <Picture 1>. The image is a pure smooth heat field representing how much local detail must be preserved for a viewer to recognize the scene. Keep the exact original spatial layout.
Paint soft round red hot spots over the most meaningful details, centered on faces, eyes and readable words. Every eye and nose must be inside a hot area, whatever its original color. Use orange and yellow for distinctive accessories and gestures. Fade to green and blue across ordinary clothing or fur, deep navy over unimportant empty spaces, floor, distant objects and repeating background textures.
Only the heatmap, without the original image underneath. Smooth overlapping gradients, no hard outlines, no edges or fine texture, no text or color bar, no legend.""",
    "gray": """Repaint <Picture 1> as a precise, pixel-aligned grayscale importance mask for a paint-by-number illustrator. Output ONLY a flat grayscale label map. Keep the exact framing, scale, silhouettes, positions and proportions of the input. Each visible surface becomes one solid gray patch. The shade means importance to preserve when simplifying, independent of the input brightness.
Pure WHITE (255): small identity-critical features of the main subjects such as eyes, nose, mouth, key facial features, distinct markings, important accessories and their lettering.
LIGHT GRAY (170): the rest of each main person or animal, clothing, main props and objects they interact with.
DARK GRAY (85): secondary objects useful for understanding the scene.
Pure BLACK (0): all distant background, floors, walls, repeating patterns, visual noise and tiny background decorations.
Use exactly these four neutral gray values, with sharp filled shapes, no borders, no shading, no texture or lighting. Remove all original colors and photographic details. Do not draw text, numbers, labels, legends, frames or separate panels.""",
    "mask": """Transform <Picture 1> into a flat false-color semantic segmentation mask. Match the input geometry exactly. Use just three distinct solid colors.
RED (#ff0000) = all the heads of people or animals, including eyes, hair, ears and muzzle, plus hands or paws and meaningful lettering on the main subject. Fill each whole head solid red.
GREEN (#00ff00) = the rest of the main subjects' bodies and clothing, their accessories and objects they use.
BLACK (#000000) = every other pixel, including background, scenery, floor, wall, decorations, shadows and reflections.
Completely replace all original colors, shading and patterns. No internal edges, no texture, no outlines, no lighting, no writing, no legend. Output one full-bleed segmentation map.""",
}


def require_idle():
    if os.getenv("COLOR_COMFY_URL", URL).rstrip("/") != URL:
        raise ValueError(f"This probe only supports {URL}")
    with closing(HTTPConnection("127.0.0.1", 8188, timeout=5)) as http:
        http.request("GET", "/queue")
        response = http.getresponse()
        if response.status != 200:
            raise RuntimeError("Cannot check ComfyUI queue")
        queue = json.load(response)
    if queue.get("queue_running") != [] or queue.get("queue_pending") != []:
        raise RuntimeError("ComfyUI queue is not idle")


def probe(image: Path, out: Path, mode: str):
    if not image.name.endswith("_flat.png") or not image.is_file():
        raise ValueError("Expected an existing *_flat.png redraw")
    stem = image.name.removesuffix("_flat.png")
    folder = out / mode
    dest, timing = folder / f"{stem}.png", folder / f"{stem}.time"
    prompt_file = folder / "prompt.txt"
    prompt = PROMPTS[mode]
    for path in (dest, timing):
        if path.exists():
            raise FileExistsError(path)
    if prompt_file.exists() and prompt_file.read_text(encoding="utf-8") != prompt:
        raise FileExistsError(prompt_file)

    with Image.open(image, formats=["PNG"]) as src:
        size = tuple(round(side / 32) * 32 for side in src.size)
        if min(size) == 0:
            raise ValueError("Input is too small")
        rgb = src.convert("RGB")
    rgb.info.clear()
    require_idle()
    with tempfile.NamedTemporaryFile(dir=TEMP, prefix="roi_", suffix=".png",
                                     delete_on_close=False) as ref:
        rgb.save(ref, format="PNG", compress_level=1)
        ref.close()
        graph = redraw._workflow(Path(ref.name).name, size, prompt)
        start = time.monotonic()
        data = redraw._generate(graph, start + 240)
        elapsed = time.monotonic() - start
    with Image.open(io.BytesIO(data), formats=["PNG"]) as result:
        if result.size != size:
            raise ValueError("Unexpected H3 dimensions")
        result.verify()
    folder.mkdir(parents=True, exist_ok=True)
    if not prompt_file.exists():
        with prompt_file.open("x", encoding="utf-8", newline="\r\n") as f:
            f.write(prompt)
    with dest.open("xb") as f:
        f.write(data)
    with timing.open("x", encoding="ascii") as f:
        f.write(f"{elapsed:.2f}")
    print(f"{dest}  {size[0]}x{size[1]}  {elapsed:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=PROMPTS, required=True)
    args = parser.parse_args()
    probe(args.image, args.out, args.mode)
