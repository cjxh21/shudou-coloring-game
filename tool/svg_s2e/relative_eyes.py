"""Offline, pixel-level eye regression checks for fixed portrait redraws.

Use only after vectorization. These hand labels never enter the game or fitter.
Run this file to inspect the matching completed SVGs under qa/.
"""

import json
from pathlib import Path

import cairosvg
import cv2
import numpy as np


# Screen left, then screen right. Bounds are half open in original PNG pixels.
EYES = {
    "mint": [(375, 145, 394, 154), (416, 134, 432, 143)],
    "p01": [(315, 480, 371, 498), (421, 478, 476, 495)],
    "p02": [(449, 242, 480, 255), (517, 243, 556, 256)],
    "guochao": [(420, 240, 441, 253), (468, 250, 495, 262)],
}

# Per eye, one dark iris interior and two sclera interiors (left, right).
# Integer (x, y) indices sample the pixel centered at (x + 0.5, y + 0.5).
_POINTS = {
    "mint": [
        ((385, 148), (380, 150), (390, 148)),
        ((423, 138), (418, 140), (427, 138)),
    ],
    "p01": [
        ((350, 490), (334, 491), (362, 493)),
        ((446, 486), (431, 491), (457, 488)),
    ],
    "p02": [
        ((466, 250), (458, 250), (474, 251)),
        ((532, 250), (525, 252), (541, 251)),
    ],
    "guochao": [
        ((432, 247), (426, 245), (438, 251)),
        ((480, 257), (473, 258), (486, 258)),
    ],
}


# Independently labeled on limited_4/redraw/*_flat.png before SVG scoring.
# Same box sizes as above except for p02's longer right eyelid.
LIMITED_EYES = {
    "mint": [(375, 145, 394, 154), (416, 135, 432, 144)],
    "p01": [(315, 480, 371, 498), (420, 477, 475, 494)],
    "p02": [(449, 242, 480, 255), (518, 243, 560, 256)],
    "guochao": [(419, 240, 440, 253), (468, 250, 495, 262)],
}

# Under the fixed white mask, mint's four sclera components have only
# 3, 2, 1 and 4 pixels respectively. In p02 the left sliver of each
# eye is a single pixel wide. Do not broaden the threshold or search
# nearby for a hit if the rendered position changes.
LIMITED_POINTS = {
    "mint": [
        ((384, 149), (380, 150), (390, 148)),
        ((421, 139), (418, 141), (425, 138)),
    ],
    "p01": [
        ((350, 489), (336, 491), (361, 491)),
        ((444, 485), (429, 489), (455, 487)),
    ],
    "p02": [
        ((465, 249), (458, 250), (472, 251)),
        ((532, 249), (525, 252), (541, 252)),
    ],
    "guochao": [
        ((432, 245), (426, 245), (438, 250)),
        ((481, 256), (473, 257), (485, 258)),
    ],
}


# Labeled on guided_4/redraw/*_flat.png alone, before SVG scoring.
# The eyes in p02 and guochao are taller than in the first set.
GUIDED_EYES = {
    "mint": [(375, 145, 395, 154), (416, 134, 434, 143)],
    "p01": [(316, 483, 372, 501), (421, 481, 476, 498)],
    "p02": [(449, 245, 480, 260), (519, 247, 558, 263)],
    "guochao": [(418, 239, 440, 256), (468, 250, 496, 262)],
}

GUIDED_POINTS = {
    "mint": [
        ((386, 148), (381, 151), (391, 149)),
        ((422, 138), (418, 141), (427, 139)),
    ],
    "p01": [
        ((348, 492), (336, 494), (363, 495)),
        ((447, 488), (432, 492), (458, 491)),
    ],
    "p02": [
        ((466, 253), (454, 254), (475, 255)),
        ((538, 255), (527, 256), (549, 257)),
    ],
    "guochao": [
        ((432, 245), (425, 245), (437, 251)),
        ((480, 255), (473, 257), (486, 258)),
    ],
}


# Independently labeled on direct_4/redraw/*_flat.png. All 16 sclera
# interiors have candidates under the original white mask.
DIRECT_EYES = {
    "mint": [(375, 145, 394, 154), (416, 134, 432, 143)],
    "p01": [(316, 480, 372, 498), (421, 477, 476, 495)],
    "p02": [(450, 242, 480, 258), (518, 243, 558, 261)],
    "guochao": [(420, 240, 441, 256), (468, 250, 495, 262)],
}

DIRECT_POINTS = {
    "mint": [
        ((383, 148), (380, 151), (390, 148)),
        ((421, 138), (418, 141), (426, 138)),
    ],
    "p01": [
        ((348, 488), (333, 492), (362, 492)),
        ((444, 486), (429, 489), (458, 487)),
    ],
    "p02": [
        ((465, 249), (457, 251), (475, 253)),
        ((532, 250), (524, 254), (544, 253)),
    ],
    "guochao": [
        ((433, 246), (427, 245), (438, 253)),
        ((481, 255), (472, 257), (485, 258)),
    ],
}


# Labeled on poster_4/redraw/*_flat.png alone. Boxes grow to include the
# enlarged sclera. The two white marks are already 4-connected in both
# mint eyes, both p02 eyes and the screen-right p01 eye.
POSTER_EYES = {
    "mint": [(375, 144, 396, 162), (414, 133, 434, 151)],
    "p01": [(315, 480, 371, 502), (420, 477, 475, 497)],
    "p02": [(447, 237, 479, 264), (515, 240, 555, 266)],
    "guochao": [(420, 240, 442, 256), (468, 250, 495, 264)],
}

POSTER_POINTS = {
    "mint": [
        ((386, 150), (378, 153), (393, 151)),
        ((423, 140), (417, 143), (430, 140)),
    ],
    "p01": [
        ((349, 490), (331, 494), (361, 493)),
        ((443, 488), (427, 491), (456, 488)),
    ],
    "p02": [
        ((465, 250), (451, 250), (475, 255)),
        ((531, 251), (519, 249), (547, 255)),
    ],
    "guochao": [
        ((433, 248), (426, 246), (439, 252)),
        ((480, 255), (473, 258), (486, 259)),
    ],
}


# Labeled on natural_4/redraw/*_flat.png alone. In mint and p02 no
# sclera pixels pass the original white test. A dark sample on mint's
# narrow lid only tests the visible dark mark, not a distinct iris.
NATURAL_EYES = {
    "mint": [(374, 145, 394, 154), (416, 134, 432, 143)],
    "p01": [(315, 480, 371, 498), (421, 478, 476, 495)],
    "p02": [(449, 242, 480, 255), (517, 243, 560, 256)],
    "guochao": [(420, 240, 441, 253), (468, 250, 495, 262)],
}

NATURAL_POINTS = {
    "mint": [
        ((384, 148), None, None),
        ((423, 137), None, None),
    ],
    "p01": [
        ((349, 488), (337, 490), (363, 492)),
        ((443, 485), (428, 490), (452, 487)),
    ],
    "p02": [
        ((465, 248), None, None),
        ((532, 248), None, None),
    ],
    "guochao": [
        ((432, 246), (427, 246), (438, 250)),
        ((478, 254), (473, 256), (485, 257)),
    ],
}


def _labels(name, *variants):
    selected = [(boxes, marks) for enabled, boxes, marks in variants if enabled]
    if len(selected) > 1:
        raise ValueError("Choose only one redraw set")
    boxes, marks = selected[0] if selected else (EYES, _POINTS)
    return boxes[name], marks[name]


def _masks(crop):
    low, high = crop.min(axis=2), crop.max(axis=2)
    return {"dark": high <= 110, "white": (low >= 180) & (high - low <= 40)}


def _white_connected(mask, box, points):
    """Four-connectivity within the eye. Both marks must be present."""
    x0, y0 = box[:2]
    if None in points:
        return None
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    left, right = (labels[y - y0, x - x0] for x, y in points)
    if not left or not right:
        return None
    return bool(left == right)


def _eye_score(rgb, rendered, box, points, *, report_white=False):
    x0, y0, x1, y1 = box
    a, b = (img[y0:y1, x0:x1] for img in (rgb, rendered))
    source, target = _masks(a), _masks(b)
    scores = {"box": box, "rgbMae": float(cv2.absdiff(a, b).mean()), "points": []}
    for kind in ("dark", "white"):
        intersection = np.count_nonzero(source[kind] & target[kind])
        union = np.count_nonzero(source[kind] | target[kind])
        scores[kind + "IoU"] = 100.0 * intersection / union if union else 0.0
        scores[kind + "Kept"] = 0
        scores[kind + "Total"] = 0
    for i, point in enumerate(points):
        kind = "dark" if i == 0 else "white"
        if point is None and kind == "white":
            scores["points"].append({
                "xy": None, "kind": kind, "kept": None, "source": None, "rendered": None,
            })
            continue
        x, y = point
        if not (x0 <= x < x1 and y0 <= y < y1 and source[kind][y - y0, x - x0]):
            raise ValueError(f"Invalid {kind} reference at {(x, y)}. Check PNG and labels.")
        kept = bool(target[kind][y - y0, x - x0])
        scores[kind + "Total"] += 1
        scores[kind + "Kept"] += int(kept)
        scores["points"].append({
            "xy": (x, y), "kind": kind, "kept": kept,
            "source": rgb[y, x].tolist(), "rendered": rendered[y, x].tolist(),
        })
    if report_white:
        whites = points[1:]
        scores["whiteMissingSource"] = whites.count(None)
        scores["whiteLost"] = scores["whiteTotal"] - scores["whiteKept"]
        scores["sourceWhiteConnected"] = _white_connected(source["white"], box, whites)
        scores["renderedWhiteConnected"] = _white_connected(target["white"], box, whites)
    return scores


def audit(
    name: str,
    rgb: np.ndarray,
    svg: str,
    *,
    limited: bool = False,
    guided: bool = False,
    direct: bool = False,
    poster: bool = False,
    natural: bool = False,
) -> dict:
    """Compare a native-size RGB redraw with the SVG rendered on white.

    Select at most one alternate set (limited, guided, direct, poster, natural).
    In natural reports, whiteMissingSource counts unlabelable positions.
    They have kept=None and are excluded from whiteTotal and whiteLost.
    White connectivity is null unless both sampled pixels are white.
    Where whiteTotal is zero, omit the white IoU from retention summaries.
    Kept/Total count the labeled pixels retaining their class at exactly the
    same position. Dark means max RGB <= 110. White requires min RGB >= 180
    and channel spread <= 40, to exclude skin. IoU (%) compares whole masks
    inside each box (including lashes and glints). RGB MAE is on 0..255.
    Average each metric equally across eyes. Visible color cannot establish
    that a white pixel belongs to a separately tappable shape.
    """
    if rgb.shape != (1248, 832, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected an original 832x1248 uint8 RGB QA image")
    boxes, points = _labels(
        name,
        (limited, LIMITED_EYES, LIMITED_POINTS),
        (guided, GUIDED_EYES, GUIDED_POINTS),
        (direct, DIRECT_EYES, DIRECT_POINTS),
        (poster, POSTER_EYES, POSTER_POINTS),
        (natural, NATURAL_EYES, NATURAL_POINTS),
    )
    png = cairosvg.svg2png(
        bytestring=svg.encode("utf-8"), output_width=rgb.shape[1],
        output_height=rgb.shape[0], background_color="white",
    )
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    rendered = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    eyes = [_eye_score(rgb, rendered, box, marks, report_white=natural)
            for box, marks in zip(boxes, points, strict=True)]
    result = {"eyes": eyes}
    for key in ("darkKept", "darkTotal", "whiteKept", "whiteTotal"):
        result[key] = sum(eye[key] for eye in eyes)
    if natural:
        for key in ("whiteMissingSource", "whiteLost"):
            result[key] = sum(eye[key] for eye in eyes)
    for key in ("rgbMae", "darkIoU", "whiteIoU"):
        result[key] = sum(eye[key] for eye in eyes) / len(eyes)
    return result


if __name__ == "__main__":
    qa = Path(__file__).with_name("qa")
    results = {}
    for key in EYES:
        stem = "style_guochao" if key == "guochao" else f"portraits_{key}_after"
        png_name = stem + ("_flat.png" if key == "guochao" else ".png")
        image = cv2.cvtColor(cv2.imread(str(qa / png_name)), cv2.COLOR_BGR2RGB)
        results[key] = audit(key, image, (qa / f"{stem}.svg").read_text(encoding="utf-8"))
    print(json.dumps(results, indent=2))
