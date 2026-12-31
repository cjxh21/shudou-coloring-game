"""Offline comparison of a flat RGB redraw and its completed game SVG."""

import cairosvg
import cv2
import numpy as np


def _images(rgb, svg):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a nonempty HxWx3 uint8 RGB image")
    height, width = rgb.shape[:2]
    png = cairosvg.svg2png(
        bytestring=svg.encode("utf-8"), output_width=width, output_height=height,
        background_color="white",
    )
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    rendered = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    size = (768, max(1, round(height * 768 / width)))
    return tuple(cv2.resize(im, size, interpolation=cv2.INTER_AREA)
                 for im in (rgb, rendered))


def _edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1)
    return cv2.Canny(blurred, 30, 75, L2gradient=True)


def _near(edges):
    if not cv2.countNonZero(edges):
        return np.zeros_like(edges, dtype=bool)
    return cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 5) <= 2


def _coverage(edges, near):
    count = cv2.countNonZero(edges)
    if not count:
        return 100.0  # No edges in this direction to miss.
    return 100.0 * int(np.count_nonzero(near[edges != 0])) / count


def _scores(rgb, svg, boxes):
    original, rendered = _images(rgb, svg)
    source, target = _edges(original), _edges(rendered)
    near_source, near_target = _near(source), _near(target)
    difference = cv2.absdiff(original, rendered)
    return {
        key: {
            "edgeRecall": _coverage(source[roi], near_target[roi]),
            "edgePrecision": _coverage(target[roi], near_source[roi]),
            "rgbMae": float(difference[roi].mean()),
        }
        for key, roi in boxes.items()
    }


def measure(rgb: np.ndarray, svg: str) -> dict[str, float]:
    """Score edges within 2 px (%) and RGB MAE (0–255) at 768 px width.

    Recall starts from the redraw, precision from the SVG. An empty edge
    set scores 100 in its own direction, so two edgeless images agree.
    """
    return _scores(rgb, svg, {"full": np.s_[:, :]})["full"]


def measure_regions(rgb: np.ndarray, svg: str, boxes: dict[str, tuple[int, int, int, int]]):
    """Inspect named features in half-open (left, top, right, bottom) input pixels.

    Score only the requested pixels, but detect and match edges in the full
    image so a crop border cannot create artificial edges or hide a near miss.
    """
    height, width = rgb.shape[:2]
    rows = max(1, round(height * 768 / width))
    regions = {}
    for name, (left, top, right, bottom) in boxes.items():
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Invalid bounds for {name}")
        x0, x1 = round(left * 768 / width), round(right * 768 / width)
        y0, y1 = round(top * rows / height), round(bottom * rows / height)
        if x0 == x1 or y0 == y1:
            raise ValueError(f"{name} is too small at evaluation resolution")
        regions[name] = np.s_[y0:y1, x0:x1]
    return _scores(rgb, svg, regions)
