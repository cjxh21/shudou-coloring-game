#!/usr/bin/env python3
"""Check the three b04 eye exports, independently of the vectorizer.

Compare visible ink at 4x with a common thin pen. All errors refer to the
512 px viewBox, including when the input was 1024 px. Color checks use the
actual rendered SVG, including its stroke widths and occlusion.
"""
from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cairosvg
import cv2
import numpy as np

from roundtrip_bench import evaluate_roundtrip as ev

HERE = Path(__file__).resolve().parent
NAME = "b04_eye_nested.svg"
GT = HERE / "roundtrip_bench" / "track_b" / "svg" / NAME
VARIANTS = ("png_512", "png_1024", "png_512_noisy")
SCALE = 4
SIZE = SCALE * 512

# Each limit is per feature. Long straight sides cannot conceal a poor corner,
# and the two small glints are tested separately from the much larger iris.
LIMITS = {
    "tail_open_paths": 0,
    "tail_max": 2.0,
    "brow_p95": 1.0,
    "brow_kink": 1.0,
    "crease_p95": 1.0,
    "crease_kink": 1.0,
    "lids_p95": 1.25,
    "lid_iris_max": 0.50,
    "corners_p95": 0.75,
    "iris_p95": 0.75,
    "pupil_p95": 1.0,
    "glint1_p95": 0.75,
    "glint2_p95": 0.75,
    "glint1_area_error": 0.20,
    "glint2_area_error": 0.20,
    "glint_intrusion": 0.75,
    # Also gate the unmodified render. Use the line-art benchmark's 0.70
    # minimum IoU, and allow at most one full reference stroke of displacement.
    "visible_ink_iou_loss": 0.30,
    "extra_ink_max_px": 3.0,
    "missing_ink_max_px": 3.0,
}


def ink(svg: Path):
    root = ET.parse(svg).getroot()
    fills = root.find("./*[@id='fills']")
    if fills is not None:
        # Copies of #ink paths in the older two-group format have no pen
        # of their own. Layered paths, however, both fill and outline the
        # shape. Their white interiors still occlude the lower ink.
        for child in list(fills):
            if ev.local_tag(child.tag) == "use":
                fills.remove(child)
    units = ev.get_viewbox(root)[2] / 512
    extra = 0

    def visit(node, parent_paint):
        nonlocal extra
        paint = ev.get_effective_paint(node, parent_paint)
        if ev.local_tag(node.tag) not in ev.GEOM_TAGS:
            for child in node:
                visit(child, paint)
            return
        node.attrib.pop("style", None)
        # Later filled GT objects occlude earlier strokes, e.g. the pupil
        # underneath a highlight. Retain their silhouette as a white mask.
        node.set("fill", "none" if paint.get("fill") == "none" else "white")
        if not ev.is_dark_rgb(ev.parse_color(paint.get("stroke"))) or ev.parse_float(
            paint.get("stroke-width"), 1
        ) <= 0:
            node.set("stroke", "none")
            return
        node.set("stroke", "black")
        node.set("stroke-width", str(2 * units / SCALE))
        node.attrib.pop("vector-effect", None)
        for d in re.findall(r"[Mm][^Mm]*", node.get("d", "")):
            if d.strip().upper().endswith("Z"):
                continue
            parts, _ = ev._parse_path_segments(d)
            if parts:
                x, y = np.array([parts[0]["p0"], parts[-1]["p1"]]).T / units
                if np.all((x > 390) & (x < 455) & (y > 126) & (y < 165)):
                    extra += 1

    visit(root, {})
    raw = cairosvg.svg2png(bytestring=ET.tostring(root), output_width=SIZE,
                          output_height=SIZE, background_color="white")
    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE) < 128
    return mask, extra


def distance(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) / SCALE


def kink(reference, predicted, gt_path, cubic):
    """Excess second difference of line height over 6 px on either side.

    Use the known cubic only to select a narrow band around the correct ink
    in each column. Measure both heights from the rendered centerlines.
    """
    values = np.array(re.findall(r"-?[\d.]+", gt_path.get("d")), float).reshape(-1, 2)
    p = values[3*cubic:3*cubic+4]
    if p[0, 0] > p[-1, 0]:
        p = p[::-1]
    t = np.linspace(0, 1, 800)
    u = 1 - t
    x, y = (np.column_stack([u**3, 3*t*u**2, 3*t*t*u, t**3]) @ p).T
    cols = np.arange(100, 386)
    rows = (np.interp(cols, x, y) * SCALE).astype(int) + np.arange(-14, 15)[:, None]

    def heights(mask):
        weights = mask[rows, cols*SCALE]
        count = weights.sum(axis=0)
        return np.where(count, (rows*weights).sum(axis=0) / np.maximum(count, 1), np.nan)

    delta = (heights(predicted) - heights(reference)) / SCALE
    if not np.isfinite(delta).all():
        return 512.0
    return float(np.max(abs(delta[12:] - 2*delta[6:-6] + delta[:-12])))


def measure(pred: Path) -> dict:
    ref, _ = ink(GT)
    out, extra = ink(pred)
    to_gt, to_pred = distance(ref), distance(out)
    metrics = {"tail_open_paths": extra}

    def local(box, percentile=95):
        x0, y0, x1, y1 = (v*SCALE for v in box)
        sl = np.s_[y0:y1, x0:x1]
        errors = (to_gt[sl][out[sl]], to_pred[sl][ref[sl]])
        return max(float(np.percentile(e, percentile)) if e.size else 512.0 for e in errors)

    metrics["tail_max"] = local((406, 128, 448, 163), 100)
    metrics["corners_p95"] = max(
        local((x-23, y-23, x+23, y+23)) for x in (46, 466) for y in (110, 402)
    )
    metrics["lids_p95"] = max(local((x, 198, x+115, 330)) for x in (80, 320))
    # A short dent at a contact can be invisible to the full eyelid's P95.
    # These windows cover the four intersections on the original drawing.
    metrics["lid_iris_max"] = max(
        local((x-12, y-7, x+12, y+7), 100)
        for x, y in ((237, 198), (275, 198), (228, 326), (284, 326))
    )
    root = ET.parse(GT).getroot()
    crease, brow, *_ = root.findall("{*}path")
    metrics["brow_kink"] = kink(ref, out, brow, 1)
    metrics["crease_kink"] = kink(ref, out, crease, 0)
    metrics["brow_p95"] = local((76, 111, 432, 151))
    metrics["crease_p95"] = max(
        local((80, 185, 156, 217)), local((157, 151, 356, 172)), local((356, 185, 432, 217))
    )

    ref_rgb = ev.render_svg_rgb(GT, SIZE)
    out_rgb = ev.render_svg_rgb(pred, SIZE)
    # Include every pixel, not just the named regions. A short extra stroke
    # inside the iris could leave every sampled point on its rim intact.
    ref_ink = ev.extract_ink_mask(ref_rgb, "B").astype(bool)
    out_ink = ev.extract_ink_mask(out_rgb, "B").astype(bool)
    metrics["visible_ink_iou_loss"] = 1 - (ref_ink & out_ink).sum() / (ref_ink | out_ink).sum()
    metrics["extra_ink_max_px"] = float(distance(ref_ink)[out_ink].max(initial=0))
    metrics["missing_ink_max_px"] = float(distance(out_ink)[ref_ink].max()) if out_ink.any() else 512.

    angles = np.linspace(0, 2*np.pi, 720, endpoint=False)
    rings = []
    inset = []
    for i, circle in enumerate(root.findall("{*}circle")):
        x, y, r = [float(circle.get(k)) for k in ("cx", "cy", "r")]
        # A perfect GT circle is sampled uniformly in angle. Ignore hidden
        # portions, particularly where the highlights cover the pupil.
        cols = ((x+r*np.cos(angles))*SCALE).astype(int)
        rows = ((y+r*np.sin(angles))*SCALE).astype(int)
        visible = to_gt[rows, cols] <= 1/SCALE
        rings.append(float(np.percentile(to_pred[rows, cols][visible], 95)))
        if i >= 3:
            sl = np.s_[round((y-r)*SCALE):round((y+r)*SCALE),
                       round((x-r)*SCALE):round((x+r)*SCALE)]
            white = [np.all(rgb[sl] > 220, axis=2) for rgb in (ref_rgb, out_rgb)]
            a, b = [int(mask.sum()) for mask in white]
            metrics[f"glint{i-2}_area_error"] = abs(b/a - 1)
            # A protruding round cap consumes very little area. Measure
            # the nearest dark sample to the center of the white disk.
            def clearance(mask):
                yy, xx = np.nonzero(~mask)
                dy = (yy+.5)/SCALE-r
                dx = (xx+.5)/SCALE-r
                return float(np.hypot(dx, dy).min(initial=r))

            inset.append(max(0., clearance(white[0])-clearance(white[1])))
    metrics["glint_intrusion"] = max(inset)
    metrics.update(iris_p95=max(rings[:2]), pupil_p95=rings[2],
                   glint1_p95=rings[3], glint2_p95=rings[4])
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "outputs" / "roundtrip_eval")
    args = parser.parse_args()
    passed = 0
    for variant in VARIANTS:
        path = args.root / variant / "svg" / NAME
        if not path.is_file():
            print(f"{variant} MISSING {path}")
            continue
        values = measure(path)
        failures = [name for name, limit in LIMITS.items() if values[name] > limit]
        passed += not failures
        print(variant, "FAIL" if failures else "PASS",
              " ".join(f"{k}={values[k]:.3f}" for k in LIMITS))
        if failures:
            print("  Above limit", ", ".join(f"{k} > {LIMITS[k]}" for k in failures))
    print(f"Eye quality {passed}/{len(VARIANTS)} PASS")
    return 0 if passed == len(VARIANTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
