"""Sync branding assets, buttons (v3 & v4), mascot GIFs, icon, theme CSS, and manifest into static/."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
STATIC_DIR = HERE / "static"
ASSETS_DIR = STATIC_DIR / "assets"

MASCOT_SOURCES = (
    ("docs/branding/shudou.svg", "mascot/shudou.svg"),
    ("docs/branding/ui_explore/loading_anim/stage1-ai-draw.gif", "mascot/stage1-ai-draw.gif"),
    ("docs/branding/ui_explore/loading_anim/stage2-svg-slice.gif", "mascot/stage2-svg-slice.gif"),
)
BUTTON_GROUPS = ("edamame", "pea", "potato")
BUTTONS_BUILD_SCRIPT = REPO_ROOT / "docs/branding/ui_explore/bean_buttons_v3/build_v3.py"
BUTTONS_SVG_ROOT = REPO_ROOT / "docs/branding/ui_explore/bean_buttons_v3/svg"
BUTTONS_V4_BUILD_SCRIPT = REPO_ROOT / "docs/branding/ui_explore/v4_winner/build_winner.py"
BUTTONS_V4_SVG_ROOT = REPO_ROOT / "docs/branding/ui_explore/v4_winner/svg"
BUTTONS_V5_BUILD_SCRIPT = REPO_ROOT / "docs/branding/ui_explore/v5_kit/build_v5_kit.py"
BUTTONS_V5_SVG_ROOT = REPO_ROOT / "docs/branding/ui_explore/v5_kit/svg"
SHUDOU_SRC = REPO_ROOT / "docs/branding/shudou.svg"
ICON_DST = STATIC_DIR / "icon.svg"
THEME_CSS_DST = ASSETS_DIR / "theme.css"
MANIFEST_DST = ASSETS_DIR / "manifest.json"

DEFAULT_THEME_CSS = """\
/* Shudou Coloring Game - centralized warm cream picture-book theme tokens.
 * Edit this single file to adjust colors and typography, then refresh. */
:root {
  --paper: #fef9f3;
  --card: #fffcf7;
  --ink: #523e31;
  --muted: #826e5e;
  --line: #e4d7c7;
  --accent: #d97f6c;
  --accent-deep: #b8614f;
  --potato: #fbe3bb;
  --bib: #f2d8d1;
  --edamame: #c7cca3;
  --pea: #d8d6a7;
  --font-cloud: "Yuanti SC","YouYuan","幼圆","Hiragino Maru Gothic ProN","PingFang SC","Microsoft YaHei UI",system-ui,sans-serif;
}
"""

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def _sha256_short(data: bytes, length: int = 12) -> str:
    return hashlib.sha256(data).hexdigest()[:length]


def _copy_if_changed(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Missing source asset: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_bytes = src.read_bytes()
    if dst.is_file() and dst.read_bytes() == src_bytes:
        return
    shutil.copyfile(src, dst)


def build_avatar_icon_svg(src_svg: Path) -> str:
    """Extract a clean transparent close-up Shudou avatar (ears + head + sprouted potato)."""
    tree = ET.parse(src_svg)
    root = tree.getroot()
    shudou_group = None
    for elem in root.iter():
        if elem.attrib.get("id") == "shudou":
            shudou_group = elem
            break
    if shudou_group is None:
        raise ValueError(f"Could not find <g id='shudou'> in {src_svg}")

    keep_ids = ("ears", "head", "potato")
    kept_elements: list[ET.Element] = []
    for child in shudou_group:
        if child.attrib.get("id") in keep_ids:
            kept_elements.append(child)
    if len(kept_elements) != len(keep_ids):
        found = [e.attrib.get("id") for e in kept_elements]
        raise ValueError(f"Expected {keep_ids} inside #shudou, found {found}")

    new_root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": "512",
            "height": "512",
            "viewBox": "150 20 934 934",
            "role": "img",
            "aria-labelledby": "icon-title icon-desc",
        },
    )
    title = ET.SubElement(new_root, f"{{{SVG_NS}}}title", {"id": "icon-title"})
    title.text = "薯豆头像"
    desc = ET.SubElement(new_root, f"{{{SVG_NS}}}desc", {"id": "icon-desc"})
    desc.text = "透明底新版薯豆头像特写：圆粉耳、闭眼弯笑小门牙、头顶发芽黄土豆。"

    group_attrib = dict(shudou_group.attrib)
    group_attrib["id"] = "shudou-avatar"
    avatar_group = ET.SubElement(new_root, f"{{{SVG_NS}}}g", group_attrib)
    for elem in kept_elements:
        avatar_group.append(elem)

    ET.indent(new_root, space="  ")
    return ET.tostring(new_root, encoding="unicode") + "\n"


def sync_assets(*, rebuild: bool = False, reset_theme: bool = False) -> dict:
    if rebuild:
        print(f"[sync] Rebuilding button SVGs via {BUTTONS_BUILD_SCRIPT} ...")
        subprocess.run(
            [sys.executable, "-B", str(BUTTONS_BUILD_SCRIPT)],
            cwd=str(BUTTONS_BUILD_SCRIPT.parent),
            check=True,
        )
        print(f"[sync] Rebuilding v4 winner button SVGs via {BUTTONS_V4_BUILD_SCRIPT} ...")
        subprocess.run(
            [sys.executable, "-B", str(BUTTONS_V4_BUILD_SCRIPT)],
            cwd=str(BUTTONS_V4_BUILD_SCRIPT.parent),
            check=True,
        )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    synced_files: list[Path] = []

    # 1. Mascot SVG (transparent cutout: strip #background rect) & loading animation GIFs
    for src_rel, dst_rel in MASCOT_SOURCES:
        src = REPO_ROOT / src_rel
        dst = ASSETS_DIR / dst_rel
        if dst_rel == "mascot/shudou.svg":
            tree = ET.parse(src)
            root = tree.getroot()
            for child in list(root):
                if child.tag.endswith("rect") and child.attrib.get("id") == "background":
                    root.remove(child)
            dst.parent.mkdir(parents=True, exist_ok=True)
            out_bytes = (ET.tostring(root, encoding="unicode") + "\n").encode("utf-8")
            if not dst.is_file() or dst.read_bytes() != out_bytes:
                dst.write_bytes(out_bytes)
        else:
            _copy_if_changed(src, dst)
        synced_files.append(dst)

    # 2. Bean buttons v3 SVGs (edamame, pea, potato) - preserved for compatibility
    button_count = 0
    for group in BUTTON_GROUPS:
        src_dir = BUTTONS_SVG_ROOT / group
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing button directory: {src_dir}")
        dst_dir = ASSETS_DIR / "buttons" / group
        dst_dir.mkdir(parents=True, exist_ok=True)
        for svg_file in sorted(src_dir.glob("*.svg")):
            dst = dst_dir / svg_file.name
            _copy_if_changed(svg_file, dst)
            synced_files.append(dst)
            button_count += 1

    # 3. Winner v4 cloud/bean production button SVGs (35 flat files -> static/assets/buttons_v4/)
    if not BUTTONS_V4_SVG_ROOT.is_dir():
        raise FileNotFoundError(f"Missing v4 winner button directory: {BUTTONS_V4_SVG_ROOT}")
    dst_v4_dir = ASSETS_DIR / "buttons_v4"
    dst_v4_dir.mkdir(parents=True, exist_ok=True)
    buttons_v4_names: set[str] = set()
    buttons_v4_count = 0
    for svg_file in sorted(BUTTONS_V4_SVG_ROOT.glob("*.svg")):
        dst = dst_v4_dir / svg_file.name
        _copy_if_changed(svg_file, dst)
        synced_files.append(dst)
        buttons_v4_names.add(svg_file.name)
        buttons_v4_count += 1
    for stale in dst_v4_dir.glob("*.svg"):
        if stale.name not in buttons_v4_names:
            stale.unlink()

    # 3b. v5 authentic STCaiyun sprouted-potato / smooth-edamame / round-pea production SVGs -> static/assets/buttons_v5/
    buttons_v5_count = 0
    if BUTTONS_V5_SVG_ROOT.is_dir():
        dst_v5_dir = ASSETS_DIR / "buttons_v5"
        dst_v5_dir.mkdir(parents=True, exist_ok=True)
        buttons_v5_names: set[str] = set()
        for svg_file in sorted(BUTTONS_V5_SVG_ROOT.glob("*.svg")):
            dst = dst_v5_dir / svg_file.name
            _copy_if_changed(svg_file, dst)
            synced_files.append(dst)
            buttons_v5_names.add(svg_file.name)
            buttons_v5_count += 1
        for stale in dst_v5_dir.glob("*.svg"):
            if stale.name not in buttons_v5_names:
                stale.unlink()

    # 4. Transparent close-up avatar icon.svg
    icon_text = build_avatar_icon_svg(SHUDOU_SRC)
    icon_bytes = icon_text.encode("utf-8")
    if not ICON_DST.is_file() or ICON_DST.read_bytes() != icon_bytes:
        ICON_DST.write_bytes(icon_bytes)

    # 5. Centralized theme.css (preserve manual teammate edits unless --reset-theme)
    if reset_theme or not THEME_CSS_DST.is_file():
        THEME_CSS_DST.write_text(DEFAULT_THEME_CSS, encoding="utf-8")

    # 6. Build manifest.json covering all files under static/assets/ (excluding manifest.json itself)
    entries: dict[str, dict[str, object]] = {}
    overall = hashlib.sha256()
    for path in sorted(ASSETS_DIR.rglob("*")):
        if not path.is_file() or path.is_symlink() or path == MANIFEST_DST:
            continue
        rel = path.relative_to(ASSETS_DIR).as_posix()
        data = path.read_bytes()
        sha12 = _sha256_short(data, 12)
        entries[rel] = {"sha256": sha12, "bytes": len(data)}
        overall.update(rel.encode("utf-8"))
        overall.update(b"\0")
        overall.update(data)
        overall.update(b"\0")

    icon_sha = _sha256_short(icon_bytes, 12)
    overall.update(b"../icon.svg\0")
    overall.update(icon_bytes)

    manifest = {
        "version": overall.hexdigest()[:12],
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "icon": {"path": "icon.svg", "sha256": icon_sha, "bytes": len(icon_bytes)},
        "counts": {
            "mascot": len(MASCOT_SOURCES),
            "buttons": button_count,
            "buttonsV4": buttons_v4_count,
            "buttonsV5": buttons_v5_count,
            "totalAssets": len(entries),
        },
        "assets": entries,
    }
    MANIFEST_DST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[sync] OK version={manifest['version']} mascot={len(MASCOT_SOURCES)} "
        f"buttons={button_count} buttonsV4={buttons_v4_count} buttonsV5={buttons_v5_count} total={len(entries)} icon={icon_sha}"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Run v3 & v4 button build scripts before syncing.",
    )
    parser.add_argument(
        "--reset-theme",
        action="store_true",
        help="Overwrite static/assets/theme.css with default palette tokens.",
    )
    args = parser.parse_args(argv)
    sync_assets(rebuild=args.rebuild, reset_theme=args.reset_theme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
