"""End-to-end Chrome verification for the Level v2 paint-by-number game."""

import argparse
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


def check(browser, url: str, out: Path | None, upload: Path | None, downloads: Path,
          gallery=False, allow_cloud=False):
    js = browser.execute_script
    cdp = browser.execute_cdp_cmd
    wait = WebDriverWait(browser, 20, poll_frequency=0.15)
    mode = "upload" if upload else "sample"

    def find(css):
        return browser.find_element(By.CSS_SELECTOR, css)

    def visible(css):
        return any(el.is_displayed() for el in browser.find_elements(By.CSS_SELECTOR, css))

    def click(css):
        wait.until(lambda _: visible(css) and find(css).is_enabled(), css)
        find(css).click()

    def snapshot(name):
        assert js("return document.documentElement.scrollWidth <= innerWidth + 1"), name
        if out:
            wait.until(lambda _: js("""
                return !document.getAnimations().some(a => a.playState === "running" &&
                    Number.isFinite(a.effect.getTiming().iterations));
            """))
            browser.save_screenshot(str(out / f"{name}.png"))

    def count():
        raw = find("#count").text
        numbers = re.findall(r"\d+", raw)
        assert len(numbers) >= 2, raw
        return tuple(map(int, numbers[:2]))

    def painted_count():
        return js("return document.querySelectorAll('#board #fills [data-region-idx].painted').length")

    def hero_ready(_):
        return js("""
            return document.querySelector('#compare img').naturalWidth > 0 &&
                !!document.querySelector('#lineArt svg');
        """)

    def ready(_):
        if visible("#tryAgain"):
            raise AssertionError(f"{find('#stage').text} {find('#detail').text}")
        return (
            visible("#play")
            and js("return document.querySelectorAll('#board #fills path[data-region-idx]').length > 0")
            and js("return document.querySelectorAll('#palette .swatch').length > 0")
        )

    def find_tappable_point(selector):
        return js("""
            const boardRect = document.querySelector('#board').getBoundingClientRect();
            const paths = [...document.querySelectorAll(arguments[0])];
            for (const path of paths) {
                const box = path.getBoundingClientRect();
                if (box.width < 2 || box.height < 2) continue;
                const x0 = Math.max(boardRect.left + 2, box.left);
                const x1 = Math.min(boardRect.right - 2, box.right);
                const y0 = Math.max(boardRect.top + 2, box.top);
                const y1 = Math.min(boardRect.bottom - 2, box.bottom);
                if (x1 <= x0 || y1 <= y0) continue;
                for (const n of [1, 5, 11]) {
                    for (let i = 0; i < n; ++i) for (let j = 0; j < n; ++j) {
                        const x = Math.round(x0 + (i + 0.5) * (x1 - x0) / n);
                        const y = Math.round(y0 + (j + 0.5) * (y1 - y0) / n);
                        if (document.elementFromPoint(x, y) === path) {
                            return {x, y, id: path.dataset.regionIdx};
                        }
                    }
                }
            }
            return null;
        """, selector)

    def touch_point(pt):
        cdp("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": pt["x"], "y": pt["y"]}]})
        cdp("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})

    def complete_via_one_tap():
        if find("#bolt").get_attribute("aria-pressed") != "true":
            click("#bolt")
        swatches = browser.find_elements(By.CSS_SELECTOR, "#palette .swatch")
        for sw in swatches:
            if "done" in (sw.get_attribute("class") or "").split():
                continue
            js("arguments[0].scrollIntoView({inline:'center', block:'nearest', behavior:'instant'});", sw)
            sw.click()
        wait.until(lambda _: visible("#finish"))

    def play_gallery():
        ids = js("return [...document.querySelectorAll('#samples button')].map(b=>b.dataset.id)")
        assert sorted(ids) == [f"p{i:02d}" for i in range(1, 11)], ids
        for stem in ids:
            click(f'#samples button[data-id="{stem}"]')
            wait.until(ready)
            done, total = count()
            assert done == 0 and total > 10, (stem, done, total)
            colors = js("return document.querySelectorAll('#palette .swatch').length")
            assert 5 <= colors <= 64, (stem, colors)
            # Select a different swatch before using the hint. Verify the actual paint color.
            assert find("#palette .selected").get_attribute("data-color-id") == "1"
            click('#palette [data-color-id="2"]')
            assert find("#palette .selected").get_attribute("data-color-id") == "2"
            assert count()[0] == 0
            click("#hint")
            wait.until(lambda _: js("return !!document.querySelector('#board #fills .lit')"))
            pt = find_tappable_point("#board #fills .lit")
            assert pt, (stem, "hinted region not tappable")
            touch_point(pt)
            wait.until(lambda _: count()[0] == 1, (stem, "tap failed"))
            assert painted_count() == 1
            wait.until(lambda _: js("""
                const path = document.querySelector('#board #fills .painted');
                const chip = document.querySelector('#palette [data-color-id="2"] .chip');
                return path.dataset.regionIdx === arguments[0] &&
                    getComputedStyle(path).fill === getComputedStyle(chip).backgroundColor;
            """, pt["id"]), f"{stem}: painted region must match swatch 2")
            # Finish full level via lightning one-tap and confirm zero remaining guides
            complete_via_one_tap()
            assert count() == (total, total)
            remaining_guides = js("return document.querySelectorAll('#board #guides .guide:not(.done)').length")
            assert remaining_guides == 0, (stem, "leftover guide strokes", remaining_guides)
            assert js("return document.querySelectorAll('#board #labels .lbl:not(.done)').length") == 0
            save(stem)
            print(f"OK {stem}: {total} regions, {colors} colors, swatch 2 + hint + touch + complete clean", flush=True)
            click("#leave")
            wait.until(lambda _: visible("#home"))

    def save(name):
        destination = downloads / name
        destination.mkdir()
        cdp("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(destination)})
        click("#save")
        wait.until(lambda _: len(browser.find_elements(By.CSS_SELECTOR, "#content a[download]")) >= 2)
        snapshot(f"{name}-save")
        for ext in ("png", "svg"):
            if not visible("#modal"):
                click("#save")
            click(f'#content a[download$=".{ext}" i]')
            file = destination / f"薯豆的涂色游戏.{ext}"
            wait.until(lambda _: file.is_file(), str(file))
            if ext == "png":
                with Image.open(file, formats=["PNG"]) as image:
                    assert min(image.size) > 0
                    image.verify()
            else:
                svg = ET.parse(file).getroot()
                assert svg.tag.endswith("svg") and svg.findall(".//{*}path")
                assert not svg.findall(".//{*}image")
                expected = {p.get("data-region-idx"): p.get("fill").lower() for p in svg.iter()
                            if "data-region-idx" in p.attrib}
                actual = js("""
                    return Object.fromEntries([...document.querySelectorAll('#board #fills path[data-region-idx]')]
                        .map(p => [p.dataset.regionIdx, (p.getAttribute('fill') || '').toLowerCase()]));
                """)
                assert actual == expected, "Completed picture differs from saved SVG"
            print(f"OK {name} download {ext} {file.stat().st_size} bytes", flush=True)
        if visible("#modal"):
            click("#dismiss")

    browser.set_window_size(1440, 1060)
    browser.get(url)
    sample = '#samples button[data-id="p06"]'
    wait.until(lambda _: visible("#home") and visible(sample) and find("#choose").is_enabled())
    wait.until(hero_ready)
    snapshot("desktop-home")

    cdp("Emulation.setDeviceMetricsOverride", {
        "width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True,
    })
    cdp("Emulation.setTouchEmulationEnabled", {"enabled": True})
    browser.refresh()
    wait.until(lambda _: visible("#choose") and find("#choose").is_enabled() and visible(sample))
    wait.until(hero_ready)
    assert js("return innerWidth") == 390
    assert js("""
        const ids = [...document.querySelectorAll('[id]')].map(node => node.id);
        return new Set(ids).size === ids.length;
    """), "Icon/interactive element id collision"
    snapshot("mobile-home")
    print("OK desktop, 390px mobile, homepage", flush=True)

    if gallery:
        click("#shareBtn")
        wait.until(lambda _: js("return document.querySelector('.qr')?.naturalWidth > 0"))
        click("#dismiss")
        play_gallery()

    if upload:
        wait.until(lambda _: find("#choose").is_enabled())
        cloud = visible("#cloudNote")
        if cloud and not allow_cloud:
            raise RuntimeError("Cloud redraw may be billed. Use --allow-cloud only for an authorized image.")
        js("""
            window.jobHeaders = [];
            const originalFetch = window.fetch;
            window.fetch = (url, options) => {
                if (url === '/api/jobs' && options?.method === 'POST') {
                    window.jobHeaders.push(new Headers(options.headers).get('X-Cloud-Consent'));
                }
                return originalFetch(url, options);
            };
            document.querySelector('#file').addEventListener('change', e => {
                window.selectedPhoto = e.target.files[0];
            }, {capture:true, once:true});
        """)
        find("#file").send_keys(str(upload.resolve(strict=True)))
        if cloud:
            wait.until(lambda _: visible("#cloudConsent"))
            info = find("#content").text
            assert all(s in info for s in ("VibeToken", "Seedream 5.0", "隐私")), info
            snapshot("upload-consent")
            click("#cloudCancel")
            wait.until(lambda _: visible("#home") and not visible("#modal"))
            assert js("return window.jobHeaders") == [], "Photo submitted after cancel"
            # Drag-and-drop must ask again for the same file.
            js("""
                const dataTransfer = new DataTransfer();
                dataTransfer.items.add(window.selectedPhoto);
                window.dispatchEvent(new DragEvent('drop', {dataTransfer}));
            """)
            wait.until(lambda _: visible("#cloudConsent"))
            assert js("return window.jobHeaders") == [], "Photo submitted before consent"
            click("#cloudConsent")
        wait.until(lambda _: js("return window.jobHeaders.length > 0"))
        assert js("return window.jobHeaders") == (["seedream-v1"] if cloud else [None])
        print("OK cloud consent, cancel, drop + single POST" if cloud else "OK local upload, no cloud header", flush=True)
        wait.until(lambda _: visible("#waiting"))
        snapshot("upload-waiting")
        print("Upload accepted, waiting for redraw and vectorization...", flush=True)
        WebDriverWait(browser, 400, poll_frequency=1).until(ready)
    else:
        click(sample)
        wait.until(ready)
        # First visit to #play launches the Shudou onboarding tour; verify & dismiss cleanly.
        try:
            WebDriverWait(browser, 3, poll_frequency=0.1).until(
                lambda _: visible(".shudou-ob-skip")
            )
            click(".shudou-ob-skip")
            wait.until(lambda _: not visible(".shudou-ob-root"))
        except Exception:
            pass

    done, total = count()
    colors = js("return document.querySelectorAll('#palette .swatch').length")
    assert done == 0 and total > 10 and 2 <= colors <= 64, (done, total, colors)
    assert painted_count() == 0
    assert js("return document.querySelectorAll('#board #labels .lbl').length") == total
    assert js("return document.querySelector('#palette').scrollLeft") <= 2, "Palette must reset to swatch 1"
    snapshot(f"{mode}-blank")

    click("#see")
    wait.until(lambda _: js("""
        return ['comparePhoto','compareRedraw','compareSvg'].every(id => {
            const layer = document.getElementById(id);
            return layer && layer.complete && layer.naturalWidth > 0;
        });
    """))
    handle_tops = js("""
        return ['compareHandle1','compareHandle2','compareHandle3'].map(id => {
            const knob = document.querySelector('#' + id + ' .handle-knob');
            return knob ? knob.getBoundingClientRect().top : -1;
        });
    """)
    assert handle_tops[0] > 0 and handle_tops[0] < handle_tops[1] < handle_tops[2], handle_tops
    assert "原图" in find("#compareDock").text and "AI 重绘" in find("#compareDock").text
    assert "SVG 结果" in find("#compareDock").text and "当前绘制" in find("#compareDock").text
    snapshot(f"{mode}-compare")
    click("#see")
    assert count() == (0, total)

    # Zoom buttons check
    click("#more")
    assert find("#fit").text == "1.5×"
    click("#fit")
    assert find("#fit").text == "1×"

    # Wrong-color tap must NOT fill and must show guidance
    wrong_pt = find_tappable_point('#board #fills path[data-region-idx][fill="#ffffff"]')
    if wrong_pt:
        touch_point(wrong_pt)
        assert count()[0] == 0, "Wrong-color tap should not fill"
        assert "号色" in find("#tip").text, find("#tip").text

    # Hint locates & zooms to active color 1, then direct touch paints exactly 1 region
    click("#hint")
    wait.until(lambda _: js("return !!document.querySelector('#board #fills .lit')"))
    snapshot(f"{mode}-hint")
    lit_pt = find_tappable_point("#board #fills .lit")
    assert lit_pt, "Hinted region must be tappable"
    touch_point(lit_pt)
    wait.until(lambda _: count() == (1, total), "Direct touch on active region must fill 1 region")
    assert painted_count() == 1
    snapshot(f"{mode}-tap")

    # Undo restores blank state
    click("#undo")
    wait.until(lambda _: count() == (0, total), "Undo failed")
    assert painted_count() == 0

    # Complete entire level using lightning one-tap mode
    complete_via_one_tap()
    assert count() == (total, total)
    assert js("return document.querySelectorAll('#board #guides .guide:not(.done)').length") == 0
    assert js("return document.querySelectorAll('#board #labels .lbl:not(.done)').length") == 0
    snapshot(f"{mode}-finish")
    print(f"OK {mode}: {total}/{total} regions, {colors} colors, wrong-tap, hint, undo, clean completion", flush=True)

    save(mode)

    # Replay resets everything cleanly
    click("#again")
    wait.until(lambda _: visible("#playDock") and count() == (0, total))
    assert painted_count() == 0
    click("#hint")
    wait.until(lambda _: js("return !!document.querySelector('#board #fills .lit')"))
    lit_pt2 = find_tappable_point("#board #fills .lit")
    assert lit_pt2
    touch_point(lit_pt2)
    wait.until(lambda _: count()[0] == 1)

    click("#leave")
    if visible("#modal"):
        click("#content button[data-confirm]")
    wait.until(lambda _: visible("#home") and not visible("#play"))

    errors = [e for e in browser.get_log("browser")
              if e["level"] == "SEVERE" and "favicon" not in e["message"]
              and not re.search(r"/api/config - Failed to load resource: .*\b404\b", e["message"])]
    assert not errors, errors[:2]
    print(f"OK {mode} replay, leave, home, no browser errors", flush=True)


def run(url, driver=None, out=None, upload=None, gallery=False, allow_cloud=False):
    if out:
        out.mkdir(parents=True, exist_ok=True)
    options = webdriver.ChromeOptions()
    for arg in ("--headless=new", "--no-first-run", "--disable-background-networking"):
        options.add_argument(arg)
    options.add_experimental_option("prefs", {"profile.default_content_setting_values.automatic_downloads": 1})
    with tempfile.TemporaryDirectory() as temp:
        with webdriver.Chrome(service=Service(driver), options=options) as browser:
            try:
                check(browser, url, out, upload, Path(temp), gallery, allow_cloud)
            except Exception:
                if out:
                    browser.save_screenshot(str(out / "failure.png"))
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--driver", help="Local chromedriver executable")
    parser.add_argument("--out", type=Path, help="Save screenshots here")
    parser.add_argument("--upload", type=Path, help="Upload this image instead of playing the sample")
    parser.add_argument("--allow-cloud", action="store_true", help="Consent to a potentially billed VibeToken redraw of --upload")
    parser.add_argument("--gallery", action="store_true", help="Play all sample levels first")
    run(**vars(parser.parse_args()))
