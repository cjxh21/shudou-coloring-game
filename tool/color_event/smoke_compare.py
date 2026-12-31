"""Check guide widths and the in-game comparison in Chrome. Uses samples only."""

import argparse
from io import BytesIO
from math import log
from pathlib import Path

from PIL import Image, ImageChops, ImageStat
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait


def measure_guides(browser, dpr):
    """Integrate antialiased stroke coverage in a real screenshot, in CSS pixels."""
    js = browser.execute_script
    # Keep the game's own paths, classes, styles and viewport. Only straighten
    # two paths at the center of the visible paper and hide unrelated artwork.
    try:
        probes = js(r"""
            const board = document.querySelector('#board').getBoundingClientRect();
            const hide = document.createElement('style');
            hide.id = 'probe-style';
            hide.textContent = `
              #board>svg>:not(#guides), #board #guides>:not([data-probe]) {
                display: none !important;
              }`;
            document.head.append(hide);
            const y = Math.round(board.top + board.height/2);
            return [':not(.active-guide)', '.active-guide'].map((selector, i) => {
                const p = document.querySelector('#board #guides .guide:not(.done)' + selector);
                p.dataset.probe = p.getAttribute('d');
                const x = Math.round(board.left + board.width/2) + (i ? 32 : -32);
                const inv = p.getScreenCTM().inverse();
                const a = new DOMPoint(x, y-48).matrixTransform(inv);
                const b = new DOMPoint(x, y+48).matrixTransform(inv);
                p.setAttribute('d', `M${a.x} ${a.y}L${b.x} ${b.y}`);
                const rgb = getComputedStyle(p).stroke.match(/\d+/g).map(Number);
                return [x, y, rgb];
            });
        """)
        image = Image.open(BytesIO(browser.get_screenshot_as_png())).convert("RGB")
    finally:
        js("""
            document.getElementById('probe-style')?.remove();
            for (const p of document.querySelectorAll('#guides [data-probe]')) {
                p.setAttribute('d', p.dataset.probe);
                delete p.dataset.probe;
            }
        """)

    widths = []
    for x, y, rgb in probes:
        strip = image.crop(((x-18)*dpr, (y-32)*dpr, (x+18)*dpr, (y+32)*dpr))
        # Every fully covered pixel darkens white by (3*255 - sum(rgb)).
        darkness = 3*255 - sum(ImageStat.Stat(strip).mean)
        widths.append(strip.width * darkness / (3*255 - sum(rgb)) / dpr)
    return widths


def check(browser, url, out, mobile, sample):
    js = browser.execute_script
    cdp = browser.execute_cdp_cmd
    wait = WebDriverWait(browser, 25, poll_frequency=0.1)
    device, width, height, dpr = ("mobile", 390, 844, 2) if mobile else ("desktop", 1200, 1000, 1)

    def find(css):
        return browser.find_element(By.CSS_SELECTOR, css)

    def click(css):
        wait.until(lambda _: js("return !!document.querySelector(arguments[0])?.offsetWidth", css), css)
        find(css).click()

    def rect(css):
        return js("""
            const {x,y,width,height} = document.querySelector(arguments[0]).getBoundingClientRect();
            return [x,y,width,height];
        """, css)

    def shot(name):
        wait.until(lambda _: js("""
            return !document.getAnimations().some(a => a.playState === 'running' &&
                Number.isFinite(a.effect.getTiming().iterations));
        """))
        data = browser.get_screenshot_as_png()
        if out and name:
            (out / f"{device}-{name}.png").write_bytes(data)
        image = Image.open(BytesIO(data)).convert("RGB")
        assert image.size == (width*dpr, height*dpr), image.size
        assert js("return document.documentElement.scrollWidth <= innerWidth + 1"), name
        return image

    def drag(x, y, dx=0, dy=0):
        if mobile:
            cdp("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
            if dx or dy:
                cdp("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x+dx, "y": y+dy}]})
            cdp("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        else:
            for event, px, py in [("mousePressed", x, y), ("mouseMoved", x+dx, y+dy), ("mouseReleased", x+dx, y+dy)]:
                cdp("Input.dispatchMouseEvent", {"type": event, "x": px, "y": py, "button": "left", "clickCount": 1})

    def zoom(factor, target):
        x, y, w, h = rect("#board")
        cx, cy = round(x+w/2), round(y+h/2)
        if mobile:
            for event, r in [("touchStart", 36), ("touchMove", 36*factor), ("touchEnd", 0)]:
                points = [{"id": i, "x": cx+side*r, "y": cy} for i, side in enumerate((-1, 1))]
                cdp("Input.dispatchTouchEvent", {"type": event, "touchPoints": points if r else []})
        else:
            cdp("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": cx, "y": cy,
                                             "deltaY": -500*log(factor), "deltaX": 0})
        wait.until(lambda _: find("#fit").text == f"{target}×", f"{device} zoom to {target}×")

    def aligned():
        paper = rect("#board>svg")
        for selector in ("#compareLeft", "#compareRight"):
            wait.until(lambda _: js("""
                const img = document.querySelector(arguments[0]);
                return !img.hidden && img.complete && img.naturalWidth > 0;
            """, selector), selector)
            layer = rect(selector)
            assert max(abs(a-b) for a, b in zip(layer, paper)) < 1, (selector, layer, paper)
        return paper

    def progress():
        return js("""return [...document.querySelectorAll('#board #fills .painted')]
            .map(p => [p.dataset.regionIdx, p.getAttribute('fill')]);""")

    cdp("Emulation.setDeviceMetricsOverride", {"width": width, "height": height,
                                               "deviceScaleFactor": dpr, "mobile": mobile})
    cdp("Emulation.setTouchEmulationEnabled", {"enabled": mobile})
    browser.get(url)
    click(f'#samples button[data-id="{sample}"]')
    wait.until(lambda _: js("return !!document.querySelector('#board #guides .active-guide')"))
    assert not progress()
    initial_width = rect("#board>svg")[2]
    readings = []
    for factor, scale in [(1, 1), (3, 3), (4, 12)]:
        if factor > 1:
            zoom(factor, scale)
        shot(f"guides-{scale}x")
        assert abs(rect("#board>svg")[2]/initial_width - scale) < 0.01
        normal, active = measure_guides(browser, dpr)
        print(f"{device} {scale}x: normal {normal:.3f}, active {active:.3f} CSS px", flush=True)
        assert abs(normal - 1) < 0.08 and abs(active - 1.35) < 0.08, (scale, normal, active)
        readings.append((normal, active))
    assert all(max(ws)-min(ws) < 0.08 for ws in zip(*readings)), readings

    click("#fit")
    click("#hint")
    point = js("""
        const p = document.querySelector('#board #fills .lit');
        const label = document.querySelector(`#board [data-label-idx="${p.dataset.regionIdx}"]`);
        const {x,y,width,height} = label.getBoundingClientRect();
        return [x+width/2,y+height/2];
    """)
    drag(*point)
    wait.until(lambda _: len(progress()) == 1, "Tap the highlighted region")
    click("#fit")
    painted = progress()
    count = find("#count").text
    paper = shot(None)
    click("#see")
    wait.until(lambda _: js("return !!document.querySelector('#board[data-comparing]')"))
    assert find("#compareDock").is_displayed()
    assert find("#showSource").get_attribute("aria-pressed") == "true"
    assert find("#showResult").get_attribute("aria-pressed") == "true"
    x, y, w, h = aligned()
    source_check = browser.execute_async_script("""
        const [sample, done] = arguments;
        const content = id => fetch(document.getElementById(id).src).then(r => r.text());
        Promise.all([fetch('/samples/' + sample + '.json').then(r => r.json()),
                     content('compareLeft'), content('compareRight')])
            .then(([level,left,right]) => done({
                original: left === level.sourceSvg, result: right === level.svg,
                distinct: left !== right,
            })).catch(e => done({error: String(e)}));
    """, sample)
    assert source_check == {"original": True, "result": True, "distinct": True}, source_check
    split = shot("source-result")
    handle = find("#compareHandle")
    assert int(handle.get_attribute("aria-valuenow")) == 50
    hx, hy, hw, hh = rect("#compareHandle")
    drag(hx+hw/2, hy+hh/2, -width*0.22, 0)
    wait.until(lambda _: int(handle.get_attribute("aria-valuenow")) < 40, "Drag divider")
    handle.send_keys(Keys.HOME)
    assert int(handle.get_attribute("aria-valuenow")) == 0
    result = shot(None)
    handle.send_keys(Keys.END)
    assert int(handle.get_attribute("aria-valuenow")) == 100
    source = shot(None)

    # The pixels on each side of the divider must match the corresponding
    # full-width image, excluding the handle, captions and zoom controls.
    def difference(first, second, left):
        a, b = (0.08, 0.39) if left else (0.61, 0.92)
        area = tuple(round(v*dpr) for v in (x+a*w, y+h*0.2, x+b*w, y+h*0.8))
        diff = ImageChops.difference(first.crop(area), second.crop(area))
        return max(ImageStat.Stat(diff).mean)

    for left, expected in [(True, source), (False, result)]:
        assert difference(source, result, left) > 0.1, "Divider did not change the picture"
        assert difference(split, expected, left) < 0.1, (device, left)

    click("#see")
    click("#see")
    click("#showProgress")
    assert find("#showProgress").get_attribute("aria-pressed") == "true"
    assert js("return document.querySelector('#compareRight').hidden")
    current = shot("source-progress")
    assert difference(current, split, True) < 0.1, "Left changed with right selection"
    assert difference(current, split, False) > 8, "Progress did not replace result"
    assert difference(current, paper, False) < 0.1, "Progress differs from playable canvas"
    click("#showPhoto")
    assert find("#showPhoto").get_attribute("aria-pressed") == "true"
    assert find("#compareLeft").get_attribute("src").endswith(f"/samples/{sample}.jpg")
    click("#showResult")
    before = aligned()
    zoom(3, 3)
    enlarged = aligned()
    assert abs(enlarged[2]/before[2] - 3) < 0.01
    drag(width*0.30, height*0.44, 32, -38)
    wait.until(lambda _: abs(rect("#board>svg")[1] - enlarged[1]) > 20, "Pan comparison")
    moved = aligned()
    assert abs(moved[0]-enlarged[0]-32) < 1 and abs(moved[1]-enlarged[1]+38) < 1, (enlarged, moved)
    shot("photo-result-pan-3x")
    click("#showSource")
    aligned()
    shot("source-result-pan-3x")
    find("#compareHandle").send_keys(Keys.ESCAPE)
    wait.until(lambda _: find("#see").get_attribute("aria-pressed") == "false")
    assert progress() == painted and find("#count").text == count
    click("#undo")
    assert not progress()
    click("#fit")
    click("#bolt")
    swatches = browser.find_elements(By.CSS_SELECTOR, "#palette .swatch")
    for i, swatch in enumerate(swatches):
        if i == len(swatches)//3:
            partial = progress()
            click("#see")
            aligned()
            click("#showProgress")
            shot("partial-compare")
            click("#see")
            assert progress() == partial
        js("arguments[0].scrollIntoView({inline:'center', block:'nearest', behavior:'instant'})", swatch)
        swatch.click()
    wait.until(lambda _: find("#finish").is_displayed(), "Finish the level")
    assert not js("return document.querySelector('#board #guides .guide:not(.done)')")
    click("#see")
    aligned()
    assert find("#showResult").get_attribute("aria-pressed") == "true"
    shot("completed-compare")
    click("#see")
    click("#again")
    assert not progress()
    print(f"OK {device} {sample}: source/result, split, progress, photo, zoom, pan, exit, undo, finish, replay", flush=True)


def run(url, driver=None, out=None, sample="p04"):
    if out:
        out.mkdir(parents=True, exist_ok=True)
    options = webdriver.ChromeOptions()
    for arg in ("--headless=new", "--no-first-run", "--disable-background-networking"):
        options.add_argument(arg)
    with webdriver.Chrome(service=Service(driver), options=options) as browser:
        try:
            for mobile in (False, True):
                check(browser, url, out, mobile, sample)
        except Exception:
            if out:
                browser.save_screenshot(str(out / "failure.png"))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--driver", help="Local chromedriver executable")
    parser.add_argument("--sample", choices=("p04", "p03"), default="p04", help="Sample to play (default p04)")
    parser.add_argument("--out", type=Path, help="Save screenshots here")
    run(**vars(parser.parse_args()))
