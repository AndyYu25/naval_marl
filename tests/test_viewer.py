"""Drives viewer/index.html in a real browser. Skipped where Playwright or Chrome is missing."""

import gzip
import json
import shutil
from pathlib import Path

import pytest

from navalsim.replay import write_replay

sync_api = pytest.importorskip("playwright.sync_api")
CHROME = shutil.which("google-chrome") or shutil.which("chromium")
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chrome or Chromium")

PAGE = (Path(__file__).parent.parent / "viewer" / "index.html").as_uri()

# 0, 1 are side 0. Of side 1: 2 is seen, 3 is only a delayed contact, 4 was never seen,
# 5 is sunk, 6 has withdrawn but side 0 still holds an old contact on it.
META = {"map_m": 150000, "night": False, "ships": [
    {"slot": i, "side": 0 if i < 2 else 1, "class": "iowa", "type": "battleship", "length_m": 270}
    for i in range(7)]}


def frame(t, dy):
    return {
        "t": t,
        "pos": [[70000 + 2000 * i, 75000 + dy] for i in range(7)],
        "heading": [0] * 7, "speed": [10] * 7,
        "status": [0, 0, 0, 0, 0, 2, 1],
        "seen": [[2], [0]],
        "contacts": [[[3, 76000, 72000, 90, 60], [6, 82000, 72000, 0, 120]], []],
    }


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        chrome = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox", "--disable-background-networking"])
        yield chrome
        chrome.close()


@pytest.fixture
def page(browser, tmp_path):
    write_replay(tmp_path / "r.json.gz", [frame(0, 0), frame(20, 1500)], META)
    page = browser.new_page(viewport={"width": 1000, "height": 700})
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    page.goto(PAGE)
    page.set_input_files("#file", str(tmp_path / "r.json.gz"))
    page.wait_for_function("window.viewer.items().length > 0")
    yield page
    assert not errors
    page.close()


def items(page):
    return {it["ship"]: it for it in page.evaluate("window.viewer.items()")}


def kinds(page):
    return {ship: it["kind"] for ship, it in items(page).items()}


def scrub(page, index):
    page.eval_on_selector("#frame", f"e => {{ e.value = {index}; e.dispatchEvent(new Event('input')) }}")


def painted(page, x, y):
    """Is anything but open sea drawn within 4 px of this map position?"""
    return page.evaluate("""([x, y]) => {
        const [px, py] = window.viewer.screen(x, y);
        const c = document.querySelector('#sea'), r = window.devicePixelRatio;
        const d = c.getContext('2d').getImageData((px - 4) * r, (py - 4) * r, 8 * r, 8 * r).data;
        for (let i = 0; i < d.length; i += 4)
            if (d[i] > 120 || d[i + 1] > 140) return true;
        return false;
    }""", [x, y])


def test_all_view_draws_every_ship_afloat_on_the_map(page):
    assert kinds(page) == {i: "ship" for i in range(5)}


def test_side_view_hides_what_that_side_cannot_see(page):
    page.select_option("#view", "0")
    assert kinds(page) == {0: "ship", 1: "ship", 2: "ship", 3: "contact", 6: "contact"}
    contact = items(page)[3]
    assert (contact["x"], contact["y"], contact["age"]) == (76000, 72000, 60)


def test_other_side_view(page):
    page.select_option("#view", "1")
    assert kinds(page) == {0: "ship", 2: "ship", 3: "ship", 4: "ship"}


def test_ships_are_painted_and_unseen_ships_are_not(page):
    assert painted(page, 78000, 75000)          # ship 4
    page.select_option("#view", "0")
    assert painted(page, 70000, 75000)          # own ship
    assert not painted(page, 78000, 75000)      # ship 4, never seen


def test_every_ship_starts_in_view(page):
    size = page.evaluate("[document.querySelector('#sea').clientWidth, document.querySelector('#sea').clientHeight]")
    for x in (70000, 82000):
        px, py = page.evaluate("([x, y]) => window.viewer.screen(x, y)", [x, 75000])
        assert 0 < px < size[0] and 0 < py < size[1]


def test_scrubbing_moves_the_ships_and_clock(page):
    scrub(page, 1)
    assert items(page)[0]["y"] == 76500
    assert page.inner_text("#clock") == "0:00:20"


def test_play_advances_and_stops_at_the_end(page):
    page.click("#play")
    page.wait_for_function("window.viewer.frameIndex() === 1")
    page.wait_for_function("document.querySelector('#play').textContent === 'Play'")


def test_wheel_zooms_around_the_pointer_and_drag_pans(page):
    screen = lambda: page.evaluate("window.viewer.screen(70000, 75000)")
    box = page.locator("#sea").bounding_box()
    x, y = screen()
    page.mouse.move(box["x"] + x, box["y"] + y)
    before = page.evaluate("window.viewer.scale()")
    page.mouse.wheel(0, -500)
    page.wait_for_function(f"window.viewer.scale() > {before}")
    assert screen() == pytest.approx([x, y], abs=1)
    page.mouse.down()
    page.mouse.move(box["x"] + x + 50, box["y"] + y + 30)
    page.mouse.up()
    assert screen() == pytest.approx([x + 50, y + 30], abs=1)


@pytest.mark.parametrize("content", [b"not a replay", gzip.compress(json.dumps({"version": 9}).encode())])
def test_bad_file_shows_an_error(browser, tmp_path, content):
    (tmp_path / "bad.json.gz").write_bytes(content)
    page = browser.new_page()
    page.goto(PAGE)
    page.set_input_files("#file", str(tmp_path / "bad.json.gz"))
    page.wait_for_function("document.querySelector('#error').textContent.length > 0")
    assert page.evaluate("window.viewer.items()") == []
    page.close()
