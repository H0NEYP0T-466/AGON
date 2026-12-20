"""Check the rendered distance sensors and custom Survival options."""

import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright


def check():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(60000)
        errors = []
        page.on("pageerror", lambda x: errors.append(str(x)))
        page.goto(os.getenv("AGON_URL", "http://127.0.0.1:8126"))

        def click(name):
            page.get_by_role("button", name=name, exact=True).click()

        def select(name, value):
            page.get_by_role("combobox", name=name, exact=True).select_option(value)

        def snap(name, tank=False):
            page.wait_for_timeout(200)
            folder = "runs/tank-screens" if tank else "runs/screens"
            Path(folder).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=f"{folder}/{name}.png", full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
                name
            )
            print(name, flush=True)

        def compare(selector, count):
            page.wait_for_function(
                "([s,n])=>document.querySelectorAll(s).length===n",
                arg=[selector, count],
            )
            view = page.locator(selector)

            def read():
                page.wait_for_timeout(120)
                return view.evaluate_all("els=>els.map(e=>e.toDataURL())")

            before = read()
            click("Rays")
            after = read()
            assert all(a != b for a, b in zip(before, after, strict=True)), selector
            click("Rays")
            assert read() == before, selector

        compare(".lane canvas", 9)
        click("Rays")
        snap("rays-grid")
        click("Final LSTM details")
        compare(".detail canvas", 1)
        snap("rays-detail")
        click("All cars")
        click("Combined")
        page.get_by_label("Replay timeline").fill("8")
        compare(".race-map canvas:last-child", 1)
        snap("rays-combined")
        click("Highlight Transformer-Final")
        click("Follow")
        compare(".race-map canvas:last-child", 1)
        snap("rays-follow")
        click("Drive")
        page.get_by_text("Ready", exact=True).wait_for()
        compare(".detail canvas", 1)
        snap("rays-drive")
        click("Arena")
        page.set_viewport_size(dict(width=390, height=844))
        page.wait_for_selector(".race-map canvas")
        snap("rays-mobile")
        select("Game", "tank")
        page.wait_for_selector(".tank-tile")
        click("Survival")
        page.get_by_role("combobox", name="Round time", exact=True).wait_for()
        select("Round time", "24")
        select("Enemy fire", "14")
        click("Run")
        page.wait_for_selector(".tank-tile")
        click("Pause")
        timeline = page.get_by_label("Timeline")
        assert int(timeline.get_attribute("max")) == 360
        timeline.fill("180")
        snap("custom-mobile", True)
        page.set_viewport_size(dict(width=1440, height=900))
        snap("custom-survival", True)
        with page.expect_download() as export:
            click("Export replay")
        replay = json.loads(export.value.path().read_text())
        assert replay["config"]["seconds"] == 24 and replay["config"]["shots"] == 14
        assert any(
            len(m["frames"]) == 361 and m["frames"][-1]["actors"][1][4] == 28
            for m in replay["cells"]
        )
        click("Play")
        select("Round time", "60")
        select("Enemy fire", "30")
        page.get_by_text("150 shots in a full round").wait_for()
        click("Run")
        click("Start")
        page.get_by_text("Enemy shots fired · 3", exact=True).wait_for(timeout=8000)
        click("Pause")
        snap("custom-play", True)
        click("Battle")
        assert page.get_by_label("Enemy fire").count() == 0
        assert not errors, errors
        browser.close()
        print("Controls OK", flush=True)


if __name__ == "__main__":
    check()
