"""Exercise the production replay and drive controls on the original T4 run."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path("runs/screens")
out.mkdir(exist_ok=True, parents=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.set_default_timeout(90000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("AGON_URL", "http://127.0.0.1:8126"))

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def snap(name):
        page.wait_for_timeout(200)
        page.screenshot(path=str(out / f"{name}.png"), full_page=True)

    page.wait_for_selector(".lane canvas")
    assert page.get_by_label("Training run").input_value() == "velocity"
    print(
        page.get_by_label("Training run").locator("option").all_text_contents(),
        flush=True,
    )
    laps = page.get_by_label("Laps", exact=True)
    assert laps.input_value() == "1" and laps.locator("option").count() == 10
    click("Combined")
    with page.expect_response(
        lambda r: "/api/comparisons" in r.url and r.request.method == "POST"
    ) as pending:
        laps.select_option("3")
        click("Run")
    data = pending.value.json()
    assert data["laps"] == 3
    target = data["cells"][-1]
    assert target["kind"] == "Transformer" and target["result"]["lap"]
    print(target["result"], flush=True)
    page.get_by_text("Lap 1 / 3", exact=True).wait_for()
    timeline = page.get_by_label("Replay timeline")
    second = next(i for i, f in enumerate(target["frames"]) if f[6] == 12) + 25
    timeline.evaluate(
        """(el,t) => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,t)
        el.dispatchEvent(new Event('input',{bubbles:true}))
    }""",
        second,
    )
    page.get_by_text("Lap 2 / 3", exact=True).wait_for()
    snap("laps")
    click("Grid")
    page.wait_for_selector(".lane canvas")
    assert page.locator(".lap-count").last.inner_text() == "Lap 2/3"
    assert int(timeline.input_value()) == second
    timeline.press("End")
    click("Final Transformer details")
    page.get_by_text("Lap 3/3", exact=True).wait_for()
    assert "36/36" in page.locator(".stats").inner_text()
    click("All cars")
    click("Combined")
    page.get_by_text("Lap 3 / 3", exact=True).wait_for()
    page.set_viewport_size({"width": 390, "height": 844})
    snap("laps-mobile")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    click("Drive")
    page.get_by_text("Ready", exact=True).wait_for()
    assert laps.input_value() == "3"
    assert "Lap 1/3" in page.locator(".stats").inner_text()
    laps.select_option("10")
    click("Run")
    page.get_by_text("Lap 1/10", exact=True).wait_for()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    click("Research")
    page.get_by_text("Single-lap benchmark", exact=False).wait_for()
    assert not errors, errors
    browser.close()
    print("PASS: 3-lap replay, clock, grid, finish, mobile, 10-lap drive, benchmark")
