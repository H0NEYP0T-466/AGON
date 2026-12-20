"""Exercise both games on the local FastAPI build and capture presentation views."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path("runs/tank-screens")
out.mkdir(exist_ok=True, parents=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    page = browser.new_page(viewport=dict(width=1440, height=900))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(30000)
    page.goto(os.getenv("AGON_URL", "http://127.0.0.1:8126"))
    page.wait_for_selector(".lane canvas")

    def click(label):
        page.get_by_role("button", name=label, exact=True).click()

    def select(label, value):
        page.get_by_label(label, exact=True).select_option(value)

    def snap(name):
        page.wait_for_timeout(250)
        page.screenshot(path=str(out / (name + ".png")), full_page=True)
        assert page.evaluate("document.body.scrollWidth<=innerWidth"), name
        print(name, flush=True)

    def grid():
        page.wait_for_function(
            'document.querySelectorAll(".tank-tile canvas").length===9'
        )

    select("Game", "tank")
    grid()
    if page.get_by_label("Training run").input_value() == "tank":
        select("Training run", "tank-demo")
        click("Run")
        grid()
        assert page.get_by_label("Checkpoint").input_value() == "50000"
        select("Training run", "tank")
        click("Run")
        grid()
        assert page.get_by_label("Checkpoint").input_value() == "2000000"
    assert (
        page.get_by_role("button", name="Battle", exact=True).get_attribute(
            "aria-pressed"
        )
        == "true"
    )
    assert page.get_by_label("Opponent movement").input_value() == "moving"
    click("Pause")
    bar = page.get_by_label("Timeline")
    bar.fill("36")
    snap("arena")

    def verify_switches():
        for index, model in enumerate(("RNN", "LSTM", "Transformer"), 1):
            page.locator(".model-switch button").nth(index).click()
            assert model in page.locator(".tank-detail h2").inner_text()
            page.wait_for_function(
                """() => {
                const bar = document.querySelector("input[type=range]")
                return +bar.value > 0 && +bar.value < 25 &&
                    document.querySelector("footer .play").ariaLabel === "Pause"
            }""",
                timeout=4000,
            )
            # Simulate a finished shorter replay before selecting a longer one.
            bar.press("End")
            page.get_by_role("button", name="Play replay", exact=True).wait_for()
        # Restart the same model while its old timer is running.
        click("Play replay")
        page.wait_for_timeout(350)
        page.locator(".model-switch button").last.click()
        page.wait_for_timeout(200)
        assert 0 < int(bar.input_value()) < 8
        click("Pause")

    verify_switches()
    bar.fill("36")
    page.wait_for_selector(".telemetry")
    snap("tracking")
    page.get_by_label("Show aim & paths").uncheck()
    page.get_by_label("Show aim & paths").check()
    select("Targeting", "current")
    click("Run")
    grid()
    select("Targeting", "lead")
    click("Run")
    grid()
    select("Opponent movement", "fixed")
    click("Run")
    grid()
    select("Opponent movement", "moving")
    click("Run")
    grid()
    click("Survival")
    click("Run")
    grid()
    if page.get_by_label("Survival policy").count():
        assert page.get_by_label("Survival policy").input_value() == "specialist"
        verify_switches()
        bar.fill("92")
        snap("survival")
        click("All agents")
        grid()
        select("Survival policy", "mixed")
        click("Run")
        grid()
        select("Survival policy", "specialist")
        click("Run")
        grid()
    click("Reset")
    click("Next frame")
    assert bar.input_value() == "1"
    click("Previous frame")
    assert bar.input_value() == "0"
    select("Speed", "4")
    click("Play replay")
    page.wait_for_timeout(250)
    click("Pause")
    assert int(bar.input_value()) > 1
    with page.expect_download() as export:
        click("Export replay")
    assert export.value.suggested_filename.endswith(".json")
    select("Checkpoint", "10000")
    grid()
    select("Difficulty", "Hard")
    grid()
    page.get_by_role("spinbutton").fill("410048")
    click("Run")
    grid()
    click("Battle")
    click("Run")
    grid()
    click("Pause")
    bar.fill("27")
    snap("battle")
    page.locator(".tank-tile").nth(7).click()
    click("Pause")
    bar.fill("14")
    page.get_by_label("Show eight clearance rays").check()
    page.get_by_label("Show previous shell positions").check()
    snap("inspect")
    click("All agents")
    bar.press("End")
    assert page.locator(".tank-tile .out0").count() == 0
    click("Duels")
    page.wait_for_selector(".tank-detail canvas")
    click("Swap sides")
    click("Run")
    page.get_by_text("LSTM ·", exact=False).first.wait_for()
    click("Pause")

    def duel_count():
        return sum(
            map(
                int,
                page.locator(".research tbody tr")
                .first.locator("td")
                .nth(2)
                .inner_text()
                .split("/"),
            )
        )

    count = duel_count()
    click("Left start")
    assert count == 2 * duel_count()
    click("Both sides")
    snap("duel")
    click("Play")
    select("Opponent", "Transformer")
    click("Run")
    click("Start")
    page.keyboard.down("KeyA")
    page.keyboard.down("Space")
    page.get_by_text("1 shot", exact=False).wait_for()
    page.keyboard.up("Space")
    page.keyboard.up("KeyA")
    click("Pause")
    snap("manual")
    click("Reset")
    click("Research")
    page.get_by_text("Repeated frame", exact=True).wait_for()
    page.wait_for_function("document.querySelector('.tanks img')?.naturalWidth > 0")
    snap("research")
    click("Survival")
    if page.get_by_label("Survival policy").count():
        page.wait_for_function("document.querySelector('.tanks img')?.naturalWidth > 0")
        snap("survival-research")
        assert "survival-archive" in page.get_by_text("Training ZIP").get_attribute(
            "href"
        )
    click("Battle")
    select("Evaluated checkpoint", "0")
    page.set_viewport_size(dict(width=390, height=844))
    snap("mobile-research")
    click("Arena")
    grid()
    snap("mobile")
    click("Duels")
    page.wait_for_selector(".tank-detail canvas")
    snap("mobile-duels")
    select("Game", "velocity")
    page.wait_for_selector(".lane canvas")
    click("Combined")
    page.wait_for_selector(".race-map canvas")
    assert not errors, errors
    print("Browser OK")
    browser.close()
