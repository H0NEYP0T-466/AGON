"""Test Sequence Vault from the same page and controls used for the live demo."""

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path("runs/vault-screens")
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    base = os.getenv("AGON_URL", "http://127.0.0.1:8126")
    page.goto(base + "/#vault")

    def click(label):
        page.get_by_role("button", name=label, exact=True).click()

    def select(label, opt):
        page.get_by_label(label, exact=True).select_option(opt)

    def snap(name):
        page.wait_for_timeout(125)
        page.screenshot(path=out / (name + ".png"), full_page=True)
        assert page.evaluate("document.body.scrollWidth<=innerWidth"), name
        print(name, flush=True)

    def grid():
        page.wait_for_function("document.querySelectorAll('.vault-tile').length===9")

    grid()
    snap("arena")
    bar = page.get_by_label("Timeline")
    select("Speed", "4")
    click("Play replay")
    page.wait_for_timeout(600)
    click("Pause")
    assert int(bar.input_value()) > 0
    bar.fill("11")
    snap("recall")
    with page.expect_download() as d:
        click("Export replay")
    race = json.loads(d.value.path().read_text())
    page.locator(".vault-tile").nth(7).click()
    snap("inspect")
    assert page.locator(".prob").count() == 4
    for i, prob in enumerate(race["cells"][7]["decisions"][1]["probs"]):
        assert page.locator(".prob data").nth(i).inner_text() == f"{prob:.1%}"
    click("Previous frame")
    click("Next frame")
    click("All models")
    bar.press("End")
    snap("result")
    select("Checkpoint", "100000")
    grid()
    select("Sequence length", "16")
    grid()
    select("Blank delay", "12")
    grid()
    select("Recall mode", "cleared")
    click("Run")
    grid()
    page.set_viewport_size({"width": 390, "height": 845})
    snap("mobile")
    click("Research")
    page.wait_for_selector(".vault-heat")
    snap("research-mobile")
    page.set_viewport_size({"width": 1440, "height": 940})
    select("Sequence length", "8")
    select("Blank delay", "2")
    select("Recall mode", "memory")
    page.wait_for_function("document.querySelector('.research img').naturalWidth>0")
    snap("research")
    with page.expect_download() as download:
        page.get_by_text("summary.csv", exact=True).click()
    assert download.value.suggested_filename == "summary.csv"
    click("Play")
    select("Sequence length", "3")
    select("Blank delay", "0")
    click("Run")
    click("Start sequence")
    page.locator(".vault-keys button:enabled").first.wait_for()
    snap("play")
    for symbol in race["code"][:3]:
        page.locator(".vault-keys button").nth(race["pads"].index(symbol)).click()
    page.get_by_text("Vault opened", exact=True).wait_for()
    click("Arena")
    grid()
    select("Training run", "vault-local")
    click("Run")
    grid()
    assert page.get_by_label("Checkpoint").input_value() == "100000"
    select("Game", "hide")
    page.wait_for_selector(".hs-tile")
    select("Game", "vault")
    grid()
    assert not errors, errors
    print("Sequence Vault browser OK")
    browser.close()
