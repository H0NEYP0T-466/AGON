"""Verify that each Run applies one complete draft without disturbing the previous game."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

out = Path("runs/settings-screens")
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.set_default_timeout(45000)
    errors = []
    requests = []
    sockets = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("websocket", lambda ws: sockets.append(ws.url))
    page.on("request", lambda r: requests.append(r) if r.method == "POST" else None)
    base = os.getenv("AGON_URL", "http://127.0.0.1:8126")

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def select(name, value):
        page.get_by_role("combobox", name=name, exact=True).select_option(value)

    def seed(value):
        page.get_by_role("spinbutton").fill(str(value))

    def snap(name):
        page.screenshot(path=out / f"{name}.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), name

    def freeze(selector):
        page.wait_for_selector(selector)
        click("Reset")
        page.locator("input[type=range]").fill("2")
        requests.clear()
        sockets.clear()

    def pending():
        page.wait_for_selector(".setup-notice")
        page.wait_for_timeout(180)
        assert not requests and not sockets, [r.url for r in requests]
        assert page.locator("input[type=range]").input_value() == "2"

    def run(path, selector, expected):
        pending()
        with page.expect_response(
            lambda r: r.request.method == "POST" and urlsplit(r.url).path == path
        ) as res:
            click("Run")
        assert res.value.ok, res.value.text()[:250]
        page.wait_for_selector(selector)
        assert len(requests) == 1
        data = requests[0].post_data_json
        assert all(data.get(k) == v for k, v in expected.items()), data
        assert not page.locator(".setup-notice").count()
        print(path, data, flush=True)

    page.goto(base)
    freeze(".lane canvas")
    click("Shuffle seed")
    pending()
    click("Discard changes")
    assert page.get_by_role("spinbutton").input_value() == "466"
    seed(410048)
    select("Difficulty", "hard")
    select("Laps", "2")
    select("Middle checkpoint", "100000")
    snap("velocity")
    run(
        "/api/comparisons",
        ".lane canvas",
        {"hard": True, "seed": 410048, "laps": 2, "middle": 100000},
    )
    click("Combined")
    freeze(".race-map canvas")
    select("Middle checkpoint", "30000/early")
    page.get_by_label("Training run").locator('option[value="early"]').wait_for(
        state="attached"
    )
    run("/api/comparisons", ".race-map canvas", {"middle": 30000})
    assert "source=early" in requests[0].url
    click("Drive")
    page.get_by_text("Ready", exact=True).wait_for()
    sockets.clear()
    select("Laps", "3")
    seed(466)
    page.wait_for_timeout(150)
    assert not sockets
    with page.expect_websocket():
        click("Run")
    page.get_by_text("Lap 1/3", exact=True).wait_for()
    select("Game", "tank")
    freeze(".tank-tile canvas")
    click("Survival")
    select("Round time", "24")
    select("Enemy fire", "18")
    select("Difficulty", "Hard")
    select("Opponent movement", "fixed")
    seed(482)
    select("Checkpoint", "100000")
    snap("survival")
    page.set_viewport_size({"width": 390, "height": 844})
    snap("survival-mobile")
    run(
        "/api/tank/replay",
        ".tank-tile canvas",
        {
            "hard": True,
            "battle": False,
            "seconds": 24,
            "shots": 18,
            "seed": 482,
            "stationary": True,
            "middle": 100000,
        },
    )
    freeze(".tank-tile canvas")
    click("Battle")
    select("Targeting", "current")
    run("/api/tank/replay", ".tank-tile canvas", {"battle": True, "no_lead": True})
    click("Duels")
    freeze(".tank-detail canvas")
    click("Swap sides")
    seed(489)
    run(
        "/api/tank/replay",
        ".tank-detail canvas",
        {"left": "LSTM", "right": "RNN", "seed": 489},
    )
    select("Game", "hide")
    freeze(".hs-tile canvas")
    click("Hider")
    select("Seeker", "5")
    select("Policy history", "repeat")
    select("Shutter delay", "10")
    seed(498)
    snap("hide-mobile")
    run(
        "/api/hide/replay",
        ".hs-tile canvas",
        {
            "role": "hider",
            "seed": 498,
            "delay": 10,
            "neural": "Transformer",
            "forget": True,
        },
    )
    select("Game", "vault")
    freeze(".vault-tile")
    seed(480000)
    select("Sequence length", "12")
    select("Blank delay", "6")
    select("Recall mode", "cleared")
    select("Checkpoint", "200000")
    snap("vault-mobile")
    run(
        "/api/vault/replay",
        ".vault-tile",
        {"seed": 480000, "length": 12, "delay": 6, "mode": "cleared", "middle": 200000},
    )
    click("Play")
    page.get_by_text("Start sequence").wait_for()
    requests.clear()
    select("Sequence length", "3")
    select("Blank delay", "0")
    seed(461)
    page.wait_for_timeout(180)
    assert not requests
    click("Run")
    page.get_by_text("Start sequence").wait_for()
    assert len(requests) == 1 and requests[0].post_data_json["length"] == 3
    assert not errors, errors
    print("All four games passed", flush=True)
    browser.close()
