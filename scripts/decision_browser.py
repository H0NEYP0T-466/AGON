"""Compare the visible next moves with the actual API responses from make start."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright


def check():
    out = Path("runs/moves-screens")
    out.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        responses = {}

        def capture(response):
            path = urlsplit(response.url).path
            if path.startswith("/api/"):
                responses[path] = response

        page.on("response", capture)

        def click(name):
            page.get_by_role("button", name=name, exact=True).click()

        def snap(name):
            page.screenshot(path=out / f"{name}.png", full_page=True)
            assert page.evaluate("document.body.scrollWidth<=innerWidth"), name
            print(name, flush=True)

        def verify(decision, actions, indices=None):
            label = actions[decision["action"]]
            assert page.locator(".next-move h3").inner_text() == f"Next move · {label}"
            rows = page.locator(".next-move .prob")
            expected = indices or range(len(actions))
            assert rows.count() == len(expected)
            for row, j in zip(rows.all(), expected, strict=True):
                assert row.inner_text().startswith(actions[j])
                assert row.locator("data").inner_text() == f"{decision['probs'][j]:.1%}"

        def summaries(cells):
            tiles = page.locator(".move-summary").all()
            assert len(tiles) == 9
            for tile, cell in zip(tiles, cells, strict=True):
                d = cell["decisions"][0]
                assert tile.locator("b").inner_text() == actions[d["action"]]
                assert tile.inner_text().endswith(f"{d['probs'][d['action']]:.1%}")

        def resize(width):
            page.set_viewport_size({"width": width, "height": 740})
            page.wait_for_timeout(100)
            assert page.evaluate("document.body.scrollWidth<=innerWidth")
            assert page.locator(".tower, .move-summary").evaluate_all(
                "els => els.every(e => e.scrollWidth <= e.clientWidth + 1 && "
                "e.scrollHeight <= e.clientHeight + 1)"
            ), width

        page.goto(os.getenv("AGON_URL", "http://127.0.0.1:8126"))
        page.wait_for_selector(".lane canvas")
        actions = responses["/api/run"].json()["actions"]
        cars = responses["/api/comparisons"].json()["cells"]
        summaries(cars)
        snap("grid")
        for width in (390, 1024, 1440):
            resize(width)
        bar = page.get_by_label("Replay timeline")
        for cell in cars[6:]:
            click(f"Final {cell['kind']} details")
            for t in (0, 11, 4):
                bar.fill(str(t))
                verify(cell["decisions"][t], actions)
            bar.press("End")
            assert not page.locator(".next-move").count()
            click("All cars")
        click("Reset")
        click("Combined")
        click("Highlight LSTM-Final")
        bar.fill("13")
        verify(cars[7]["decisions"][13], actions)
        snap("combined")
        for width in (1024, 390, 1440):
            resize(width)
        bar.press("End")
        assert not page.locator(".next-move").count()
        click("Reset")
        page.get_by_label("Game", exact=True).select_option("tank")
        page.wait_for_selector(".tank-tile canvas")
        actions = responses["/api/tank/run"].json()["actions"]
        bar = page.get_by_label("Timeline", exact=True)
        click("Reset")
        summaries(responses["/api/tank/replay"].json())
        snap("battle")
        for width in (390, 1024, 1440):
            resize(width)
            if width == 390:
                snap("mobile")
        for mode in ("battle", "specialist", "mixed"):
            if mode == "specialist":
                click("Survival")
                click("Run")
            elif mode == "mixed":
                page.get_by_label("Survival policy").select_option("mixed")
                click("Run")
            page.wait_for_selector(".tank-tile canvas")
            cells = responses["/api/tank/replay"].json()
            for i in (6, 7, 8):
                page.locator(".tank-tile").nth(i).click()
                click("Reset")
                bar.fill("7")
                indices = [0, 1, 2, 8, 9] if mode == "specialist" else None
                verify(cells[i]["decisions"][7], actions, indices)
                bar.press("End")
                assert not page.locator(".next-move").count()
                click("All agents")
            print(mode, "OK", flush=True)
        click("Duels")
        page.wait_for_selector(".move-switch")
        click("Reset")
        bar.fill("5")
        d = responses["/api/tank/replay"].json()[0]["decisions"][5]
        verify(d, actions)
        page.locator(".move-switch button").last.click()
        verify(d["opponent"], actions)
        snap("duel")
        resize(390)
        verify(d["opponent"], actions)
        resize(1440)
        page.get_by_label("Game", exact=True).select_option("hide")
        for role in ("Seeker", "Hider"):
            if role == "Hider":
                click(role)
                click("Run")
            page.wait_for_selector(".hs-tile canvas")
            actions = responses["/api/hide/run"].json()["actions"]
            cell = responses["/api/hide/replay"].json()[7]
            page.locator(".hs-switch button").nth(2).click()
            click("Reset")
            bar.fill(str(len(cell["prep"]) + 2))
            verify(cell["decisions"][2], actions)
            print(role, "OK", flush=True)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    check()
