"""Run against make start using Python Playwright and its installed Chromium."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def browser_check():
    out = Path("runs/screens")
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda e: print(e.text) if e.type == "error" else None)
        page.goto(
            os.getenv("AGON_URL", "http://127.0.0.1:8126"), wait_until="networkidle"
        )

        def expect_grid():
            page.wait_for_function(
                "document.querySelectorAll('.lane canvas').length===9", timeout=45000
            )

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        def snap(name):
            page.wait_for_timeout(200)
            page.screenshot(path=str(out / f"{name}.png"), full_page=True)

        expect_grid()
        snap("start")
        slider = page.get_by_label("Replay timeline")
        clock = page.get_by_label("Race time")
        assert clock.inner_text() == "00:00.000"
        click("Combined")
        page.wait_for_selector(".race-map canvas")
        assert page.locator(".standing time").count() == 9
        snap("combined-start")
        click("Forward one frame")
        assert clock.inner_text() == "00:00.056"
        click("Grid")
        expect_grid()
        assert slider.input_value() == "1"
        assert page.locator(".car-time").first.inner_text() == "00:00.056"
        click("Play")
        page.wait_for_timeout(1300)
        click("Pause")
        assert int(page.locator("input[type=range]").input_value()) > 1
        click("Back one frame")
        click("Forward one frame")
        page.locator("input[type=range]").press("End")
        snap("arena")
        click("Final Transformer details")
        click("Reset")
        page.wait_for_selector(".prob")
        snap("inspect")
        click("All cars")
        middle = page.get_by_label("Middle checkpoint")
        if middle.locator('option[value="1000000"]').count():
            middle.select_option("100000")
            click("Run")
            expect_grid()
            assert "100,000 steps" in page.locator(".row").nth(1).inner_text()
            page.locator("input[type=range]").press("End")
            snap("early")
            middle.select_option("1000000")
            expect_grid()
        page.get_by_label("Difficulty").select_option("hard")
        expect_grid()
        page.get_by_label("Seed", exact=True).fill("410048")
        click("Run")
        expect_grid()
        click("Combined")
        if middle.locator('option[value="1000000"]').count():
            middle.select_option("100000")
            click("Run")
            page.get_by_role("button", name="Highlight RNN-100k").wait_for()

        def seek(t):
            slider.evaluate(
                """(el,t) => {
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,t)
                el.dispatchEvent(new Event('input',{bubbles:true}))
            }""",
                t,
            )

        seek(90)
        assert clock.inner_text() == "00:05.000"
        snap("combined")
        if (
            middle.count()
            and page.get_by_label("Training run").input_value() == "velocity"
        ):
            final = page.get_by_role("button", name="Highlight RNN-Final")
            assert final.locator("time").inner_text() == "00:04.500"
            assert final.locator(".Crash").count() == 1
            click("Highlight RNN-100k")
            snap("highlight")
            click("Follow")
            assert "scale(2.55)" in page.locator(
                ".race-map canvas"
            ).first.get_attribute("style")
            snap("follow")
            click("Play")
            page.wait_for_timeout(400)
            click("Pause")
            assert int(slider.input_value()) > 90
            click("Overview")
            click("Highlight RNN-100k")
            slider.press("End")
            assert (
                page.get_by_role("button", name="Highlight RNN-100k")
                .locator("time")
                .inner_text()
                == "00:08.556"
            )
            snap("combined-finish")
            seek(90)
        click("Labels")
        click("Grid")
        expect_grid()
        assert slider.input_value() == "90"
        assert clock.inner_text() == "00:05.000"
        click("Research")
        page.get_by_label("Test tracks").select_option("hard")
        assert page.locator("tbody tr").count() == 4
        with page.expect_download() as info:
            page.get_by_text("Summary CSV").click()
        assert info.value.suggested_filename == "summary.csv"
        with page.expect_download() as archive:
            page.get_by_text("Full ZIP").click()
        import zipfile

        with zipfile.ZipFile(archive.value.path()) as saved:
            assert saved.testzip() is None
        snap("research")
        picker = page.get_by_label("Training run")
        if (
            picker.locator('option[value="velocity-cpu"]').count()
            and picker.input_value() != "velocity-cpu"
        ):
            initial = picker.input_value()
            picker.select_option("velocity-cpu")
            page.get_by_text("training seed 467", exact=False).wait_for()
            snap("research-cpu")
            picker.select_option(initial)
            page.locator("tbody tr").first.wait_for()
        click("Drive")
        page.get_by_text("Ready", exact=True).wait_for()
        page.keyboard.down("ArrowUp")
        page.wait_for_timeout(650)
        page.keyboard.up("ArrowUp")
        snap("drive")
        assert page.locator(".stats b").last.inner_text().split()[0] != "0"
        click("Restart")
        page.get_by_text("Ready", exact=True).wait_for()
        click("Arena")
        page.set_viewport_size({"width": 390, "height": 844})
        expect_grid()
        snap("mobile")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        click("Combined")
        page.wait_for_selector(".race-map canvas")
        assert page.evaluate(
            "document.querySelector('footer').getBoundingClientRect().bottom <= document.querySelector('.tower').getBoundingClientRect().top"
        )
        seek(90)
        snap("combined-mobile")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        if middle.locator('option[value="30000/early"]').count():
            middle.select_option("30000/early")
            click("Run")
            page.get_by_role("button", name="Highlight RNN-30k").wait_for(timeout=60000)
            assert picker.input_value() == "early"
            assert [
                v
                for v in middle.locator("option").evaluate_all(
                    "options=>options.map(o=>Number(o.value))"
                )
            ] == list(range(10000, 100001, 10000))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.set_viewport_size({"width": 1440, "height": 900})
            seek(60)
            snap("combined-30k")
            click("Grid")
            expect_grid()
            assert "30,000 steps" in page.locator(".row").nth(1).inner_text()
            assert "200,000 steps" in page.locator(".row").last.inner_text()
            middle.select_option("10000")
            click("Run")
            expect_grid()
            assert "10,000 steps" in page.locator(".row").nth(1).inner_text()
            page.get_by_label("Difficulty").select_option("standard")
            expect_grid()
            page.get_by_label("Seed", exact=True).fill("360000")
            click("Run")
            expect_grid()
            for step, expected in [
                (40000, ["Crash", "Crash", "Finished"]),
                (80000, ["Crash", "Finished", "Finished"]),
                (90000, ["Finished"] * 3),
            ]:
                middle.select_option(str(step))
                click("Run")
                expect_grid()
                slider.press("End")
                assert page.locator(".lane .state").all_inner_texts()[3:6] == expected
                if step == 40000:
                    snap("grid-40k")
            print("PASS: Early run 10k–100k, Standard 360000 at 40k, 80k and 90k")
        browser.close()
    assert not errors, errors
    print(
        "PASS: 9 panels, combined standings, timers, playback, inspection, scenario, benchmark, export, driving, mobile"
    )


if __name__ == "__main__":
    browser_check()
