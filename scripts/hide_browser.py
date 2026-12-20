"""Exercise every Hide & Seek screen, capture the local UI and encode a replay."""

import json
import os
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright


def record(page, bar, path):
    # Publish only fully encoded files so an interrupted recording
    # cannot replace a playable clip.
    pending = path.with_suffix(".tmp.mp4")
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            "6",
            "-vcodec",
            "mjpeg",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(pending),
        ],
        stdin=subprocess.PIPE,
    )
    end = int(bar.get_attribute("max"))
    for i in range(end + 1):
        bar.fill(str(i))
        page.evaluate(
            "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
        )
        frame = page.screenshot(type="jpeg", quality=93)
        process.stdin.write(frame * (6 if i in (0, end) else 1))
    process.stdin.close()
    assert process.wait() == 0
    pending.replace(path)


def check():
    hiding = bool(os.getenv("HIDER"))
    out = Path("runs/flee-screens" if hiding else "runs/hide-screens")
    out.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(20000)
        clip_only = hiding and os.getenv("HIDER_CLIP_ONLY")
        page.goto(os.getenv("AGON_URL", "http://127.0.0.1:8126") + "/#hide")

        def click(name):
            page.get_by_role("button", name=name, exact=True).click()

        def select(name, value):
            page.get_by_role("combobox", name=name, exact=True).select_option(value)

        def grid():
            page.wait_for_function(
                "document.querySelectorAll('.hs-tile canvas').length===9"
            )

        def snap(name):
            page.wait_for_timeout(130)
            page.screenshot(path=str(out / (name + ".png")), full_page=True)
            assert page.evaluate("document.body.scrollWidth<=innerWidth"), name
            print(name, flush=True)

        grid()
        if clip_only:
            click("Hider")
            page.get_by_label("Seeker", exact=True).wait_for()
            select("Seeker", "5")
            select("Shutter delay", "10")
            click("Run")
            page.get_by_text(
                "vs Transformer · 10 shutter ticks · 6 tiles / 90°", exact=True
            ).wait_for()
            grid()
            click("Pause")
            record(page, page.get_by_label("Timeline"), out / "Hider.mp4")
            assert not errors, errors
            browser.close()
            print("Hider recording OK", flush=True)
            return
        if hiding:
            click("Hider")
            grid()
            page.get_by_label("Seeker", exact=True).wait_for()
            select("Seeker", "1")
            click("Run")
            grid()
        assert page.locator(".hs-tile canvas").first.evaluate(
            "c => c.width === 29*40 && c.height === 19*40"
        )
        bar = page.get_by_label("Timeline")
        click("Pause")
        bar.fill("8")
        snap("arena")
        page.locator(".hs-switch button").nth(2).click()
        click("Pause")
        bar.fill("5")
        click("Hider view" if hiding else "Seeker view")
        snap("hider" if hiding else "seeker")
        click("Spectator")
        page.get_by_label("Vision cones" if hiding else "Seeker cone").uncheck()
        page.get_by_label("Vision cones" if hiding else "Seeker cone").check()
        click("Next frame")
        click("Previous frame")
        assert bar.input_value() == "5"
        click("All hiders" if hiding else "All seekers")
        grid()
        select("Seeker" if hiding else "Hider", "5" if hiding else "2")
        grid()
        select("Shutter delay", "10")
        grid()
        select("Middle checkpoint", "1000000")
        click("Run")
        grid()
        click("Pause")
        bar.fill("20")
        snap("long")
        with page.expect_download() as info:
            click("Export replay")
        data = json.loads(info.value.path().read_text())
        assert len(data["matches"]) == 9 and data["config"]["delay"] == 10
        assert data["game"] == ("hide-flee-1" if hiding else "hide-2")
        if hiding:
            assert data["role"] == "hider"
            assert all(
                m["result"]["opponent"] == "Transformer" for m in data["matches"]
            )
            assert all("opponentAction" in m["decisions"][0] for m in data["matches"])
        assert all(len(m["frames"][0]["cells"]) == 29 * 19 for m in data["matches"])
        if os.getenv("HIDE_VIDEO"):
            path = out / ("Hider.mp4" if hiding else "Hide-and-Seek.mp4")
            record(page, bar, path)
        select("Policy history", "repeat")
        click("Run")
        grid()
        click("Pause")
        bar.press("End")
        snap("repeat")
        click("Play")
        page.wait_for_selector(".hs-detail canvas")
        page.keyboard.press("ArrowRight")
        page.get_by_text("1 / 96 moves", exact=True).wait_for()
        click("Restart")
        page.get_by_text("0 / 96 moves", exact=True).wait_for()
        snap("play")
        select("Shutter delay", "2")
        click("Run")
        page.wait_for_selector(".hs-detail canvas")
        route = (
            ["ArrowRight"] * 4
            if hiding
            else ["ArrowRight"] * 6 + ["ArrowDown"] * 4 + ["ArrowRight"] * 5
        )
        for tick, key in enumerate(route, 1):
            page.keyboard.press(key)
            page.get_by_text(f"{tick} / 96 moves", exact=True).wait_for()
        snap("pursuit")
        click("Hider view" if hiding else "Seeker view")
        snap("pursuit-seeker")
        click("Spectator")
        select("Shutter delay", "10")
        click("Research")
        page.wait_for_function("document.querySelector('.hide img')?.naturalWidth>0")
        if hiding:
            page.get_by_text(
                "Escape rate against trained seekers", exact=True
            ).wait_for()
            with page.expect_download() as info:
                page.get_by_text("Matches CSV", exact=True).click()
            assert info.value.suggested_filename == "matches.csv"
        snap("research")
        select("Evaluated checkpoint", "0")
        with page.expect_download() as info:
            page.get_by_text("summary CSV", exact=True).click()
        assert info.value.suggested_filename == "summary.csv"
        page.set_viewport_size({"width": 390, "height": 844})
        snap("research-mobile")
        click("Arena")
        grid()
        snap("mobile")
        select("Training run", "flee-demo" if hiding else "hide-demo")
        click("Run")
        grid()
        assert page.get_by_label("Middle checkpoint").input_value() == "50000"
        if hiding:
            click("Seeker")
            click("Run")
            grid()
            page.get_by_role("button", name="Seeker view", exact=True).wait_for()
        select("Game", "tank")
        page.wait_for_selector(".tank-tile")
        select("Game", "velocity")
        page.wait_for_selector(".lane canvas")
        assert not errors, errors
        browser.close()
        print("Browser OK", flush=True)


if __name__ == "__main__":
    check()
