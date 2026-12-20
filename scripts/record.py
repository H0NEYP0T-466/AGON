"""Capture every decision from the actual UI, independent of browser playback speed."""

import argparse
import os
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright


def capture(hard_track=None, tank=False, follow=False, survival=False):
    out = Path("runs/tank-screens" if tank else "runs/screens")
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
        page = browser.new_page(
            viewport={"width": 1600, "height": 1000 if tank else 900}
        )
        page.goto(
            os.getenv("AGON_URL", "http://127.0.0.1:8126") + ("/#tank" if tank else ""),
            wait_until="networkidle",
        )
        if tank:
            page.wait_for_selector(".tank-tile")
            page.get_by_role(
                "button", name="Survival" if survival else "Battle", exact=True
            ).click()
            if survival:
                page.get_by_role("button", name="Run", exact=True).click()
            page.wait_for_selector(".tank-tile")
            if follow:
                page.locator(".model-switch button").nth(2 if survival else 3).click()
                page.wait_for_selector(".tank-detail" if survival else ".telemetry")
            page.get_by_role("button", name="Reset", exact=True).click()
        else:
            page.wait_for_function(
                "document.querySelectorAll('.lane canvas').length===9"
            )
        if hard_track is not None:
            page.get_by_label("Difficulty").select_option("hard")
            page.wait_for_function(
                "document.querySelectorAll('.lane canvas').length===9"
            )
            page.get_by_label("Seed", exact=True).fill(str(hard_track))
            page.get_by_role("button", name="Run", exact=True).click()
            page.wait_for_function(
                "document.querySelectorAll('.lane canvas').length===9"
            )
        page.evaluate("document.fonts.ready")
        slider = page.locator("input[type=range]")
        total = int(slider.get_attribute("max"))
        suffix = "" if hard_track is None else f"-hard-{hard_track}"
        video = out / ("Tank-Arena.mp4" if tank else f"Velocity{suffix}.mp4")
        if follow:
            video = out / ("Survival.mp4" if survival else "Turret-tracking.mp4")
        # Fetch each replay tick once. Hold the first and last images briefly for slides.
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            "15" if tank else "18",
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
            str(video),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for tick in range(total + 1):
                slider.evaluate(
                    """async (el,t) => {
                    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,t)
                    el.dispatchEvent(new Event('input',{bubbles:true}))
                    await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))
                }""",
                    tick,
                )
                if tank:
                    assert int(slider.input_value()) == tick
                else:
                    assert int(page.locator(".frame").inner_text().split()[0]) == tick
                frame = page.screenshot(type="jpeg", quality=95)
                if tick == total // 3:
                    page.screenshot(
                        path=str(
                            out
                            / (
                                "evasion.png"
                                if survival
                                else "turret.png"
                                if follow
                                else "combat.png"
                                if tank
                                else f"racing{suffix}.png"
                            )
                        )
                    )
                for _ in range(15 if tick in (0, total) else 1):
                    proc.stdin.write(frame)
                if tick % 50 == 0:
                    print("Captured frame", tick, "of", total, flush=True)
        finally:
            proc.stdin.close()
            status = proc.wait()
            browser.close()
        if status:
            raise RuntimeError(status)
        print(video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-track", type=int)
    parser.add_argument("--tank", action="store_true")
    parser.add_argument("--survival", action="store_true")
    args = parser.parse_args()
    if args.survival:
        capture(tank=True, follow=True, survival=True)
    else:
        capture(args.hard_track, args.tank)
        if args.tank:
            capture(tank=True, follow=True)
