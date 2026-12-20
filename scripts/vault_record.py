"""Render the UI clock at ten frames per symbol, including pad movement."""

import os
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path("runs/vault-screens")
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    page.goto(
        os.getenv("AGON_URL", "http://127.0.0.1:8126") + "/#vault",
        wait_until="networkidle",
    )
    page.wait_for_selector(".vault-tile")
    page.evaluate("document.fonts.ready")
    total = int(page.get_by_label("Timeline").get_attribute("max"))
    # Drive the actual animation with deterministic timestamps, independent
    # of the host screenshot speed. Hold each flash for one symbol interval.
    page.add_style_tag(content=".vault-flash{animation:none}")
    page.evaluate("""() => {
      window.requestAnimationFrame = f => { window.frame = f; return 1; };
      performance.now = () => 0;
      document.querySelector("footer .play").click();
    }""")
    pending = out / "vault.tmp.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-framerate",
        "200/17",
        "-vcodec",
        "mjpeg",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(pending),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(total * 10 + 1):
        page.evaluate(
            """async i=>{
          window.frame(i * 85 + 0.1);
          await new Promise(r=>setTimeout(r,15));
          for (const el of document.querySelectorAll('.vault-flash'))
              el.style.opacity=(i%10===0?'0':'1');
        }""",
            i,
        )
        frame = page.screenshot(type="jpeg", quality=92, timeout=10000)
        proc.stdin.write(frame * (24 if i == total * 10 else 1))
        if i % 40 == 0:
            print(i, flush=True)
    proc.stdin.close()
    assert proc.wait() == 0
    assert int(page.get_by_label("Timeline").input_value()) == total
    pending.replace(out / "Sequence-Vault.mp4")
    browser.close()
