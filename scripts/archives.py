"""Rebuild missing web downloads from the exact files shipped in Git."""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

DOWNLOADS = {
    "velocity": "download/AGON-Velocity.zip",
    "velocity-cpu": "download-cpu/AGON-Velocity.zip",
    "tank": "tank-download/AGON-Tank.zip",
    "survival": "survival-download/AGON-Survival.zip",
    "hide": "hide-download/AGON-Hide.zip",
    "flee": "flee-download/AGON-Flee.zip",
    "vault": "vault-download/AGON-Vault.zip",
}
PILOTS = ("demo", "early", "tank-demo", "hide-demo", "flee-demo", "vault-local")


def restore(root: Path, dest: Path):
    manifest = root / "manifest.json"
    if dest.exists() or not manifest.is_file():
        return
    data = manifest.read_bytes()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / dest.name
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            z.writestr("manifest.json", data)
            for name, digest in json.loads(data)["files"].items():
                path = (root / name).resolve()
                if (
                    not path.is_relative_to(root.resolve())
                    or str(path.relative_to(root.resolve())) != name
                ):
                    raise ValueError(f"Invalid manifest path {name}")
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {path}")
                z.writestr(name, content)
        archive.rename(dest)
        print(f"Prepared {dest}", flush=True)


if __name__ == "__main__":
    base = Path("runs")
    for run, output in DOWNLOADS.items():
        restore(base / run, base / output)
    for run in PILOTS:
        restore(base / run, base / f"{run}.zip")
