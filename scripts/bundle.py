"""Bundle redistributable source, trained artifacts and presentation files."""

import hashlib
import json
import zipfile
from pathlib import Path


def bundle():
    base = Path("runs")
    archive = base / "AGON-complete.zip"
    paths = [
        Path(x)
        for x in [
            "README.md",
            "run_commands.txt",
            "Makefile",
            "pyproject.toml",
            "requirements.lock",
            ".gitignore",
        ]
    ]
    directories = [
        Path(d)
        for d in (
            "vault",
            "notebooks-vault",
            "runs/vault-download",
            "runs/vault-report",
            "runs/vault-screens",
            "agon",
            "tank",
            "hide",
            "notebooks-hide",
            "notebooks-flee",
            "runs/flee-report",
            "runs/flee-screens",
            "runs/flee-v1/notebooks-flee",
            "runs/flee-v1/flee-download",
            "runs/flee-v1/flee-report",
            "runs/hide-v1/notebooks-hide",
            "runs/hide-v1/hide-download",
            "runs/hide-v1/hide-report",
            "runs/hide-report",
            "runs/hide-screens",
            "notebooks-tank",
            "notebooks-survival",
            "runs/survival-download",
            "runs/tank-report",
            "runs/tank-screens",
            "runs/moves-screens",
            "runs/settings-screens",
            "runs/tank-v4/notebooks-tank",
            "runs/tank-v4/tank-download",
            "runs/tank-v3/notebooks-tank",
            "runs/tank-v3/tank-download",
            "runs/tank-v2/notebooks-tank",
            "runs/tank-v2/tank-download",
            "backend",
            "docs",
            "frontend",
            "notebooks",
            "notebooks-cpu",
            "scripts",
            "tests",
            "runs/comparison",
            "runs/screens",
            "runs/screens-cpu",
        )
    ]
    # Include the four original final hider policies for the fresh-map study.
    original = base / "flee-v1/flee"
    info = json.loads((original / "manifest.json").read_text())
    paths.append(original / "manifest.json")
    for kind in info["kinds"]:
        name = f"{kind}/{info['steps']}.pt"
        assert (
            hashlib.sha256((original / name).read_bytes()).hexdigest()
            == info["files"][name]
        )
        paths.append(original / name)
    for suffix, notebook in (("", "ppo"), ("-cpu", "cpu")):
        run = base / f"velocity{suffix}"
        meta = json.loads((run / "manifest.json").read_text())
        report = base / f"report-{meta['seed']}"
        download = base / f"download{suffix}"
        assert (report / "Results.md").is_file()
        assert (base / f"screens{suffix}" / "Velocity.mp4").is_file()
        directories.append(report)
        paths.extend(
            [
                run / "manifest.json",
                download / "AGON-Velocity.zip",
                download / f"agon-velocity-{notebook}.log",
            ]
        )
        for rel, expected in meta["files"].items():
            path = run / rel
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
            paths.append(path)
    paths.extend(
        [
            base / "hide-download/AGON-Hide.zip",
            base / "flee-download/AGON-Flee.zip",
            base / "flee-download/agon-hider.log",
            base / "flee-screens/Hider.mp4",
            base / "flee-report/Results.md",
            base / "hide-download/agon-hide-and-seek.log",
            base / "hide-screens/Hide-and-Seek.mp4",
            base / "hide-report/Results.md",
            base / "tank-download/AGON-Tank.zip",
            base / "tank-download/agon-tank-arena.log",
            base / "tank-screens/Tank-Arena.mp4",
            base / "tank-screens/Turret-tracking.mp4",
            base / "tank-report/targeting.csv",
            base / "tank-report/combat_summary.csv",
            base / "tank-report/Results.md",
            base / "tank-report/Survival.md",
            base / "tank-screens/Survival.mp4",
            base / "survival-download/AGON-Survival.zip",
        ]
    )
    for name in (
        "vault",
        "vault-local",
        "early",
        "demo",
        "tank",
        "tank-demo",
        "survival",
        "hide",
        "hide-demo",
        "flee",
        "flee-demo",
    ):
        local = base / name
        if not (local / "manifest.json").is_file():
            continue
        meta = json.loads((local / "manifest.json").read_text())
        paths.append(local / "manifest.json")
        if name not in ("vault", "tank", "survival", "hide", "flee"):
            paths.extend([base / f"{name}.zip", base / f"{name}.log"])
        for rel, expected in meta["files"].items():
            path = local / rel
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
            paths.append(path)
    for directory in directories:
        for path in directory.rglob("*"):
            if path.is_file() and not {
                "node_modules",
                "dist",
                "__pycache__",
                ".venv",
            }.intersection(path.parts):
                paths.append(path)
    assert (base / "comparison" / "final.csv").is_file()
    paths = sorted(set(paths))
    hashes = {}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for path in paths:
            data = path.read_bytes()
            hashes[str(path)] = hashlib.sha256(data).hexdigest()
            z.writestr(f"AGON/{path}", data)
        z.writestr(
            "AGON/SHA256SUMS",
            "".join(f"{digest}  {name}\n" for name, digest in hashes.items()),
        )
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name, digest in hashes.items():
            assert hashlib.sha256(z.read("AGON/" + name)).hexdigest() == digest
    print("Verified", archive, len(paths), "files", archive.stat().st_size, "bytes")


if __name__ == "__main__":
    bundle()
