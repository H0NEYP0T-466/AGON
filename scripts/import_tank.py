"""Validate a Tank Arena export before activating it in the app."""

import argparse
import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

import torch

from tank.learn import ACTIONS, KINDS, LIMIT, VERSION, checkpoints, load
from tank.report import aggregate, read


def same_frame(a, b):
    """Allow float32 rounding in CPU/GPU turret forecasts and shell positions."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_frame(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_frame(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=3.1e-5)
    return a == b


def validate(root, m):
    steps = m["steps"]
    if (
        m["game"] != VERSION
        or m["kinds"] != list(KINDS)
        or m["actions"] != list(ACTIONS)
        or m["limit"] != LIMIT
        or m["checkpoints"] != checkpoints(steps)
    ):
        raise ValueError("Incompatible environment or checkpoint list")
    for k in KINDS:
        for step in m["checkpoints"]:
            net = load(root, k, step)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError(f"Nonfinite weights: {k} {step}")
        state = torch.load(
            root / k / "resume.pt", map_location="cpu", weights_only=True
        )
        if (
            state["step"] != steps
            or state["config"]["seed"] != m["seed"]
            or not all(
                torch.equal(p, state["weights"][key])
                for key, p in net.state_dict().items()
            )
        ):
            raise ValueError(f"Invalid resume checkpoint: {k}")
        if int(read(root / k / "training.csv")[-1]["step"]) != steps:
            raise ValueError("Incomplete training log")
    for summary, raw, keys, start, count in [
        (
            "summary",
            "episodes",
            ("kind", "step", "battle", "hard", "reset"),
            410000,
            64,
        ),
        ("duels", "games", ("left", "right"), 450000, 6),
    ]:
        groups = {}
        for row in read(root / (raw + ".csv")):
            key = tuple(row.pop(k) for k in keys)
            groups.setdefault(key, []).append({k: float(v) for k, v in row.items()})
        if len(groups) != count:
            raise ValueError("Missing evaluations")
        for row in read(root / (summary + ".csv")):
            fixtures = groups.pop(tuple(row.pop(k) for k in keys))
            if [r["seed"] for r in fixtures] != list(
                range(start, start + m["n"])
            ) or aggregate(fixtures) != {k: float(v) for k, v in row.items()}:
                raise ValueError("Results disagree with match logs")
        if groups:
            raise ValueError("Missing summary rows")
    for name in ("benchmark", "compute", "learning", "history"):
        for ext in ("png", "pdf"):
            if not (root / f"{name}.{ext}").is_file():
                raise ValueError(f"Missing {name} plot")


def install(archive, dest, validator=validate):
    torch.set_num_threads(1)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(archive) as z,
        tempfile.TemporaryDirectory(dir=dest.parent) as tmp,
    ):
        root = Path(tmp)
        m = json.loads(z.read("manifest.json"))
        if sorted(
            entry.filename for entry in z.infolist() if not entry.is_dir()
        ) != sorted([*m["files"], "manifest.json"]):
            raise ValueError("Invalid inventory")
        for rel, digest in m["files"].items():
            if (
                Path(rel).is_absolute()
                or ".." in Path(rel).parts
                or str(Path(rel)) != rel
            ):
                raise ValueError("Invalid path")
            data = z.read(rel)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Checksum mismatch " + rel)
            path = root / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        (root / "manifest.json").write_bytes(z.read("manifest.json"))
        validator(root, m)
        root.rename(dest)
        print("Verified", len(m["files"]), "files and installed", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--dest", default=Path("runs/tank"), type=Path)
    args = p.parse_args()
    install(args.archive, args.dest)
