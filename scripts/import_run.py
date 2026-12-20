"""Check a Velocity archive before activating it. No pickle execution or path traversal."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch


def install(archive, dest):
    from agon.experiment import model_at
    from agon.policy import KINDS
    from agon.velocity import VERSION

    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(archive) as z,
        tempfile.TemporaryDirectory(dir=dest.parent) as tmp,
    ):
        root = Path(tmp)
        manifest = json.loads(z.read("manifest.json"))
        if manifest["game"] != VERSION or manifest["kinds"] != list(KINDS):
            raise ValueError("Expected all four Velocity policies")
        if len(z.namelist()) != len(manifest["files"]) + 1:
            raise ValueError("Archive inventory differs")
        for rel, digest in manifest["files"].items():
            path = (root / rel).resolve()
            if not path.is_relative_to(root.resolve()) or path == root:
                raise ValueError(rel)
            data = z.read(rel)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Checksum mismatch " + rel)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        steps = manifest["steps"]
        for kind in KINDS:
            for step in (0, steps // 2, steps):
                model_at(root / kind / f"{step}.pt", kind, step)
            state = torch.load(
                root / kind / "resume.pt", weights_only=True, map_location="cpu"
            )
            if state["step"] != steps:
                raise ValueError(kind)
        for file in [
            "summary.csv",
            "episodes.csv",
            "plots/validation.png",
            "plots/trajectories.png",
        ]:
            if not (root / file).is_file():
                raise ValueError(file)
        (root / "manifest.json").write_bytes(z.read("manifest.json"))
        shutil.move(tmp, dest)
        print("Verified", len(manifest["files"]), "files. Installed", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--dest", default=Path("runs/velocity"), type=Path)
    args = p.parse_args()
    install(args.archive, args.dest)
