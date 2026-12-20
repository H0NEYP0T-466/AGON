"""Verify a completed full run before using it in the lab."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agon.experiment import digest, model_at, read
from agon.policy import KINDS
from agon.train import BATCH
from agon.velocity import Velocity


def audit(root):
    torch.set_num_threads(1)
    m = json.loads((root / "manifest.json").read_text())
    steps = m["steps"]
    checkpoints = m.get(
        "checkpoints", sorted({0, steps // 2, steps, *range(100000, steps + 1, 100000)})
    )
    if "checkpoints" in m:
        assert checkpoints == sorted(
            {
                0,
                steps // 2,
                steps,
                *range(BATCH, min(100000, steps) + 1, BATCH),
                *range(100000, steps + 1, 100000),
            }
        )
    for file, checksum in m["files"].items():
        assert digest(root / file) == checksum, file
    vals = read(root / "summary.csv")
    episodes = read(root / "episodes.csv")
    n = m["test_episodes"]
    assert len(vals) == 24 and len(episodes) == 24 * n
    for k in KINDS:
        folder = root / k
        updates = read(folder / "training.csv")
        assert [int(s["step"]) for s in updates] == list(range(BATCH, steps + 1, BATCH))
        assert np.isfinite([float(x["loss"]) for x in updates]).all()
        assert len(read(folder / "validation.csv")) == 32 * len(checkpoints)
        for j in checkpoints:
            net = model_at(folder / f"{j}.pt", k, j)
            assert all(t.isfinite().all() for t in net.parameters())
            if j in (0, steps // 2, steps):
                replay = json.loads((folder / f"replay_{j}.json").read_text())
                v = Velocity()
                v.reset(466)
                assert len(replay["frames"]) == len(replay["decisions"]) + 1
                for i, action in enumerate(replay["decisions"]):
                    np.testing.assert_allclose(
                        v.frame(), replay["frames"][i], atol=0.0001
                    )
                    assert int(np.argmax(action["probs"])) == action["action"]
                    v.step(action["action"])
                np.testing.assert_allclose(v.frame(), replay["frames"][-1], atol=0.0001)
                for d in ("standard", "hard"):
                    targets = [
                        r
                        for r in vals
                        if r["kind"] == k
                        and int(r["step"]) == j
                        and r["difficulty"] == d
                    ]
                    rows = [
                        r
                        for r in episodes
                        if r["kind"] == k
                        and int(r["step"]) == j
                        and int(r["hard"]) == int(d == "hard")
                    ]
                    assert len(targets) == 1 and len(rows) == n
                    assert {int(r["seed"]) for r in rows} == set(
                        range(410000, 410000 + n)
                    )
                    assert all(
                        sum(int(r[key]) for key in ("lap", "crash", "timeout")) == 1
                        for r in rows
                    )
                    for field, metric in [
                        ("lap", "lap_rate"),
                        ("crash", "crash_rate"),
                        ("timeout", "timeout_rate"),
                        ("score", "reward"),
                    ]:
                        np.testing.assert_allclose(
                            np.mean([float(r[field]) for r in rows]),
                            float(targets[0][metric]),
                        )
        print(
            k,
            len(checkpoints),
            "checkpoints,",
            len(updates),
            "updates, 3 replays verified",
        )
    print(
        "PASS",
        len(episodes),
        "evaluation episodes and",
        len(m["files"]),
        "file digests",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
