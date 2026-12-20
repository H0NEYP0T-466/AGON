"""Matched-seed tests, exported traces and a reproducible training archive."""

import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .game import DELAYS, LENGTHS, MODES, PADS, SYMBOLS, VERSION, scenarios, score
from .learn import INTERVAL, KINDS, STEPS, evaluate, load, replay, train

SOURCES = ("vault/__init__.py", "vault/game.py", "vault/learn.py", "vault/report.py")
TEST = 480000
VALID = 470000


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plots(root, summary, curve):
    for name in ("learning", "benchmark", "delay"):
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        for kind in KINDS:
            if name == "learning":
                rows = [r for r in curve if r["kind"] == kind]
                x = [r["step"] / 1e6 for r in rows]
                y = [r["accuracy"] * 100 for r in rows]
                title = "Validation · mean slot accuracy across five lengths"
                label = "Pad decisions (millions)"
                metric = "Correct slots (%)"
            else:
                rows = [
                    r
                    for r in summary
                    if r["kind"] == kind
                    and r["mode"] == "memory"
                    and (r["delay"] == 2 if name == "benchmark" else r["length"] == 8)
                ]
                x = [r["length" if name == "benchmark" else "delay"] for r in rows]
                y = [r["success"] * 100 for r in rows]
                title = (
                    "Held-out exact recall · 2 blank ticks"
                    if name == "benchmark"
                    else "Held-out exact recall · 8 symbols"
                )
                label = "Sequence length" if name == "benchmark" else "Blank ticks"
                metric = "Vaults opened (%)"
                ax.set_xticks(x)
            ax.plot(x, y, marker=".", label=kind)
        ax.set(title=title, xlabel=label, ylabel=metric, ylim=(-3, 104))
        ax.legend(ncol=2)
        ax.grid(alpha=0.2)
        for ext in ("png", "pdf"):
            fig.savefig(root / f"{name}.{ext}", dpi=180)
        plt.close(fig)


def experiment(root, device="cpu", steps=STEPS, seed=475, n=100, resume=False):
    if steps < 2 * INTERVAL or steps % (2 * INTERVAL):
        raise ValueError("Use a multiple of 200k pad decisions")
    torch.set_num_threads(1)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    saved = list(range(0, steps + 1, INTERVAL))
    test = range(TEST, TEST + n)
    val = range(VALID, VALID + 50)
    cases = {l: scenarios(test, l) for l in LENGTHS}
    valid = {l: scenarios(val, l) for l in LENGTHS}
    summary, episodes, curve, compute = [], [], [], []
    for kind in KINDS:
        train(root, kind, seed, steps, device, resume)
        for step in saved:
            net = load(root, kind, step)
            acc = [evaluate(net, val, l, 2, cases=valid[l])[0].mean() for l in LENGTHS]
            curve.append({"kind": kind, "step": step, "accuracy": float(np.mean(acc))})
            if step in (0, steps // 2, steps):
                (root / kind / f"replay_{step}.json").write_text(
                    json.dumps(replay(net, 466, 5, 2, "memory"))
                )
        state = torch.load(
            root / kind / f"{steps}.pt", weights_only=True, map_location="cpu"
        )
        start = time.perf_counter()
        for _ in range(50):
            evaluate(net, None, 8, 2, cases=tuple(a[:1] for a in valid[8]))
        compute.append(
            {
                "kind": kind,
                "parameters": sum(p.numel() for p in net.parameters()),
                "seconds": state["elapsed"],
                "episodes": state["episodes"],
                "cpu_ms_per_code": (time.perf_counter() - start) * 20,
            }
        )
        for length in LENGTHS:
            for delay in DELAYS:
                for mode in MODES:
                    key = {"kind": kind, "length": length, "delay": delay, "mode": mode}
                    hits, choices, _, _ = evaluate(
                        net, test, length, delay, mode, cases[length]
                    )
                    returns = score(hits).sum(1)
                    prefix = hits.cumprod(1).sum(1)
                    summary.append(
                        {
                            **key,
                            "n": n,
                            "success": float(hits.all(1).mean()),
                            "prefix": float(prefix.mean()),
                            "accuracy": float(hits.mean()),
                            "return": float(returns.mean()),
                            "positions": hits.mean(0).tolist(),
                        }
                    )
                    for i, s in enumerate(test):
                        episodes.append(
                            {
                                **key,
                                "seed": s,
                                "prefix": int(prefix[i]),
                                "return": float(returns[i]),
                                "correct": "".join(map(str, hits[i].astype(int))),
                                "actions": "".join(map(str, choices[i])),
                            }
                        )
    for name, rows in (
        ("summary", summary),
        ("episodes", episodes),
        ("validation", curve),
        ("compute", compute),
    ):
        write(root / f"{name}.csv", rows)
    plots(root, summary, curve)
    for name in SOURCES:
        dst = root / "source" / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(name, dst)
    meta = {
        "game": VERSION,
        "seed": seed,
        "steps": steps,
        "n": n,
        "kinds": KINDS,
        "actions": PADS,
        "symbols": SYMBOLS,
        "lengths": LENGTHS,
        "delays": DELAYS,
        "modes": MODES,
        "checkpoints": saved,
        "torch": str(torch.__version__),
        "device": device,
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "origin": "Kaggle" if Path("/kaggle/working").exists() else "Local",
        "test_start": TEST,
        "validation_start": VALID,
        "files": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        },
    }
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(shutil.make_archive(str(root), "zip", root), flush=True)

