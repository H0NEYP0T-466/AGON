"""Generate reproducible report tables from a checksummed Velocity run."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt

from agon.experiment import model_at, read
from agon.policy import WINDOW
from agon.train import evaluate
from agon.velocity import OBS


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def latency(net):
    x = torch.zeros((1, WINDOW, OBS))
    for _ in range(20):
        net(x)
    times = []
    for _ in range(300):
        then = time.perf_counter_ns()
        net(x)
        times.append((time.perf_counter_ns() - then) / 1000)
    return round(float(np.median(times)), 2)


class Forget(torch.nn.Module):
    """Reset the history to the current observation before every decision."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x[:, -1:].expand_as(x))


def wilson(success, n):
    p = success / n
    z = 1.96
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / denom
    return (max(0, center - half), min(1, center + half))


def build(root):
    torch.set_num_threads(1)
    manifest = json.loads((root / "manifest.json").read_text())
    out = Path("runs") / ("report-" + str(manifest["seed"]))
    out.mkdir(exist_ok=True)
    summaries = read(root / "summary.csv")
    final = manifest["steps"]
    data = []
    extra = []
    compute = []
    for k in manifest["kinds"]:
        folder = root / k
        cfg = json.loads((folder / "config.json").read_text())
        train = read(folder / "training.csv")
        validation = read(folder / "validation.csv")
        steps = sorted({int(r["step"]) for r in validation})
        first = next(
            (
                s
                for s in steps
                if np.mean([int(r["lap"]) for r in validation if int(r["step"]) == s])
                >= 0.90
            ),
            None,
        )
        net = model_at(folder / f"{final}.pt", k, final)
        elapsed = float(train[-1]["seconds"])
        compute.append(
            {
                "model": k,
                "params": cfg["parameters"],
                "training_s": round(elapsed, 2),
                "training_steps_per_second": round(final / elapsed, 2),
                "first_validation_90_steps": first,
                "median_cpu_us": latency(net),
            }
        )
        for hard, difficulty in enumerate(("standard", "hard")):
            row = next(
                r
                for r in summaries
                if r["kind"] == k
                and r["difficulty"] == difficulty
                and int(r["step"]) == final
            )
            n = int(row["episodes"])
            wins = round(n * float(row["lap_rate"]))
            lo, hi = wilson(wins, n)
            data.append(
                {
                    "model": k,
                    "difficulty": difficulty,
                    "completed": wins,
                    "total": n,
                    "completion_percent": round(wins * 100 / n, 2),
                    "interval_low": round(100 * lo, 2),
                    "interval_high": round(100 * hi, 2),
                    "mean_return": round(float(row["reward"]), 3),
                    "mean_finish_steps": round(float(row["lap_steps"]), 2)
                    if row["lap_steps"]
                    else None,
                }
            )
        for label, model in [("normal", net), ("history_reset", Forget(net))]:
            # Additional matched hard circuits reserved for this local sensitivity test.
            for r in evaluate(model, np.arange(470000, 470100), True):
                extra.append(dict(model=k, history=label, **r))
    write_rows(out / "performance.csv", data)
    write_rows(out / "efficiency.csv", compute)
    write_rows(out / "history_check.csv", extra)
    lines = [
        "# AGON / Velocity results",
        "",
        f"Training seed {manifest['seed']} · {manifest['origin']} · {cfg['gpu'] or 'CPU'} · {final:,} transitions per model · greedy evaluation.",
        "",
        "## Final checkpoint",
        "",
        "| Model | Circuit | Lap finishes | 95% interval | Mean return | Steps per finish |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in data:
        lines.append(
            "| {model} | {difficulty} | {completed}/{total} | {interval_low:.1f}–{interval_high:.1f}% | {mean_return:.2f} | {mean_finish_steps} |".format(
                **row
            ).replace("None", "—")
        )
    lines += [
        "",
        "Wilson intervals describe variation across test tracks for each fixed policy. Each archive contains one training seed. These intervals do not measure variation between training runs. Only successful laps contribute to the last column.",
        "",
        "## Learning and compute",
        "",
        "| Model | Parameters | Seconds | Steps/s | First 90% validation | CPU forward (µs) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in compute:
        lines.append(
            "| {model} | {params:,} | {training_s} | {training_steps_per_second} | {first_validation_90_steps} | {median_cpu_us} |".format(
                **r
            ).replace("None", "—")
        )
    lines += [
        "",
        f"Training times end at the last optimizer update and include earlier validation. CPU inference uses the local {platform.machine()} machine, PyTorch {torch.__version__}, one thread, batch size one, 20 warmups and the median of 300 forward passes. The validation threshold is the first saved checkpoint reaching at least 90% on 32 circuits.",
        "",
        "## Does recent history matter?",
        "",
        "Greedy evaluation on 100 additional hard tracks (470000–470099). Reset replaces all eight observations by the current observation at every decision. This perturbs the input distribution. A decrease shows sensitivity to that perturbation. The MLP provides a sanity check.",
        "",
        "| Model | Normal | History reset | Difference (pp) |",
        "|---|---:|---:|---:|",
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, k in enumerate(manifest["kinds"]):
        values = [
            sum(r["lap"] for r in extra if r["model"] == k and r["history"] == h)
            for h in ("normal", "history_reset")
        ]
        if k == "MLP":
            assert values[0] == values[1]
        lines.append(
            f"| {k} | {values[0]}% | {values[1]}% | {values[0] - values[1]:+d} |"
        )
        bar = ax.bar([i - 0.18, i + 0.18], values, 0.34, color=["#007581", "#cc5c23"])
        ax.bar_label(bar, padding=4)
        if i == 0:
            ax.legend(
                bar,
                ["Normal history", "History reset"],
                loc="upper center",
                ncols=2,
                frameon=False,
            )
    ax.set_xticks(range(4), manifest["kinds"])
    ax.set(
        ylim=(0, 125),
        ylabel="Laps completed out of 100",
        title="Velocity  /  History sensitivity on new hard circuits",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(out / f"history.{fmt}", dpi=240)
    plt.close(fig)
    lines += [
        "",
        "## Slide material",
        "",
        "Use the archive’s trajectories figure for the live example, validation for learning speed, benchmark for unseen-track outcomes and history.png here for the memory check. Training rewards include stochastic exploration. The evaluation tables use greedy decisions. Report the seed and evaluation split on every results slide.",
    ]
    (out / "Results.md").write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
