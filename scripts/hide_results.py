"""Paired checks on previously unused seeds, including an opening-cue intervention."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from agon.policy import KINDS, advance, history
from agon.train import append
from hide.game import LIMIT, Rooms
from hide.learn import evaluate, load
from hide.report import digest, metrics
from scripts.import_hide import read


@torch.no_grad()
def cue_test(net, seeds, delay):
    env = Rooms(len(seeds), -1, delay)
    obs = env.reset(seeds)[0]
    # Unlike a repeated frame this removes only the initial glimpse, including
    # its padding. Subsequent sightings and the normal history remain intact.
    obs[:, 16:] = 0
    h = history(obs)
    for _ in range(LIMIT):
        a = net(torch.from_numpy(h))[0].argmax(1).numpy()
        obs, _, done, _, _ = env.step(a)
        advance(h, obs)
        if done.all():
            break
    return env.stats()


def save(file, rows):
    file.unlink(missing_ok=True)
    append(file, rows)


def report():
    torch.set_num_threads(1)
    root = Path("runs/hide")
    out = Path("runs/hide-report")
    out.mkdir(exist_ok=True)
    meta = json.loads((root / "manifest.json").read_text())
    steps = meta["steps"]
    seeds = np.arange(480000, 480100)
    stats = []
    games = []
    compute = []
    lines = [
        "# Hide & Seek results",
        "",
        f"Seed {meta['seed']} · {meta['hardware']} · {steps:,} decisions per model. Four training loops including validation took {meta['elapsed']} seconds. The training archive includes the primary benchmark on seeds 410000–410099. The following check uses 480000–480099. Each row covers 100 matched maps. Both delays use the same starting layout and hider strategy. Escape paths react to the seeker.",
        "",
        "## How much did the first glimpse help?",
        "",
        f"Mean times include the chase and the shutter, with timeouts counted as {LIMIT} moves. The masked trial removes the target position and visibility at the opening only. Repeat replaces all eight observations at each decision with copies of the current frame. The last two columns give the change in mean round length when the opening glimpse is removed, with a 95% paired bootstrap interval across maps.",
        "",
        "| Seeker | Delay | Tagged | Mean ticks | Masked tags | Repeat tags | Extra ticks | Interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    bootstrap = np.random.default_rng(471).integers(0, len(seeds), (5000, len(seeds)))
    for k in KINDS:
        net = load(root, k, steps)
        log = read(root / k / "training.csv")
        val = read(root / k / "validation.csv")
        times = []
        for _ in range(4):
            start = time.perf_counter()
            trial = evaluate(net, [466], 10)
            times.append(1000 * (time.perf_counter() - start) / trial[0]["ticks"])
        compute.append(
            {
                "kind": k,
                "parameters": sum(p.numel() for p in net.parameters()),
                "seconds": round(float(log[-1]["seconds"]), 2),
                "episodes": sum(int(r["episodes"]) for r in log),
                "ms_per_decision": round(float(np.median(times)), 3),
                "first_80_long": next(
                    (
                        r["step"]
                        for r in val
                        if r["delay"] == "10" and float(r["capture"]) >= 0.8
                    ),
                    "—",
                ),
            }
        )
        for delay in (2, 10):
            rows = evaluate(net, seeds, delay)
            repeat = evaluate(net, seeds, delay, forget=True)
            masked = cue_test(net, seeds, delay)
            change = masked[:, 1] - np.array([r["ticks"] for r in rows])
            lo, hi = np.percentile(change[bootstrap].mean(axis=1), [2.5, 97.5])
            stat = dict(
                kind=k,
                delay=delay,
                **metrics(rows),
                masked=int((masked[:, 0] == 1).sum()),
                repeated=metrics(repeat)["captures"],
                extra=round(float(change.mean()), 2),
                lo=round(float(lo), 2),
                hi=round(float(hi), 2),
            )
            stats.append(stat)
            print(stat, flush=True)
            lines.append(
                "| {kind} | {delay} | {captures} | {mean_ticks} | {masked} | {repeated} | {extra} | {lo} to {hi} |".format(
                    **stat
                )
            )
            for r, a, b in zip(rows, masked, repeat):
                games.append(
                    dict(
                        kind=k,
                        **r,
                        masked_capture=int(a[0] == 1),
                        masked_ticks=int(a[1]),
                        repeat_capture=b["caught"],
                        repeat_ticks=b["ticks"],
                    )
                )
    save(out / "fresh.csv", games)
    save(out / "probe.csv", stats)
    save(out / "compute.csv", compute)
    lines.extend(
        [
            "",
            "## Training and local playback",
            "",
            "Inference times include the simulator and overhead of running one game on CPU. The target is the first measured long-delay validation checkpoint at or above 80% capture.",
            "",
            "| Seeker | Parameters | Training s | Episodes | CPU ms/decision | First ≥80% |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in compute:
        lines.append(
            "| {kind} | {parameters} | {seconds} | {episodes} | {ms_per_decision} | {first_80_long} |".format(
                **r
            )
        )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, delay in zip(axes, [2, 10]):
        group = [r for r in stats if r["delay"] == delay]
        for j, (key, name) in enumerate(
            [
                ("captures", "Normal"),
                ("masked", "Opening masked"),
                ("repeated", "Repeated frame"),
            ]
        ):
            ax.bar(
                np.arange(4) + (j - 1) * 0.25, [r[key] for r in group], 0.24, label=name
            )
        ax.set(
            xticks=np.arange(4),
            xticklabels=KINDS,
            ylim=(0, 119),
            ylabel="Captured out of 100",
            title=f"{delay} shutter ticks",
        )
    axes[0].legend(fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / ("history." + ext), dpi=180)
    failure = next((r for r in games if not r["caught"]), None)
    if failure:
        lines += [
            "",
            f"An observed timeout occurred with {failure['kind']} on seed {failure['seed']} at delay {failure['delay']} against {failure['opponent']}.",
        ]
    lines += [
        "",
        "The MLP receives the latest frame only. Even a memoryless policy can store information through position or facing direction and can search both rooms. A ten-tick shutter exceeds the eight-observation input window. The results measure one training seed, one layout family and scripted opponents. Replacing history changes the input distribution, so a drop does not by itself demonstrate recall of the initial cue.",
    ]
    (out / "Results.md").write_text("\n".join(lines) + "\n")
    (out / "manifest.sha256").write_text(digest(root / "manifest.json"))


if __name__ == "__main__":
    report()
