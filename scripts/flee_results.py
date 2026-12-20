"""Post-training transfer checks against frozen AGON seekers."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from agon.policy import KINDS
from hide.learn import evaluate, load
from hide.report import digest, metrics
from scripts.import_hide import read


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    torch.set_num_threads(1)
    root = Path("runs/flee")
    seek = Path("runs/hide")
    out = Path("runs/flee-report")
    out.mkdir(exist_ok=True)
    stamp = out / "manifest.sha256"
    stamp.unlink(missing_ok=True)
    meta = json.loads((root / "manifest.json").read_text())
    seeker_step = json.loads((seek / "manifest.json").read_text())["steps"]
    seeds = np.arange(490000, 490100)
    summary, matches = [], []
    lines = [
        "# Hide & Seek · Hiders",
        "",
        f"Seed {meta['seed']} · {meta['hardware']} · {meta['steps']:,} decisions each · {meta['elapsed']} seconds for training and validation.",
        "",
        "## Scripted pursuit",
        "",
        "Each row covers the same 100 seeded layouts (410000–410099). The seeker updates its target from direct sightings and periodic beacons. Escape requires lasting all 96 moves. Hidden time is the percentage of played ticks ending outside the seeker's sight. The repeated-frame trial replaces only the hider's history.",
        "",
        "| Hider | Delay | Escapes | Mean ticks alive | Hidden time | Repeated frame escapes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    primary = read(root / "summary.csv")
    for r in primary:
        if int(r["step"]) != meta["steps"] or int(r["reset"]):
            continue
        repeat = next(
            v
            for v in primary
            if v["kind"] == r["kind"] and v["delay"] == r["delay"] and int(v["reset"])
        )
        lines.append(
            f"| {r['kind']} | {r['delay']} | {r['escapes']} | {r['mean_ticks']} | {r['hidden_pct']}% | {repeat['escapes']} |"
        )
    # The initial study informed the training changes. Check both versions
    # on new layouts without using the original comparison maps again.
    old = Path("runs/flee-v1/flee")
    versions = (
        [("Original", old), ("Practice", root)]
        if (old / "manifest.json").is_file()
        else [("Current", root)]
    )
    fresh = []
    lines.extend(
        [
            "",
            "## Additional layouts",
            "",
            "These 100 maps (500000–500099) were reserved for a follow-up check after changing the training starts. All runs use the same standard launch, pursuit and evaluation rewards. These are new map seeds from the same layout family.",
            "",
            "| Training | Hider | Delay | Escapes | Mean ticks alive | Hidden time |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for label, folder in versions:
        for kind in KINDS:
            net = load(folder, kind, meta["steps"], True)
            for delay in (2, 10):
                rows = evaluate(net, np.arange(500000, 500100), delay, hiding=True)
                fresh.extend({"training": label, "kind": kind, **r} for r in rows)
                result = metrics(rows)
                lines.append(
                    f"| {label} | {kind} | {delay} | {result['escapes']} | {result['mean_ticks']} | {result['hidden_pct']}% |"
                )
    write(out / "fresh.csv", fresh)
    lines.extend(
        [
            "",
            "## Transfer to trained seekers",
            "",
            "Each pairing uses 100 fresh map seeds (490000–490099) at each delay. The seeker receives its standard limited observations without a beacon. Both sides choose greedily from their frozen checkpoints. Random and Wait are untrained hider controls. The seeker policies were trained against scripted routes, so an escape can also reflect an unfamiliar route or failed search. These trials use a single training seed per role.",
            "",
            "| Hider | Seeker | Delay | Escapes | Mean ticks alive | Hidden time |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for name in KINDS[:3]:
        opponent = load(seek, name, seeker_step)
        for kind in (*KINDS, "Random", "Wait"):
            net = load(root, kind, meta["steps"], True) if kind in KINDS else kind
            for delay in (2, 10):
                rows = evaluate(net, seeds, delay, hiding=True, opponent=opponent)
                assert all(
                    r["opponent"] == name and r["escaped"] + r["caught"] == 1
                    for r in rows
                )
                result = metrics(rows)
                summary.append({"kind": kind, "seeker": name, "delay": delay, **result})
                matches.extend({"kind": kind, **r} for r in rows)
                lines.append(
                    f"| {kind} | {name} | {delay} | {result['escapes']} | {result['mean_ticks']} | {result['hidden_pct']}% |"
                )
        print("Checked", name, flush=True)
    write(out / "duels.csv", summary)
    write(out / "matches.csv", matches)
    (out / "Results.md").write_text("\n".join(lines) + "\n")
    (out / "seeker.sha256").write_text(digest(seek / "manifest.json"))
    stamp.write_text(digest(root / "manifest.json"))


if __name__ == "__main__":
    report()
