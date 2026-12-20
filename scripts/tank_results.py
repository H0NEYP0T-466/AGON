"""Cross-check the saved game and evaluate final policies on fresh paired seeds."""

import json
import hashlib
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.import_tank import same_frame, validate
from tank.report import KINDS, aggregate, load, matches, read, write


root = Path("runs/tank")
out = Path("runs/tank-report")
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
meta = json.loads((root / "manifest.json").read_text())
validate(root, meta)
final = meta["steps"]
# These 100 seeds are separate from all training, validation and Kaggle tests.
seeds = np.arange(480000, 480100)
rng = np.random.default_rng(735)
draws = rng.integers(0, len(seeds), (5000, len(seeds)))
rows = []
fixtures = []
comparisons = []
aiming = []
control_games = []
compute = []
for k in KINDS:
    config = json.loads((root / k / "config.json").read_text())
    log = read(root / k / "training.csv")
    seconds = float(log[-1]["seconds"])
    compute.append(
        dict(
            model=k,
            parameters=config["parameters"],
            seconds=round(seconds, 2),
            steps_per_second=round(final / seconds),
        )
    )
    for step in [0, final // 2, final]:
        net = load(root, k, step)
        for battle in (0, 1):
            saved = json.loads((root / k / f"replay-{battle}-{step}.json").read_text())
            actual = matches(net, [466], battle, record=True)
            if not same_frame(saved["frames"], actual["frames"]) or [
                d["action"] for d in saved["decisions"]
            ] != [d["action"] for d in actual["decisions"]]:
                raise RuntimeError(
                    f"Replay mismatch for {k} at {step}, battle={battle}"
                )
    print("Verified six recordings for", k, flush=True)
    for battle in (0, 1):
        for hard in (0, 1):
            group = dict(kind=k, battle=battle, hard=hard)
            data = matches(net, seeds, battle, hard)
            fixtures.extend(dict(**group, **r) for r in data)
            rows.append(dict(**group, **aggregate(data)))
            if battle:
                control = matches(net, seeds, True, hard, no_lead=True)
                control_games.extend(dict(**group, **r) for r in control)
                for label, trial in [("predicted", data), ("current", control)]:
                    scores = aggregate(trial)
                    aiming.append(
                        dict(
                            model=k,
                            hard=hard,
                            target=label,
                            **scores,
                            approached=sum(r["closest"] <= 165 for r in trial),
                            accuracy=round(
                                100 * scores["hits"] / max(scores["shots"], 1), 1
                            ),
                        )
                    )
for battle in (0, 1):
    for hard in (0, 1):
        results = {
            k: np.array(
                [
                    int(r["outcome"] == 1)
                    for r in fixtures
                    if (r["kind"], r["battle"], r["hard"]) == (k, battle, hard)
                ]
            )
            for k in KINDS
        }
        for a, b in combinations(KINDS, 2):
            diff = (results[a] - results[b]) * 100
            lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
            comparisons.append(
                dict(
                    battle=battle,
                    hard=hard,
                    model_a=a,
                    model_b=b,
                    delta_pp=diff.mean(),
                    low_pp=round(lo, 1),
                    high_pp=round(hi, 1),
                )
            )
for name, data in [
    ("targeting", aiming),
    ("current_target_matches", control_games),
    ("fresh_matches", fixtures),
    ("fresh_scores", rows),
    ("paired", comparisons),
    ("training_speed", compute),
]:
    write(out / (name + ".csv"), data)
(out / "manifest.sha256").write_text(
    hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for hard, ax in enumerate(axes):
    for i, (target, color) in enumerate(
        [("predicted", "#14878f"), ("current", "#df8237")]
    ):
        points = [
            r["direct_wins"]
            for r in aiming
            if r["hard"] == hard and r["target"] == target
        ]
        bars = ax.bar(
            np.arange(len(points)) + 0.38 * (i - 0.5),
            points,
            0.38,
            label=target.capitalize(),
            color=color,
        )
        ax.bar_label(bars, padding=2)
    ax.set_title("Hard" if hard else "Standard")
    ax.set_ylabel("Direct wins out of 100")
    ax.set_xticks(np.arange(len(KINDS)), KINDS)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", ncol=2)
fig.suptitle("Tank Arena · Predicted target vs current position")
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(out / ("targeting." + ext), dpi=180)
plt.close(fig)
summary = read(root / "summary.csv")
lines = [
    "# Tank Arena results",
    "",
    f"Training seed {meta['seed']} on {meta['hardware']}. Each model trained for {final:,} steps across both modes. The four training loops took {meta['elapsed']:.1f} seconds combined including checkpoint validation. This excludes the final benchmark, packaging and queue time.",
    "",
    "## Final policies against the moving tank",
    "",
    "Every entry is a count of successful rounds out of 100. Survival requires staying alive for all 180 ticks. Battle requires a win, so timeout draws count as failures.",
    "",
]
for title, source in [
    ("Kaggle evaluation on seeds 410000–410099", summary),
    ("Fresh local check on seeds 480000–480099", rows),
]:
    lines += [
        "### " + title,
        "",
        "| Policy | Survival | Hard survival | Battle | Hard battle |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in KINDS:
        scores = [
            r["wins"]
            for r in source
            if r["kind"] == k
            and int(r.get("step", final)) == final
            and int(r.get("reset", 0)) == 0
        ]
        lines.append("| " + k + " | " + " | ".join(map(str, scores)) + " |")
    lines += [""]
lines += [
    "## Did approaching and predicting work?",
    "",
    "In each pair the same final weights face the same 100 standard layouts. Predicted projects the learned motion estimate forward. Current points the turret at the present target. The policies may choose different later actions as their observations change. A direct win requires a shot without bounces. A close win also requires firing within 165 units. Reach counts rounds in which the opponents came within 165 units. Initial range is at least 280. The closest column averages per-match minimum distance.",
    "",
    "| Policy | Target | Reach | Closest | Shots | Hit % | Direct wins | Close wins | All wins |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for item in aiming:
    if not item["hard"]:
        lines.append(
            "| {model} | {target} | {approached} | {closest} | {shots} | {accuracy} | {direct_wins} | {close_wins} | {wins} |".format(
                **item
            )
        )
lines += [
    "",
    "See targeting.csv for the same comparison on hard maps. The training budget is shared between Battle and Survival. The paired.csv file reports differences in percentage points and 95% percentile intervals from 5,000 paired resamples of those fresh maps. These intervals measure variation across maps for one training seed only. They do not measure training variance or adjust for multiple comparisons.",
    "",
    "## Dodging and firing",
    "",
    "See combat_summary.csv for the 100 individually replayed standard Battles per final model on seeds 480000–480099. The moving opponent follows a seeded patrol while tracking its target. A dodge counts once per enemy shell if it passed through a position occupied by the player since launch, the player moved at least one radius from that position and survived that tick. The last_second_and_fired column restricts the counter to positions vacated in the previous 15 ticks. This describes behavior and cannot prove intent. Shots taken while moving are counted only if the shell actually launched and the tank changed position on the same tick.",
    "",
    "## Does the eight-frame history help on hard maps?",
    "",
    "The table gives successes per 100 hard rounds before and after replacing all eight observations with the latest one. MLP uses only the latest observation and serves as a consistency check.",
    "",
    "| Policy | Survival | Repeated | Battle | Repeated |",
    "|---|---:|---:|---:|---:|",
]
for k in KINDS:
    scores = [
        r["wins"]
        for r in summary
        if r["kind"] == k and int(r["step"]) == final and int(r["hard"])
    ]
    lines.append("| " + k + " | " + " | ".join(scores) + " |")
lines += [
    "",
    "## Duels",
    "",
    "Each row covers 100 games on seeds 450000–450099. Outcomes are from the left side. Swap the models to check the effect of starting position.",
    "",
    "| Left | Right | Won | Draw | Lost |",
    "|---|---|---:|---:|---:|",
]
for r in read(root / "duels.csv"):
    lines.append("| {left} | {right} | {wins} | {draws} | {losses} |".format(**r))
duels = read(root / "duels.csv")
right_wins = sum(int(r["losses"]) for r in duels)
lines += [
    "",
    f"The right player won {right_wins} of 600 matches. Both tanks start with equal aiming error and their cannons ready. Use both starts together for comparisons.",
    "",
    "| Model | Opponent | Won | Draw | Lost |",
    "|---|---|---:|---:|---:|",
]
pairs = []
for a, b in combinations(KINDS[:3], 2):
    left = next(r for r in duels if r["left"] == a and r["right"] == b)
    right = next(r for r in duels if r["left"] == b and r["right"] == a)
    pair = dict(
        model=a,
        opponent=b,
        wins=int(left["wins"]) + int(right["losses"]),
        draws=int(left["draws"]) + int(right["draws"]),
        losses=int(left["losses"]) + int(right["wins"]),
    )
    pairs.append(pair)
    lines.append(
        "| {model} | {opponent} | {wins} | {draws} | {losses} |".format(**pair)
    )
write(out / "both_sides.csv", pairs)
lines += [
    "",
    "## Training cost",
    "",
    "These times come from each last training log entry, before the last checkpoint was written.",
    "",
    "| Policy | Parameters | Seconds | Decisions/s |",
    "|---|---:|---:|---:|",
]
for r in compute:
    lines.append(
        "| {model} | {parameters} | {seconds} | {steps_per_second} |".format(**r)
    )
lines += [
    "",
    "The CPU replay check regenerated all 24 featured recordings from the saved weights. All actions matched exactly. For each frame the check allows an absolute error of 0.000031 in floating-point values to account for CPU and GPU rounding. Discrete state must match exactly.",
]
(out / "Results.md").write_text("\n".join(lines) + "\n")
print(out / "Results.md")
