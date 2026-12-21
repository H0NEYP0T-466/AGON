"""Export the public AGON scenarios for the static GitHub Pages build."""

import json
import shutil
from itertools import permutations, product
from pathlib import Path

from agon.policy import KINDS
from backend import app, seek, tanks, vault
from vault.game import DELAYS, LENGTHS, MODES

OUT = Path("frontend/dist-pages")
SEEDS = (466, 410048)
FLAGS = (False, True)
MODELS = KINDS[:3]


def scenarios(source, seed):
    if source == "velocity":
        for hard in FLAGS:
            yield app.Scenario(seed=seed, hard=hard)
    elif source == "tank":
        for hard, stationary, flag in product(FLAGS, repeat=3):
            common = {"seed": seed, "hard": hard, "stationary": stationary}
            yield tanks.Scenario(**common, battle=True, specialist=False, no_lead=flag)
            yield tanks.Scenario(**common, battle=False, specialist=flag)
        for left, right in permutations(MODELS, 2):
            for no_lead in FLAGS:
                yield tanks.Scenario(
                    seed=seed, left=left, right=right, no_lead=no_lead, specialist=False
                )
    elif source in ("hide", "flee"):
        hiding = source == "flee"
        opponents = [-1, 0, 1, 2] + (list(MODELS) if hiding else [])
        for opponent, delay, forget in product(opponents, (2, 10), FLAGS):
            yield seek.Scenario(
                seed=seed,
                delay=delay,
                forget=forget,
                role="hider" if hiding else "seeker",
                mode=opponent if isinstance(opponent, int) else -1,
                neural=opponent if isinstance(opponent, str) else None,
            )
    elif source == "vault":
        for length, delay, mode in product(LENGTHS, DELAYS, MODES):
            yield vault.Scenario(seed=seed, length=length, delay=delay, mode=mode)


def save(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))


def export(source, module, replay, downloads):
    folder = OUT / "data" / source
    folder.mkdir(exist_ok=True, parents=True)
    meta = module.run(source)
    meta["checkpoints"] = [0, meta["steps"] // 2, meta["steps"]]
    meta["choices"] = (
        [source] if source == "vault" else {source: meta["choices"][source]}
    )
    if source == "velocity":
        meta["early_steps"] = []
    save(folder / "run.json", meta)
    for item in downloads.split():
        path = Path(module.download(item, source).path)
        shutil.copyfile(path, folder / (item + path.suffix))
    for seed in SEEDS:
        print(f"Rendering {source} seed {seed}", flush=True)
        for config in scenarios(source, seed):
            config.middle = meta["steps"] // 2
            values = config.model_dump(exclude_none=True)
            key = "_".join(str(values[k]).lower() for k in sorted(values))
            save(folder / (key + ".json"), replay(config, source))


if __name__ == "__main__":
    (OUT / ".nojekyll").touch()
    export("velocity", app, app.comparisons, "summary episodes benchmark trajectories")
    export(
        "tank",
        tanks,
        tanks.replay,
        "summary episodes duels games learning compute benchmark history targeting "
        "survival survival-summary survival-episodes",
    )
    export(
        "hide",
        seek,
        seek.replay,
        "summary episodes opponents pdf plot report fresh history",
    )
    export("flee", seek, seek.replay, "summary episodes opponents pdf plot matches")
    export(
        "vault",
        vault,
        vault.compare,
        "summary episodes compute validation learning benchmark delay",
    )
