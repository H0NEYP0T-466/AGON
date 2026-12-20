"""Local inference, reports and human play for Tank Arena."""

import csv
import json
import hashlib
import math
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError, model_validator

from agon.policy import KINDS, advance, history
from tank.env import ACTIONS, VERSION, Arena, MAX_SECONDS, MAX_SHOTS
from tank.motion import dodges
from tank.survival import load_evader
from tank.learn import load, matches

router = APIRouter(prefix="/api/tank")
RUNS = Path(__file__).resolve().parents[1] / "runs"


def choices():
    return {
        key: RUNS / key
        for key in ("tank", "tank-demo")
        if (RUNS / key / "manifest.json").is_file()
    }


def active(source):
    roots = choices()
    if not roots:
        raise HTTPException(503, "Import Tank Arena weights or run make tank-demo.")
    if source and source not in roots:
        raise HTTPException(404, "Unknown Tank Arena run")
    return roots[source] if source else next(iter(roots.values()))


def manifest(root):
    meta = json.loads((root / "manifest.json").read_text())
    if meta["game"] != VERSION:
        raise HTTPException(409, "Incompatible Tank Arena physics version.")
    del meta["files"]
    return meta


def rows(path):
    with path.open() as f:
        return [
            {
                k: v if k in ("left", "right", "kind", "model", "target") else float(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def targeting_report(root):
    folder = RUNS / "tank-report"
    stamp = folder / "manifest.sha256"
    if (
        stamp.is_file()
        and stamp.read_text()
        == hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        and (folder / "targeting.csv").is_file()
    ):
        return folder
    return None


def specialist(root):
    folder = RUNS / "survival"
    if root.name != "tank" or not (folder / "manifest.json").is_file():
        return None
    meta = manifest(folder)
    base = manifest(root)
    if meta["task"] != "survival" or any(
        meta[k] != base[k] for k in ("checkpoints", "seed", "steps")
    ):
        raise HTTPException(409, "Incompatible Survival training run.")
    return folder


@router.get("/run")
def run(source: str = ""):
    root = active(source)
    report = targeting_report(root)
    folder = specialist(root)
    return dict(
        **manifest(root),
        survival=rows(folder / "summary.csv") if folder else [],
        survival_hardware=manifest(folder)["hardware"] if folder else "",
        targeting=rows(report / "targeting.csv") if report else [],
        source=root.name,
        choices={key: manifest(path)["steps"] for key, path in choices().items()},
        summary=rows(root / "summary.csv"),
        duels=rows(root / "duels.csv"),
    )


@lru_cache(maxsize=32)
def model(root, kind, step):
    if kind not in KINDS[:3]:
        raise HTTPException(422, "Choose RNN, LSTM or Transformer.")
    try:
        return load(root, kind, step)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        raise HTTPException(
            409, f"Unavailable {kind} checkpoint at {step} steps."
        ) from e


class Scenario(BaseModel):
    seed: int = Field(466, ge=0, le=524286)
    hard: bool = False
    battle: bool = True
    stationary: bool = False
    no_lead: bool = False
    specialist: bool | None = None
    middle: int | None = None
    left: str = ""
    right: str = ""
    seconds: int = Field(12, ge=12, le=MAX_SECONDS, strict=True)
    shots: int = Field(0, ge=0, le=MAX_SHOTS, strict=True)

    @model_validator(mode="after")
    def survival_options(self):
        if self.battle and (self.seconds != 12 or self.shots):
            raise ValueError("Custom firing and timer require Survival")
        return self


@lru_cache(maxsize=10)
def replays(
    root,
    seed,
    hard,
    battle,
    middle,
    left,
    right,
    stationary,
    no_lead,
    survival,
    seconds,
    shots,
):
    meta = manifest(root)
    steps = meta["steps"]
    if left or right:
        if not battle or left == right or stationary:
            raise HTTPException(422, "A duel needs two different models in Battle.")
        record = matches(
            model(root, left, steps),
            [seed],
            True,
            hard,
            model(root, right, steps),
            record=True,
            no_lead=no_lead,
        )
        return [dict(kind=left, step=steps, dodges=dodges(record["frames"]), **record)]
    mid = steps // 2 if middle is None else middle
    if mid not in meta["checkpoints"][1:-1]:
        raise HTTPException(422, "Select a saved intermediate checkpoint.")
    out = []
    for step in (0, mid, steps):
        for kind in KINDS[:3]:
            net = (
                load_evader(survival, kind, step)
                if survival
                else model(root, kind, step)
            )
            path = root / kind / f"replay-{int(battle)}-{step}.json"
            if (
                not survival
                and not shots
                and seconds == 12
                and not no_lead
                and seed == 466
                and not hard
                and not stationary
                and path.is_file()
            ):
                record = json.loads(path.read_text())
            else:
                record = matches(
                    net,
                    [seed],
                    battle,
                    hard,
                    record=True,
                    stationary=stationary,
                    seconds=seconds,
                    shots=shots,
                    no_lead=no_lead,
                )
            out.append(
                dict(kind=kind, step=step, dodges=dodges(record["frames"]), **record)
            )
    return out


@router.post("/replay")
def replay(req: Scenario, source: str = ""):
    root = active(source)
    survival = (
        specialist(root) if not req.battle and req.specialist is not False else None
    )
    if req.specialist and not survival:
        raise HTTPException(
            422, "Survival specialist unavailable for this mode or run."
        )
    return replays(
        root,
        req.seed,
        req.hard,
        req.battle,
        req.middle,
        req.left,
        req.right,
        req.stationary,
        req.no_lead,
        survival,
        req.seconds,
        req.shots,
    )


@router.get("/download/{item}")
def download(item: str, source: str = ""):
    root = active(source)
    if item.startswith("survival") and (folder := specialist(root)):
        files = {
            "survival": folder / "survival.png",
            "survival-summary": folder / "summary.csv",
            "survival-episodes": folder / "episodes.csv",
            "survival-archive": RUNS / "survival-download/AGON-Survival.zip",
        }
        if item not in files:
            raise HTTPException(404)
        file = files[item]
    elif item == "archive":
        file = (
            root.with_suffix(".zip")
            if root.name == "tank-demo"
            else RUNS / "tank-download/AGON-Tank.zip"
        )
    elif item == "targeting" and (folder := targeting_report(root)):
        file = folder / "targeting.csv"
    elif item in ("episodes", "summary", "duels", "games"):
        file = root / f"{item}.csv"
    elif item in ("learning", "compute", "benchmark", "history"):
        file = root / f"{item}.png"
    else:
        raise HTTPException(404)
    if not file.is_file():
        raise HTTPException(404)
    return FileResponse(file, filename=file.name)


@router.websocket("/play")
async def play(ws: WebSocket, source: str = ""):
    await ws.accept()
    try:
        cfg = Scenario.model_validate(await ws.receive_json())
        arena = Arena(1, cfg.battle, cfg.hard, seconds=cfg.seconds, shots=cfg.shots)
        arena.reset(cfg.seed)
        enemy = None
        if cfg.right:
            if not cfg.battle:
                await ws.close(1008)
                return
            root = active(source)
            enemy = model(root, cfg.right, manifest(root)["steps"])
            states = history(arena.observe(1))
        await ws.send_json(dict(frame=arena.frame(), walls=arena.walls()))
        while True:
            a = await ws.receive_json()
            aim = math.nan
            if isinstance(a, dict):
                aim = a.get("aim")
                if (
                    type(aim) not in (int, float)
                    or not math.isfinite(aim)
                    or abs(aim) > math.pi + 1e-5
                ):
                    await ws.close(1008)
                    return
                a = a.get("action")
            if type(a) is not int or not 0 <= a < len(ACTIONS):
                await ws.close(1008)
                return
            aim2 = math.nan
            b = -2 if cfg.stationary else None
            if enemy is not None:
                with torch.inference_mode():
                    x = torch.from_numpy(states)
                    b = enemy(x)[0].argmax(1).numpy()
                    aim2 = enemy.tracker.aim(x)[0].numpy() + math.pi
            arena.step(a, b, aim, aim2)
            if enemy is not None:
                advance(states, arena.observe(1))
            frame = arena.frame()
            await ws.send_json(dict(frame=frame))
            if frame["outcome"]:
                break
    except (HTTPException, ValidationError, ValueError):
        await ws.close(1008)
    except WebSocketDisconnect:
        return
