"""AGON's local UI and inference server. Run from the AGON project root."""

import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from agon.experiment import model_at
from agon.policy import KINDS
from agon.train import evaluate
from agon.velocity import ACTIONS, Velocity
from backend.tanks import router as tank_router
from backend.seek import router as hide_router
from backend.vault import router as vault_router

torch.set_num_threads(1)
app = FastAPI(title="AGON")
app.include_router(tank_router)
app.include_router(hide_router)
app.include_router(vault_router)
app.add_middleware(GZipMiddleware, minimum_size=2048)
BASE = Path(__file__).resolve().parents[1]
RUNS = BASE / "runs"


def available():
    choices = (
        [Path(os.environ["AGON_RUN"])]
        if "AGON_RUN" in os.environ
        else [RUNS / "velocity", RUNS / "velocity-cpu", RUNS / "early", RUNS / "demo"]
    )
    return {r.name: r for r in choices if (r / "manifest.json").is_file()}


def saved_steps(meta):
    # Older archives only list checkpoint paths in the file inventory.
    return sorted(
        int(Path(key).stem)
        for key in meta["files"]
        if key.startswith("RNN/")
        and key.endswith(".pt")
        and Path(key).stem.isdigit()
        and all(f"{kind}/{Path(key).name}" in meta["files"] for kind in KINDS[:3])
    )


def active(source=None):
    choices = available()
    if source:
        if source not in choices:
            raise HTTPException(404, "No matching run")
        return choices[source]
    if choices:
        return next(iter(choices.values()))
    raise HTTPException(
        503, "No completed run. Import a Velocity ZIP or run make demo."
    )


def manifest(root):
    return json.loads((root / "manifest.json").read_text())


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class Scenario(BaseModel):
    seed: int = Field(466, ge=0, le=524286)
    hard: bool = False
    laps: int = Field(1, ge=1, le=10, strict=True)
    middle: int | None = Field(None, ge=1)


@app.get("/api/run")
def run(source: str = ""):
    root = active(source)
    meta = manifest(root)
    meta["checkpoints"] = saved_steps(meta)
    meta.pop("files")
    meta["source"] = root.name
    meta["choices"] = {}
    meta["early_steps"] = []
    for name, path in available().items():
        item = manifest(path)
        if name == "early":
            meta["choices"][name] = "Local Early · 200k"
            meta["early_steps"] = [n for n in saved_steps(item) if 0 < n < 100000]
            continue
        hardware = "GPU" if item["device"] == "cuda" else item["device"].upper()
        budget = item["steps"]
        short = f"{budget / 1000000:g}M" if budget >= 1000000 else f"{budget / 1000:g}k"
        label = "Local Pilot" if name == "demo" else f"{item['origin']} {hardware}"
        meta["choices"][name] = f"{label} · {short}"
    meta["summary"] = csv_rows(root / "summary.csv")
    meta["validation"] = {}
    meta["training"] = {}
    for kind in KINDS:
        rows = csv_rows(root / kind / "validation.csv")
        data = []
        for step in sorted({int(x["step"]) for x in rows}):
            part = [x for x in rows if int(x["step"]) == step]
            data.append(
                dict(
                    step=step,
                    **{
                        k: sum(float(r[k]) for r in part) / len(part)
                        for k in ("lap", "score", "progress", "crash")
                    },
                )
            )
        meta["validation"][kind] = data
        meta["training"][kind] = csv_rows(root / kind / "training.csv")
    return meta


@lru_cache(maxsize=32)
def net_for(root, kind, step):
    path = root / kind / f"{step}.pt"
    if not path.is_file():
        raise HTTPException(409, f"Missing {kind} checkpoint at {step} steps.")
    return model_at(path, kind, step)


@lru_cache(maxsize=8)
def compare(root, seed, hard, middle=None, laps=1):
    meta = manifest(root)
    steps = meta["steps"]
    cells = []
    middle = middle or steps // 2
    if middle >= steps or middle not in saved_steps(meta):
        raise HTTPException(422, "Pick an intermediate checkpoint saved by this run.")
    for step in (0, middle, steps):
        for kind in KINDS[:3]:
            if (
                laps == 1
                and seed == 466
                and not hard
                and step in (0, steps // 2, steps)
            ):
                replay = json.loads((root / kind / f"replay_{step}.json").read_text())
            else:
                replay = evaluate(
                    net_for(root, kind, step), [seed], hard, True, laps=laps
                )
            track = replay.pop("track")
            cells.append(dict(kind=kind, step=step, **replay))
    return {"seed": seed, "hard": hard, "laps": laps, "cells": cells, "track": track}


@app.post("/api/comparisons")
def comparisons(req: Scenario, source: str = ""):
    return compare(active(source), req.seed, req.hard, req.middle, req.laps)


@app.get("/api/download/{item}")
def download(item: str, source: str = ""):
    root = active(source)
    if item == "archive":
        file = root.with_suffix(".zip")
        if not file.exists() and root.name in ("velocity", "velocity-cpu"):
            file = (
                RUNS
                / ("download-cpu" if root.name == "velocity-cpu" else "download")
                / "AGON-Velocity.zip"
            )
    elif item in {"summary", "episodes"}:
        file = root / f"{item}.csv"
    elif item in {
        "benchmark",
        "validation",
        "compute",
        "learning",
        "ppo",
        "trajectories",
    }:
        file = root / "plots" / f"{item}.png"
    else:
        raise HTTPException(404)
    if not file.is_file():
        raise HTTPException(404)
    return FileResponse(file, filename=file.name)


@app.websocket("/api/drive")
async def drive(ws: WebSocket):
    await ws.accept()
    try:
        cfg = Scenario.model_validate(await ws.receive_json())
        car = Velocity(1, cfg.hard, cfg.laps)
        obs, _ = car.reset(cfg.seed)
        await ws.send_json(
            {"track": car.geometry(), "frame": car.frame(), "obs": obs[0].tolist()}
        )
        while True:
            action = await ws.receive_json()
            if type(action) is not int or not 0 <= action < len(ACTIONS):
                await ws.close(1008)
                return
            obs, _, _, trunc, info = car.step([action])
            status = (
                "Crash"
                if info["crash"][0]
                else ("Lap complete" if cfg.laps == 1 else "Race complete")
                if info["lap"][0]
                else "Timeout"
                if trunc[0]
                else ""
            )
            await ws.send_json(
                {"frame": car.frame(), "status": status, "obs": obs[0].tolist()}
            )
            if status:
                break
    except ValidationError:
        await ws.close(1008)
    except WebSocketDisconnect:
        return


dist = BASE / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
