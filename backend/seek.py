"""Local inference and live seeker controls for Hide & Seek."""

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import torch
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from agon.policy import KINDS, advance, history
from hide.game import ACTIONS, HIDER_VERSION, HIDERS, SEEKERS, VERSION, Rooms
from hide.learn import evaluate, load

router = APIRouter(prefix="/api/hide")
RUNS = Path(__file__).resolve().parents[1] / "runs"


def available():
    return {
        name: RUNS / name
        for name in ("hide", "hide-demo", "flee", "flee-demo")
        if (RUNS / name / "manifest.json").is_file()
    }


def active(source):
    options = available()
    if not options:
        raise HTTPException(503, "Install Hide & Seek weights or run make hide-demo.")
    if source and source not in options:
        raise HTTPException(404, "Unknown training run")
    return options[source] if source else next(iter(options.values()))


def manifest(root):
    data = json.loads((root / "manifest.json").read_text())
    hiding = root.name.startswith("flee")
    if data["game"] != (HIDER_VERSION if hiding else VERSION) or data["role"] != (
        "hider" if hiding else "seeker"
    ):
        raise HTTPException(409, "Incompatible Hide & Seek environment")
    del data["files"]
    return data


def rows(file):
    with file.open() as f:
        return [
            {
                k: (
                    v
                    if k in ("kind", "opponent", "seeker")
                    else float(v)
                    if v
                    else None
                )
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def probe_folder(root):
    folder = RUNS / ("flee-report" if root.name.startswith("flee") else "hide-report")
    stamp = folder / "manifest.sha256"
    if (
        stamp.is_file()
        and stamp.read_text()
        == hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    ):
        return folder
    return None


@router.get("/run")
def run(source: str = ""):
    root = active(source)
    report = probe_folder(root)
    current = manifest(root)
    choices = {name: manifest(path) for name, path in available().items()}
    roles = {}
    for name, meta in choices.items():
        roles.setdefault(meta["role"], name)
    hiding = current["role"] == "hider"
    duels = (
        report
        and hiding
        and (report / "duels.csv").is_file()
        and (report / "seeker.sha256").is_file()
        and (RUNS / "hide" / "manifest.json").is_file()
        and (report / "seeker.sha256").read_text()
        == hashlib.sha256((RUNS / "hide" / "manifest.json").read_bytes()).hexdigest()
    )
    return dict(
        roles=roles,
        neural=list(KINDS[:3]) if hiding and "hide" in choices else [],
        duels=rows(report / "duels.csv") if duels else [],
        probe=rows(report / "probe.csv") if report and not hiding else [],
        **current,
        source=root.name,
        choices={
            k: m["steps"] for k, m in choices.items() if m["role"] == current["role"]
        },
        summary=rows(root / "summary.csv"),
        profiles=rows(root / "opponents.csv"),
    )


class Scenario(BaseModel):
    seed: int = Field(466, ge=0, le=524286)
    delay: Literal[2, 10] = 2
    mode: Literal[-1, 0, 1, 2] = -1
    middle: int | None = None
    forget: bool = False
    role: Literal["hider", "seeker"] | None = None
    neural: Literal["RNN", "LSTM", "Transformer"] | None = None


def seeker_net(kind):
    if kind is None:
        return None
    path = active("hide")
    return load(path, kind, manifest(path)["steps"])


@lru_cache(maxsize=12)
def replays(root, seed, mode, delay, middle, forget, neural, revision):
    # The revision key expires cached matches after an atomic run import.
    meta = manifest(root)
    mid = meta["steps"] // 2 if middle is None else middle
    if mid not in meta["checkpoints"][1:-1]:
        raise HTTPException(422, "Select an intermediate checkpoint.")
    hiding = meta["role"] == "hider"
    opponent = seeker_net(neural)
    games = []
    for step in (0, mid, meta["steps"]):
        for kind in KINDS[:3]:
            try:
                net = load(root, kind, step, hiding)
            except (OSError, RuntimeError, ValueError) as e:
                raise HTTPException(
                    409, f"{kind} checkpoint {step} unavailable."
                ) from e
            recording = evaluate(
                net, [seed], delay, mode, forget, True, hiding, opponent
            )
            games.append(dict(**recording, kind=kind, step=step))
    return games


def run_for_hider():
    return "flee" if "flee" in available() else "flee-demo"


@router.post("/replay")
def replay(cfg: Scenario, source: str = ""):
    root = active(source or (run_for_hider() if cfg.role == "hider" else ""))
    role = manifest(root)["role"]
    if (cfg.role and role != cfg.role) or (cfg.neural and role != "hider"):
        raise HTTPException(422, "Select a compatible role and opponent.")
    return replays(
        root,
        cfg.seed,
        cfg.mode,
        cfg.delay,
        cfg.middle,
        cfg.forget,
        cfg.neural,
        (
            (root / "manifest.json").stat().st_mtime_ns,
            (active("hide") / "manifest.json").stat().st_mtime_ns
            if cfg.neural
            else None,
        ),
    )


@router.get("/download/{item}")
def download(item: str, source: str = ""):
    root = active(source)
    files = {
        "archive": RUNS / "hide-download/AGON-Hide.zip"
        if root.name == "hide"
        else RUNS / "flee-download/AGON-Flee.zip"
        if root.name == "flee"
        else root.with_suffix(".zip"),
        "plot": root / "learning.png",
        "pdf": root / "learning.pdf",
    }
    files.update(
        {name: root / f"{name}.csv" for name in ("episodes", "summary", "opponents")}
    )
    if folder := probe_folder(root):
        files.update(
            duels=folder / "duels.csv",
            matches=folder / "matches.csv",
            probe=folder / "probe.csv",
            fresh=folder / "fresh.csv",
            history=folder / "history.pdf",
            report=folder / "Results.md",
        )
    if item not in files or not files[item].is_file():
        raise HTTPException(404)
    return FileResponse(files[item], filename=files[item].name)


@router.websocket("/play")
async def play(ws: WebSocket):
    await ws.accept()
    try:
        cfg = Scenario.model_validate(await ws.receive_json())
        hiding = cfg.role == "hider"
        if cfg.neural and not hiding:
            raise ValueError("Invalid opponent")
        opponent = seeker_net(cfg.neural)
        env = Rooms(mode=cfg.mode, delay=cfg.delay, hiding=hiding)
        env.reset(cfg.seed)
        if opponent:
            h = history(env.observe(seeker=True))
        name = cfg.neural or (SEEKERS if hiding else HIDERS)[env.stats()[0, 2]]
        await ws.send_json({"frame": env.frame(), "opponent": name})
        while True:
            action = await ws.receive_json()
            if type(action) is not int or action not in range(len(ACTIONS)):
                await ws.close(1008)
                return
            other = None
            if opponent:
                with torch.inference_mode():
                    other = opponent(torch.from_numpy(h))[0].argmax(1).numpy()
            _, _, done, _, _ = env.step(action, other)
            if opponent:
                advance(h, env.observe(seeker=True))
            await ws.send_json({"frame": env.frame()})
            if done[0]:
                return
    except (ValidationError, ValueError, HTTPException):
        await ws.close(1008)
    except WebSocketDisconnect:
        pass
