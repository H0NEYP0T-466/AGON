"""Sequence Vault replay, benchmark and human challenge endpoints."""

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from vault.game import VERSION, Vault
from vault.learn import KINDS, load, replay

router = APIRouter(prefix="/api/vault")
RUNS = Path(__file__).resolve().parents[1] / "runs"


def active(source):
    options = [
        name
        for name in ("vault", "vault-local")
        if (RUNS / name / "manifest.json").exists()
    ]
    if not options:
        raise HTTPException(
            503, "Install a Sequence Vault run or run make vault-local."
        )
    if source and source not in options:
        raise HTTPException(404, "Unknown run")
    root = RUNS / (source or options[0])
    meta = json.loads((root / "manifest.json").read_text())
    if meta["game"] != VERSION:
        raise HTTPException(409, "Incompatible vault version")
    meta.pop("files")
    return root, {**meta, "source": root.name, "choices": options}


@router.get("/run")
def run(source: str = ""):
    root, meta = active(source)
    for name in ("summary", "validation", "compute"):
        with (root / f"{name}.csv").open() as f:
            meta[name] = [
                {
                    k: v if k in ("mode", "kind") else json.loads(v)
                    for k, v in row.items()
                }
                for row in csv.DictReader(f)
            ]
    return meta


class Scenario(BaseModel):
    seed: int = Field(466, ge=0, le=524286)
    length: Literal[3, 5, 8, 12, 16] = 8
    delay: Literal[0, 2, 6, 12] = 2
    mode: Literal["memory", "visible", "cleared"] = "memory"
    middle: int | None = Field(None, gt=0)


@lru_cache(maxsize=20)
def model(root, kind, step, revision):
    return load(root, kind, step)


@router.post("/replay")
def compare(req: Scenario, source: str = ""):
    root, m = active(source)
    middle = req.middle or m["steps"] // 2
    if middle not in m["checkpoints"][1:-1]:
        raise HTTPException(422, "Choose a saved intermediate checkpoint.")
    revision = (root / "manifest.json").stat().st_mtime_ns
    env = Vault()
    env.reset(req.seed, req.model_dump())
    cells = []
    for step in (0, middle, m["steps"]):
        for k in KINDS[:3]:
            policy = model(root, k, step, revision)
            cells.append(
                {
                    "kind": k,
                    "step": step,
                    **replay(policy, req.seed, req.length, req.delay, req.mode),
                }
            )
    return {
        **req.model_dump(),
        "middle": middle,
        "cells": cells,
        "code": env.code,
        "pads": env.layout,
        "game": VERSION,
        "training_seed": m["seed"],
        "source": root.name,
        "actions": m["actions"],
        "symbols": m["symbols"],
        "seconds_per_tick": 0.85,
    }


class Attempt(Scenario):
    presses: list[int] = Field(default_factory=list, max_length=16)


@router.post("/play")
def play(req: Attempt):
    if any(a not in range(4) for a in req.presses) or len(req.presses) > req.length:
        raise HTTPException(422, "Invalid pad sequence")
    env = Vault()
    env.reset(req.seed, req.model_dump())
    for _ in range(req.length + req.delay):
        env.step(None)
    for a in req.presses:
        env.step(a)
    return {
        "pads": env.layout,
        "hits": env.hits,
        "code": env.code if not req.presses or len(req.presses) == req.length else None,
    }


@router.get("/download/{name}")
def download(name: str, source: str = ""):
    root, _ = active(source)
    if name == "archive":
        path = (
            RUNS / "vault-download/AGON-Vault.zip"
            if root.name == "vault"
            else root.with_suffix(".zip")
        )
    elif name in ("summary", "episodes", "compute", "validation"):
        path = root / f"{name}.csv"
    elif name in ("learning", "benchmark", "delay"):
        path = root / f"{name}.png"
    else:
        raise HTTPException(404, "Unknown artifact")
    if not path.is_file():
        raise HTTPException(404, "Artifact unavailable")
    return FileResponse(path, filename=path.name)
