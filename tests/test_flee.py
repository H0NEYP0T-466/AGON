import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from hide.game import HIDER_OBS, LIMIT, OBS, Rooms
from hide.learn import load
from hide.report import SOURCES


def test_hider_physics(tmp_path):
    exe = tmp_path / "pursuit"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "tests/pursuit.cpp", "-o", str(exe)], check=True
    )
    subprocess.run([str(exe)], check=True)


def test_batched_roles_and_terminal_freeze():
    env = Rooms(4, hiding=True)
    ids = [114, 466, 411, 101]
    first = env.reset(ids)[0]
    assert first.shape == (4, HIDER_OBS)
    seek = env.observe(seeker=True)
    assert seek.shape == (4, OBS)
    assert np.array_equal(seek, Rooms(4).reset(ids)[0])
    one = Rooms(hiding=True)
    for i in range(LIMIT):
        one.step(6)
        env.step([0, 6, 5, 2])
        assert np.array_equal(one.world[0], env.world[1])
        if i == 5:
            env.reset_at([0, 2, 3], [101, 102, 103])
    assert one.frame()["outcome"] == 1
    frozen = one.frame()
    assert one.step(0)[1][0] == 0
    assert one.frame() == frozen
    with pytest.raises(ValueError):
        one.step(6, 7)


def test_notebook_snapshot():
    cells = json.loads(Path("notebooks-flee/hide.ipynb").read_text())["cells"]
    names = []
    for cell in cells:
        if cell["cell_type"] == "markdown":
            continue
        text = "".join(cell["source"])
        if text.startswith("%%writefile "):
            head, text = text.split("\n", 1)
            name = head.split()[1]
            names.append(name)
            assert Path(name).read_text().strip() == text.strip()
            if name.endswith(".cpp"):
                continue
        compile(text, "notebook", "exec")
    assert names == list(SOURCES)
    assert "hiding=True" in "".join(cells[-1]["source"])


@pytest.mark.parametrize("neural", [None, "LSTM"])
def test_play_hider_matches_replay(neural):
    client = TestClient(app)
    path = "/api/hide/"
    run = client.get(path + "run").json()
    if "hider" not in run["roles"] or (neural and "hide" not in run["choices"]):
        pytest.skip("Requires installed weights")
    source = run["roles"]["hider"]
    run = client.get(path + "run?source=" + source).json()
    assert run["role"] == "hider" and "hide" not in run["choices"]
    for row in run["summary"]:
        assert row["captures"] + row["escapes"] == row["n"]
        assert 0 <= row["hidden_pct"] <= 100
    cfg = {"role": "hider", "mode": -1, "seed": 466, "delay": 10, "neural": neural}
    assert client.post(path + "replay?source=hide", json=cfg).status_code == 422
    with pytest.raises(ValueError):
        load("runs/" + source, "RNN", run["steps"])
    games = client.post(path + "replay?source=" + source, json=cfg).json()
    assert len(games) == 9
    for game in games:
        assert game["frames"][0] == games[0]["frames"][0]
        for f, d in zip(game["frames"], game["decisions"]):
            assert d["obs"][16] == f["seekerVisible"]
            assert d["obs"][19:] == f["bearing"]
            if not f["seekerVisible"]:
                assert d["obs"][17:19] == [0, 0]
            assert ("opponentAction" in d) == bool(neural)
    game = games[-1]
    with client.websocket_connect(path + "play") as ws:
        ws.send_json(cfg)
        first = ws.receive_json()
        assert first["frame"] == game["frames"][0]
        assert first["opponent"] == game["result"]["opponent"]
        for j, d in enumerate(game["decisions"]):
            ws.send_json(d["action"])
            assert ws.receive_json()["frame"] == game["frames"][j + 1]


def test_practice_starts_are_training_only():
    seeds = np.arange(1000, 1512)
    env = Rooms(len(seeds), hiding=True)
    standard = env.reset(seeds)[0]
    assert np.all(standard[:, 0] == np.float32(7 / 28))
    training = Rooms(len(seeds), hiding=True, practice=True)
    mixed = training.reset(seeds)[0]
    assert 180 < np.count_nonzero(mixed[:, 0] != standard[:, 0]) < 330
    assert np.array_equal(training.reset(seeds)[0], mixed)
    for _ in range(4):
        training.step(6)
    assert np.array_equal(standard, env.observe())
    assert np.array_equal(standard, env.reset(seeds)[0])
