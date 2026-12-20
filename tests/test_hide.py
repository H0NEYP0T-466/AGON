import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from agon.policy import history
from backend.app import app
from hide import learn
from hide.game import ACTIONS, LIMIT, OBS, Rooms
from hide.report import SOURCES, evaluate, load
from scripts.hide_chases import audit


def test_visibility_doors_and_connectivity(tmp_path):
    path = tmp_path / "rooms"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "tests/hide_physics.cpp", "-o", str(path)],
        check=True,
    )
    subprocess.run([str(path)], check=True)


def test_reset_and_snapshot_isolation():
    env = Rooms(3, delay=10)
    obs, _ = env.reset([465, 466, 467])
    assert obs.shape == (3, OBS) and np.all(obs[:, 16] == 1)
    first = env.frame()
    assert not env.frame(0)["visible"] and env.frame() == first
    one = Rooms(delay=10)
    one.reset(466)
    for i in range(10):
        a = one.step(0)
        b = env.step([2, 0, 6])
        np.testing.assert_array_equal(a[0][0], b[0][1])
        assert np.all(b[0][:, 16:] == 0)
        if i == 4:
            env.reset_at([0], [1044])
    assert np.array_equal(one.world[0], env.world[1])
    assert not one.step(0)[2][0] and not one.frame()["closed"]
    with pytest.raises(ValueError):
        one.step(len(ACTIONS))


def test_hider_behaviours_and_timeout():
    for mode in range(3):
        env = Rooms(mode=mode)
        frames = [env.frame()]
        for i in range(LIMIT):
            _, _, done, trunc, _ = env.step(6)
            frames.append(env.frame())
            assert done[0] == (i == LIMIT - 1) and not trunc[0]
        positions = {tuple(f["hider"][:2]) for f in frames[42:]}
        assert (len(positions) > 1) == (mode == 2)
        assert (frames[15]["hider"][:2] != frames[42]["hider"][:2]) == (mode != 0)
        assert frames[-1]["outcome"] == 2
        assert env.step(1)[1][0] == 0 and env.frame() == frames[-1]


def test_notebook():
    names = []
    for cell in json.loads(Path("notebooks-hide/hide.ipynb").read_text())["cells"]:
        if cell["cell_type"] == "markdown":
            continue
        code = "".join(cell["source"])
        if code.startswith("%%writefile "):
            name, code = code.split("\n", 1)
            name = name.split()[1]
            names.append(name)
            assert Path(name).read_text().strip() == code.strip()
            if name.endswith(".cpp"):
                continue
        compile(code, "notebook", "exec")
    assert names == list(SOURCES)


def test_resume_exact_cpu(tmp_path):
    full = learn.train(tmp_path / "full", "MLP", steps=20000)
    collect = learn.collect
    with patch.object(learn, "collect") as mock:
        # Stop just after saving the first PPO update.
        def stop(*args):
            if mock.call_count == 2:
                raise InterruptedError
            return collect(*args)

        mock.side_effect = stop
        with pytest.raises(InterruptedError):
            learn.train(tmp_path / "partial", "MLP", steps=20000)
    resumed = learn.train(tmp_path / "partial", "MLP", steps=20000, resume=True)
    for a, b in zip(full.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
    net = load(tmp_path / "partial", "MLP", 20000)
    env = Rooms(3)
    x = torch.from_numpy(history(env.reset([466, 467, 468])[0]))
    torch.testing.assert_close(net(x)[0][0], net(x[:1])[0][0])


def test_live_and_paired_replays():
    client = TestClient(app)
    api = "/api/hide/"
    for bad in ({"mode": 4}, {"delay": 0}, {"seed": -4}):
        assert client.post(api + "replay", json=bad).status_code == 422
    if not Path("runs/hide/manifest.json").is_file():
        pytest.skip("Install the complete run")
    run = client.get(api + "run").json()
    assert run["role"] == "seeker" and len(run["summary"]) == 36
    assert client.get(api + "download/summary").status_code == 200
    assert client.post(api + "replay", json={"middle": 123}).status_code == 422
    cfg = {"seed": 466, "mode": 2, "delay": 10}
    cells = client.post(api + "replay", json=cfg).json()
    assert len(cells) == 9 and all(
        c["frames"][0] == cells[0]["frames"][0] for c in cells
    )
    for c in cells:
        assert all(d["obs"][16:] == [0, 0, 0] for d in c["decisions"][1:11])
    cell = cells[-1]
    net = load("runs/hide", "Transformer", run["steps"])
    assert cell["result"] == evaluate(net, [466, 467], 10, 2)[0]
    with client.websocket_connect(api + "play") as ws:
        ws.send_json(cfg)
        assert ws.receive_json()["frame"] == cell["frames"][0]
        for j, d in enumerate(cell["decisions"]):
            ws.send_json(d["action"])
            assert ws.receive_json()["frame"] == cell["frames"][j + 1]
    with client.websocket_connect(api + "play") as ws:
        ws.send_json({})
        ws.receive_json()
        ws.send_json(7)
        assert ws.receive()["code"] == 1008


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_hider_reacts_to_approach(mode):
    # Same map and strategy. Only the seeker's route changes.
    chase, idle = Rooms(mode=mode), Rooms(mode=mode)
    for action in [0] * 6 + [1] * 4 + [0] * 5:
        chase.step(action)
        idle.step(6)
    escape = chase.frame()
    static = idle.frame()
    assert escape["evading"] and not static["evading"]
    assert escape["hider"][:2] != static["hider"][:2]
    assert len(escape["cells"]) == 29 * 19
    assert not escape["visible"] and not escape["outcome"]
    assert np.all(chase.observe()[0, 16:] == 0)


def test_hider_never_steps_into_tag():
    archives = [Path("runs/hide"), Path("runs/hide-demo")]
    replays = [path for root in archives for path in root.glob("*/replay-*.json")]
    if not replays:
        pytest.skip("Install a training run for recorded trajectories")
    for path in replays:
        frames = json.loads(path.read_text())["frames"]
        result = audit(frames)
        assert result["unsafe_moves"] == result["failed_retreats"] == 0, path
