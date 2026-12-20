import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from agon.experiment import model_at
from agon.policy import KINDS, WINDOW, Policy, advance, history
from agon.train import advantages, evaluate, train
from agon.velocity import LIMIT, OBS, Velocity
from backend.app import app

torch.set_num_threads(1)


@pytest.mark.parametrize("hard", [False, True])
def test_batch_matches_single(hard):
    one = Velocity(1, hard)
    batch = Velocity(3, hard)
    one.reset(733)
    batch.reset([732, 733, 734])
    for i in range(15):
        obs, r, term, trunc, _ = one.step([i % 3])
        matrix, rewards, *_ = batch.step([0, i % 3, 2])
        assert batch.frame(1) == one.frame()
        np.testing.assert_equal(matrix[1], obs[0])
        assert r[0] == rewards[1]
        if term[0] or trunc[0]:
            break
    prev = batch.frame(1)
    batch.reset_at([0, 2], [410000, 410001])
    assert batch.frame(1) == prev
    assert batch.frame(0)[3:] == [0, 0, 0, 0]


def test_timeout_no_farming():
    v = Velocity()
    v.reset()
    for _ in range(LIMIT):
        _, reward, end, timeout, _ = v.step(3)
        assert reward[0] < 0 and not end[0]
    assert timeout[0] and v.gates[0] == 0


def test_track_clearance_and_crashes():
    v = Velocity(100)
    obs, _ = v.reset(np.arange(410000, 410100))
    assert np.all(np.abs(v.offset()) < 1e-6) and obs.shape == (100, OBS)
    assert np.all(np.isfinite(obs))
    crashed = np.zeros(100, dtype=bool)
    for _ in range(50):
        _, _, term, _, i = v.step(np.zeros(100, dtype=int))
        np.testing.assert_equal(term, i["crash"])
        crashed |= term
    assert crashed.all()


def test_advantages_cut_at_episode_end():
    x = torch.tensor([[1.0], [2.0]])
    done = torch.tensor([[True], [False]])
    a = advantages(x, done, torch.zeros_like(x), torch.tensor([10.0]))
    torch.testing.assert_close(a, torch.tensor([[1.0], [11.9]]))


@pytest.mark.parametrize("kind", KINDS)
def test_network_history_and_gradients(kind):
    torch.manual_seed(12)
    m = Policy(kind)
    h = torch.randn(5, WINDOW, OBS, requires_grad=True)
    z, v = m(h)
    torch.testing.assert_close(z[:1], m(h[:1])[0])
    (z.mean() + v.mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    assert bool(h.grad[:, :-1].abs().sum() > 0) == (kind != "MLP")
    nextobs = np.array([[2] * OBS], dtype="f")
    window = history(nextobs)
    advance(window, nextobs + 1)
    assert np.all(window[:, -2] == 2) and np.all(window[:, -1] == 3)


def test_resume_from_midpoint(tmp_path, monkeypatch):
    # Save a real halfway checkpoint and simulate an interrupted run.
    import agon.train as engine

    old = engine.rollout
    calls = []

    def interrupt(*args):
        if calls:
            raise InterruptedError()
        calls.append(True)
        return old(*args)

    with monkeypatch.context() as context:
        context.setattr(engine, "rollout", interrupt)
        with pytest.raises(InterruptedError):
            train(tmp_path, "MLP", 20000)
    net = train(tmp_path, "MLP", 20000, resume=True)
    restored = model_at(tmp_path / "MLP" / "20000.pt", "MLP", 20000)
    assert evaluate(net, [466], record=True) == evaluate(restored, [466], record=True)
    with (tmp_path / "MLP" / "training.csv").open() as f:
        assert [r["step"] for r in csv.DictReader(f)] == ["10000", "20000"]


def test_serving_and_driving(monkeypatch, tmp_path):
    monkeypatch.setenv("AGON_RUN", str(tmp_path))
    client = TestClient(app)
    assert client.get("/api/run").status_code == 503
    assert client.post("/api/comparisons", json={"seed": -1}).status_code == 422
    v = Velocity()
    v.reset(466)
    with client.websocket_connect("/api/drive") as ws:
        ws.send_json({"seed": 466})
        assert ws.receive_json()["frame"] == v.frame()
        ws.send_json(0)
        v.step([0])
        assert ws.receive_json()["frame"] == v.frame()


@pytest.mark.parametrize("folder", ["notebooks", "notebooks-cpu"])
def test_notebook_source(folder):
    doc = json.loads((Path(folder) / "velocity.ipynb").read_text())
    names = []
    for c in doc["cells"]:
        if c["cell_type"] != "code":
            continue
        text = "".join(c["source"])
        if text.startswith("%%writefile"):
            name, text = text.split("\n", 1)
            name = name.split()[1]
            names.append(name)
            assert text.strip() == Path(name).read_text().strip()
        compile(text, "cell", "exec")
    assert len(names) == 5


def test_reversing_and_gate_reentry():
    car = Velocity()
    car.reset(466)
    car.angle += np.pi
    car.speed[:] = 2
    _, reward, *_ = car.step(0)
    assert car.progress[0] < 0 and reward[0] < 0 and car.gates[0] == 0
    # Start just short of the gate, then replay the crossing with the gate already earned.
    for previous in (0, 1):
        car.reset(466)
        car.progress[:] = 1 / 12 - 1e-5
        car.gates[:] = previous
        _, reward, *_ = car.step(0)
        assert car.gates[0] == 1
        if previous == 0:
            first = reward[0]
        else:
            assert first - reward[0] == pytest.approx(0.4)


def test_run_selection(monkeypatch, tmp_path):
    from backend import app as api

    monkeypatch.delenv("AGON_RUN", raising=False)
    monkeypatch.setattr(api, "RUNS", tmp_path)
    for name in ("velocity", "velocity-cpu"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "manifest.json").write_text("{}")
        (folder / "summary.csv").write_text(name)
    client = TestClient(app)
    assert client.get("/api/download/summary").text == "velocity"
    assert (
        client.get("/api/download/summary?source=velocity-cpu").text == "velocity-cpu"
    )
    assert client.get("/api/download/summary?source=../other").status_code == 404
    monkeypatch.setenv("AGON_RUN", str(tmp_path / "velocity-cpu"))
    assert client.get("/api/download/summary?source=velocity").status_code == 404


def test_saved_steps_only_offers_complete_grid(tmp_path, monkeypatch):
    from backend import app as api

    meta = {
        "steps": 200000,
        "files": {
            f"{kind}/{step}.pt": "digest"
            for kind in KINDS[:3]
            for step in (0, 10000, 50000, 100000, 200000)
        },
    }
    meta["files"]["LSTM/20000.pt"] = "unmatched"
    assert api.saved_steps(meta) == [0, 10000, 50000, 100000, 200000]
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    monkeypatch.setenv("AGON_RUN", str(tmp_path))
    client = TestClient(app)
    for step in (20000, 200000, 300000):
        assert client.post("/api/comparisons", json={"middle": step}).status_code == 422


def test_multiple_laps_preserve_motion_and_reset_deadline():
    car = Velocity(laps=2)
    car.reset(466)
    car.time[:] = LIMIT - 1
    car.progress[:] = 1 - 1e-5
    car.gates[:] = 11
    car.speed[:] = 2
    _, reward, done, timeout, info = car.step(0)
    assert not (done[0] or timeout[0] or info["lap"][0])
    assert car.gates[0] == 12 and car.progress[0] > 1
    assert car.speed[0] > 2 and reward[0] > 6
    assert car.lap_start[0] == LIMIT
    _, reward, done, timeout, _ = car.step(0)
    assert not (done[0] or timeout[0]) and reward[0] < 6
    car.time[:] = 2 * LIMIT - 1
    car.progress[:] = 2 - 1e-5
    car.gates[:] = 23
    _, _, done, timeout, info = car.step(0)
    assert done[0] and not timeout[0] and info["lap"][0]
    assert car.gates[0] == 24
    car.reset(466)
    assert car.lap_start[0] == 0 and car.gates[0] == 0
    car.time[:] = LIMIT - 1
    assert car.step(3)[3][0]


def test_lap_count_validation():
    client = TestClient(app)
    for count in (0, 11, 1.5, True):
        assert client.post("/api/comparisons", json={"laps": count}).status_code == 422
    with client.websocket_connect("/api/drive") as ws:
        ws.send_json({"laps": 0})
        assert ws.receive()["code"] == 1008


def test_multi_lap_real_policy_and_manual_drive():
    root = Path("runs/velocity")
    if not (root / "manifest.json").exists():
        pytest.skip("Full Kaggle run not installed")
    net = model_at(root / "Transformer" / "2000000.pt", "Transformer", 2000000)
    first = evaluate(net, [466], record=True)
    race = evaluate(net, [466], record=True, laps=3)
    assert race["frames"][: len(first["frames"])] == first["frames"]
    assert first["result"]["lap"] and race["result"]["lap"]
    assert race["result"]["gates"] == 36
    assert race["result"]["steps"] > LIMIT
    with TestClient(app).websocket_connect("/api/drive") as ws:
        ws.send_json({"seed": 466, "laps": 3})
        first_frame = ws.receive_json()
        assert first_frame["frame"] == race["frames"][0]
        assert first_frame["obs"] == race["decisions"][0]["obs"]
        for i, decision in enumerate(race["decisions"], start=1):
            ws.send_json(decision["action"])
            message = ws.receive_json()
            assert message["frame"] == race["frames"][i]
            if i < len(race["decisions"]):
                assert message["obs"] == race["decisions"][i]["obs"]
            assert message["status"] == (
                "Race complete" if i == len(race["decisions"]) else ""
            )
