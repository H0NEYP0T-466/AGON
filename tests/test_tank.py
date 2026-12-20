import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app import app
from tank.env import ACTIONS, LIMIT, OBS, Arena
from tank.learn import load, matches, train
from tank.report import SOURCES, read


def test_native_collisions(tmp_path):
    binary = tmp_path / "physics"
    subprocess.run(
        ["g++", "-std=c++17", "tests/tank_physics.cpp", "-o", str(binary)], check=True
    )
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("battle", [False, True])
def test_batch_seed_and_reset(battle):
    a = Arena(1, battle, True)
    b = Arena(4, battle, True)
    a.reset(411)
    b.reset([410, 411, 412, 413])
    assert b.observe().shape == (4, OBS)
    for i in range(55):
        s, r, *_ = a.step(i % len(ACTIONS))
        o, v, *_ = b.step([0, i % len(ACTIONS), 0, 0])
        np.testing.assert_equal(o[1], s[0])
        np.testing.assert_equal(b.state()[1], a.state()[0])
        assert v[1] == r[0]
    b.reset_at([0, 2, 3], [1, 2, 3])
    np.testing.assert_equal(b.state()[1], a.state()[0])
    assert b.score[1] == a.score[0] and np.all(b.score[[0, 2, 3]] == 0)
    with pytest.raises(IndexError):
        b.reset_at([-1], [1])


def test_side_coordinates_and_cooldown():
    env = Arena(battle=True)
    env.step(5, 0)
    assert env.frame()["actors"][0][4] == 1
    assert env.observe(1)[0, 0] < 0.2
    assert env.observe(1)[0, 17] > 0
    for i in range(14):
        env.step(5, 0)
    assert env.frame()["actors"][0][4] == 1
    env.step(5, 0)
    assert env.frame()["actors"][0][4] == 2


@pytest.mark.parametrize("battle,result", [(False, 1), (True, 3)])
def test_timeout_terminal_freeze(battle, result):
    env = Arena(battle=battle)
    for _ in range(LIMIT):
        _, _, term, trunc, info = env.step(0 if battle else 5, 0)
    assert term[0] and not trunc[0] and info["outcome"][0] == result
    last = env.frame()
    assert last["actors"][0][4] == 0
    assert env.step(1, 5)[1][0] == 0 and env.frame() == last


def test_notebook_embeds_current_code():
    cells = json.loads(Path("notebooks-tank/tank.ipynb").read_text())["cells"]
    names = []
    for cell in cells:
        if cell["cell_type"] != "code":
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


def test_train_resume_and_reload(tmp_path):
    # Simulate interruption after the intermediate resume file was committed.
    from unittest.mock import patch

    from tank import learn

    original = learn.collect
    with patch.object(learn, "collect") as mocked:

        def stop(*args):
            if mocked.call_count == 2:
                raise RuntimeError("interrupt")
            return original(*args)

        mocked.side_effect = stop
        with pytest.raises(RuntimeError, match="interrupt"):
            train(tmp_path, "MLP", 20000, 42, "cpu")
    train(tmp_path, "MLP", 20000, 42, "cpu", True)
    rows = read(tmp_path / "MLP" / "training.csv")
    assert [r["step"] for r in rows] == ["10000", "20000"]
    assert all(np.isfinite(float(r["gradient_norm"])) for r in rows)
    first = load(tmp_path, "MLP", 0)
    last = load(tmp_path, "MLP", 20000)
    assert not torch.equal(first.actor.weight, last.actor.weight)
    with pytest.raises(ValueError):
        train(tmp_path, "MLP", 20000, 43, "cpu", True)


def test_api_inputs(monkeypatch, tmp_path):
    from backend import tanks

    client = TestClient(app)
    with client.websocket_connect("/api/tank/play") as ws:
        ws.send_json({})
        assert "walls" in ws.receive_json()
        ws.send_json(len(ACTIONS))
        assert ws.receive()["code"] == 1008
    assert client.post("/api/tank/replay", json={"seed": -1}).status_code == 422
    monkeypatch.setattr(tanks, "RUNS", tmp_path)
    assert client.get("/api/tank/run").status_code == 503


@pytest.mark.parametrize("battle", [False, True])
def test_scripted_replays_and_manual_match(battle):
    if not Path("runs/tank/manifest.json").is_file():
        pytest.skip("Install the full Tank Arena run to test its recordings")
    client = TestClient(app)
    base = "/api/tank/"
    run = client.get(base + "run").json()
    assert len(run["summary"]) == 64 and len(run["duels"]) == 6
    assert client.post(base + "replay", json={"middle": 123}).status_code == 422
    args = {"battle": battle, "seed": 466, "specialist": False}
    cells = client.post(base + "replay", json=args).json()
    assert len(cells) == 9
    assert all(
        c["walls"] == cells[0]["walls"] and c["frames"][0] == cells[0]["frames"][0]
        for c in cells
    )
    cell = cells[-1]
    net = load("runs/tank", "Transformer", run["steps"])
    fresh = matches(net, [466], battle, record=True)
    from scripts.import_tank import same_frame

    assert same_frame(cell["frames"], fresh["frames"])
    assert [d["action"] for d in cell["decisions"]] == [
        d["action"] for d in fresh["decisions"]
    ]
    with client.websocket_connect(base + "play") as ws:
        ws.send_json(args)
        assert ws.receive_json()["frame"] == cell["frames"][0]
        for j, d in enumerate(cell["decisions"]):
            ws.send_json({"action": d["action"], "aim": d["aim"]})
            assert ws.receive_json()["frame"] == cell["frames"][j + 1]


def test_duel_matches_live():
    if not Path("runs/tank/manifest.json").is_file():
        pytest.skip("Install the full Tank Arena run for duels")
    client = TestClient(app)
    args = dict(left="LSTM", right="RNN", battle=True, seed=450000)
    (cell,) = client.post("/api/tank/replay", json=args).json()
    assert cell["frames"][-1]["outcome"] != 0
    assert len(cell["decisions"]) == len(cell["frames"]) - 1
    for decision in cell["decisions"]:
        for side in (decision, decision["opponent"]):
            assert len(side["probs"]) == len(ACTIONS)
            assert sum(side["probs"]) == pytest.approx(1.0)
            assert np.argmax(side["probs"]) == side["action"]
    with client.websocket_connect("/api/tank/play") as ws:
        ws.send_json(args)
        assert ws.receive_json()["frame"] == cell["frames"][0]
        for j, d in enumerate(cell["decisions"]):
            ws.send_json({"action": d["action"], "aim": d["aim"]})
            assert ws.receive_json()["frame"] == cell["frames"][j + 1]


def test_corrupt_archive_never_activates(tmp_path):
    from zipfile import ZipFile

    from scripts.import_tank import install

    file = tmp_path / "partial.zip"
    with ZipFile(file, "w") as z:
        z.writestr("manifest.json", json.dumps({"files": {"log.csv": "wrong"}}))
        z.writestr("log.csv", b"truncated")
    with pytest.raises(ValueError, match="Checksum"):
        install(file, tmp_path / "active")
    assert not (tmp_path / "active").exists()


def test_aiming_reward_and_cooling():
    env = Arena(1, True)
    env.reset(12345)
    a = env.frame()["actors"]
    bearing = np.arctan2(a[1][1] - a[0][1], a[1][0] - a[0][0])
    angle = a[0][2]
    for _ in range(round(abs(bearing - angle) / 0.14)):
        env.step(4 if bearing > angle else 3, 0)
    # Long shots are discouraged, even if aligned.
    assert env.step(5, 0)[1][0] < 0
    assert env.step(5, 0)[1][0] < 0


def test_moving_enemy_takes_a_seeded_route_and_fires():
    a = Arena(128)
    a.reset(np.arange(410000, 410128))
    start = a.state()
    assert np.all(start[:, 3] == start[:, 9])
    for _ in range(20):
        a.step(0)
    end = a.state()
    assert np.all(end[:, 10] > 0)
    assert np.all(np.linalg.norm(end[:, 6:8] - start[:, 6:8], axis=1) > 0)
    b = Arena(128)
    b.reset(np.arange(410000, 410128))
    for _ in range(20):
        b.step(9)
    np.testing.assert_equal(end[:, 6:8], b.state()[:, 6:8])
    assert np.any(end[:, 8] != b.state()[:, 8])


@pytest.mark.parametrize("command", [10, 11])
def test_strafe_and_fire_same_command(command):
    arena = Arena()
    before = arena.frame()["actors"][0]
    arena.step(command)
    after = arena.frame()["actors"][0]
    assert after[4] == 1 and before[2] == after[2]
    assert (after[1] - before[1]) * (1 if command == 11 else -1) > 0
    arena.step(command)
    assert arena.frame()["actors"][0][4] == 1
    quiet = Arena(battle=False)
    quiet.step(command)
    assert quiet.frame()["actors"][0][4] == 0


def test_fixed_opponent_fires_without_moving():
    arena = Arena()
    start = arena.frame()["actors"][1]
    for _ in range(8):
        arena.step(1, -2)
    enemy = arena.frame()["actors"][1]
    assert enemy[:2] == start[:2] and enemy[4] == 1


def test_dodge_counter_uses_a_vacated_position_once():
    from tank.motion import dodges

    frames = [
        {
            "actors": [[0, 3 * i]],
            "outcome": 0,
            "shells": [[35 - 6 * i, 0, 90 - i, 1], [30 - 6 * i, 0, 90 - i, 0]],
        }
        for i in range(8)
    ]
    assert dodges(frames) == [4]
    for f in frames:
        f["actors"] = [[0, 0]]
    assert not dodges(frames)


def test_default_battle_final_agents_fight_the_moving_opponent():
    if not Path("runs/tank/manifest.json").is_file():
        pytest.skip("Install the full Tank Arena run for the demo")
    client = TestClient(app)
    cells = client.post("/api/tank/replay", json={"seed": 466}).json()
    for cell in cells[-3:]:
        a, b = cell["frames"][0]["actors"], cell["frames"][-1]["actors"]
        assert all(a[i][:2] != b[i][:2] for i in (0, 1))
        assert b[1][4] > 0
        end = cell["frames"][-1]
        assert end["outcome"] == 1 and end["direct"] and 0 < end["hit_range"] <= 165
        assert b[0][4] > 0 and end["closest"] < 150
        assert all(len(d["point"]) == 2 for d in cell["decisions"])
    fixed = client.post(
        "/api/tank/replay", json={"seed": 466, "stationary": True}
    ).json()
    for cell in fixed:
        frames = cell["frames"]
        assert frames[0]["actors"][1][:2] == frames[-1]["actors"][1][:2]


def test_independent_turret_and_slew_limit():
    env = Arena()
    before = env.frame()
    angle = before["guns"][0]
    env.step(1, 0, gun=angle + 1.3)
    moved = env.frame()
    assert moved["actors"][0][2] == before["actors"][0][2]
    assert moved["guns"][0] - angle == pytest.approx(0.19, abs=1e-6)
    env.step(5, 0, gun=angle + 0.19)
    shell = env.frame()["shells"][0]
    x, y = moved["actors"][0][:2]
    assert np.arctan2(shell[1] - y, shell[0] - x) == pytest.approx(
        angle + 0.19, abs=1e-5
    )


def test_tracking_ignores_labels_across_reset():
    from tank.learn import policy
    from tank.tracking import fit_tracker

    net = policy("RNN")
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    cut = torch.zeros(9, 1, dtype=torch.bool)
    cut[4] = True
    h = torch.rand(9, 8, OBS)
    before = net.tracker.output.weight.clone()
    assert fit_tracker(net, opt, h, cut) == 0
    torch.testing.assert_close(before, net.tracker.output.weight)
    cut.zero_()
    assert fit_tracker(net, opt, h, cut) > 0
    assert not torch.equal(before, net.tracker.output.weight)


def test_current_aim_control_and_rotated_frame():
    from agon.policy import history
    from tank.learn import policy

    arena = Arena()
    net = policy("Transformer")
    for side in (0, 1):
        h = torch.tensor(history(arena.observe(side)))
        angle, point = net.tracker.aim(h, True)
        target = np.array(arena.frame()["actors"][1 - side][:2])
        if side:
            target = np.array([360, 240]) - target
        np.testing.assert_allclose(point.numpy()[0], target, atol=4e-5)
        assert torch.isfinite(angle).all()


def test_survival_forecast_and_clearance():
    from tank.survival import Evader, MOVES, risks

    # Approaching through the centre threatens a stationary tank. Reversing
    # the projectile's direction or strafing out of its path removes danger.
    risk = risks(
        torch.tensor([[60.0, 0.0], [60.0, 0.0]]),
        torch.tensor([[-7.0, 0.0], [7.0, 0.0]]),
    )
    assert risk[0, 0] > 1 and risk[0, 3] == 0 and risk[1, 0] == 0
    h = torch.zeros(1, 8, 40)
    h[0, :, 2] = 1
    h[0, :, 0] = torch.arange(8) * 3 / 360
    h[0, :, 17] = (90 - torch.arange(8) * 10) / 360
    h[0, :, 19] = 1
    net = Evader("LSTM")
    tracks, batch = net.tracks(h)
    assert batch.tolist() == [0]
    torch.testing.assert_close(
        tracks[0, :, 2] * 40, torch.arange(7, -1, -1) * 7.0, atol=1e-5, rtol=0
    )
    assert int(net(h)[0].argmax()) in MOVES


def test_survival_notebook_sources():
    cells = json.loads(Path("notebooks-survival/survival.ipynb").read_text())["cells"]
    names = []
    for cell in cells:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            if code.startswith("%%writefile "):
                name, code = code.split("\n", 1)
                name = name.split()[1]
                names.append(name)
                assert Path(name).read_text().strip() == code.strip()
            else:
                compile(code, "notebook", "exec")
    assert names == [*SOURCES, "tank/survival.py"]


def test_survival_specialist_replays():
    if not Path("runs/survival/manifest.json").is_file():
        pytest.skip("Install the Survival training run")
    from tank.survival import load_evader, MOVES, SAMPLES

    client = TestClient(app)
    run = client.get("/api/tank/run").json()
    assert len(run["survival"]) == 28
    assert client.post("/api/tank/replay", json={"specialist": True}).status_code == 422
    cells = client.post("/api/tank/replay", json={"battle": False}).json()
    assert len(cells) == 9
    for c in cells[-3:]:
        net = load_evader("runs/survival", c["kind"], SAMPLES)
        result = matches(net, [466], False, record=True)
        assert c["frames"] == result["frames"]
        assert all(d["action"] in MOVES for d in c["decisions"])
        assert c["frames"][-1]["actors"][0][4] == 0
    assert client.get("/api/tank/download/survival-summary").status_code == 200


def test_custom_survival_clock_and_rate_validation():
    client = TestClient(app)
    for args in (
        {"seconds": 11},
        {"seconds": 61},
        {"shots": 31},
        {"shots": -1},
        {"shots": 1.5},
        {"battle": True, "seconds": 24},
    ):
        assert (
            client.post("/api/tank/replay", json={"battle": False, **args}).status_code
            == 422
        )
    env = Arena(battle=False, seconds=60)
    for _ in range(900):
        env.step(0, 0)
    assert env.frame()["outcome"] == 1 and env.state()[0, -5] == 900


def test_custom_survival_vs_live():
    client = TestClient(app)
    cfg = dict(
        seed=466, battle=False, seconds=24, shots=30, stationary=True, specialist=False
    )
    if not Path("runs/tank/manifest.json").exists():
        pytest.skip("Full run needed for custom replays")
    response = client.post("/api/tank/replay", json=cfg)
    assert response.status_code == 200
    match = response.json()[7]
    assert match["frames"][16]["actors"][1][4] == 3
    with client.websocket_connect("/api/tank/play") as ws:
        ws.send_json(cfg)
        assert ws.receive_json()["frame"] == match["frames"][0]
        for i, d in enumerate(match["decisions"], 1):
            ws.send_json({"action": d["action"], "aim": d["aim"]})
            assert ws.receive_json()["frame"] == match["frames"][i]
