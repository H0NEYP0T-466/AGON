import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app import app
from vault.game import DELAYS, LENGTHS, Vault, scenarios, score
from vault.learn import KINDS, Policy, evaluate, inputs, load, train
from vault.report import SOURCES


def test_round_rules_and_cue_mask():
    for length in LENGTHS:
        for delay in DELAYS:
            env = Vault()
            obs, _ = env.reset(466, {"length": length, "delay": delay})
            for i in range(length + delay):
                assert obs["cue"] == (env.code[i] if i < length else None)
                obs, r, done, _, _ = env.step(1)
                assert r == 0 and not done and not env.presses
            rewards = []
            for i, id_ in enumerate(env.code):
                assert obs["cue"] is None and obs["slot"] == i
                obs, r, done, _, _ = env.step(env.layout.index(id_))
                rewards.append(r)
            assert done and sum(rewards) == length + 3
            with pytest.raises(RuntimeError):
                env.step(0)
    assert score(np.array([False, True, True])).tolist() == [-1, 1, 1]
    a, p = scenarios([466], 3)
    b, q = scenarios([466], 16)
    assert np.array_equal(p, q) and np.array_equal(a, b[:, :3])
    assert len(set(b[0])) < 16


@pytest.mark.parametrize("kind", KINDS)
def test_context_isolation_and_pad_permutations(kind):
    net = Policy(kind).eval()
    codes, pads = scenarios([1, 2], 8)
    x, p, hints = inputs(codes, pads, False, "cpu")
    assert not hints.any()
    single, _ = net(x[:1], p[:1], 2, hints[:1])
    batch, _ = net(x, p, 2, hints)
    torch.testing.assert_close(single, batch[:1])
    shifted, _ = net(x, p.roll(1, 1), 2, hints)
    torch.testing.assert_close(shifted, batch.roll(1, 2))
    blank, v = net(x, p, 2, hints, True)
    other, u = net((x + 1) % 4, p, 2, hints, True)
    torch.testing.assert_close(blank, other)
    torch.testing.assert_close(v, u)
    if kind == "MLP":
        torch.testing.assert_close(blank, batch)
    hinted = inputs(codes, pads, True, "cpu")[-1]
    visible, _ = net(x, p, 2, hinted)
    hinted[:, 3:] = 0
    truncated, _ = net(x, p, 2, hinted)
    torch.testing.assert_close(visible[:, :3], truncated[:, :3])


def test_resume_and_notebook(tmp_path):
    model = train(tmp_path, "RNN", 123, 5000, "cpu")
    saved = load(tmp_path, "RNN", 5000)
    assert all(
        torch.equal(p, q)
        for p, q in zip(model.parameters(), saved.parameters(), strict=True)
    )
    model = train(tmp_path, "RNN", 123, 10000, "cpu", True)
    assert evaluate(model, [1, 2], 3, 2)[0].shape == (2, 3)
    cells = json.loads(Path("notebooks-vault/vault.ipynb").read_text())["cells"]
    for src in SOURCES:
        block = next(
            "".join(c["source"])
            for c in cells
            if c["source"][0].strip() == "%%writefile " + src
        )
        assert block.split("\n", 1)[1].strip() == Path(src).read_text().strip()


def test_api_and_play():
    client = TestClient(app)
    cfg = {"seed": 0, "length": 5, "delay": 6}
    play = "/api/vault/play"
    data = client.post(play, json=cfg).json()
    actions = [data["pads"].index(x) for x in data["code"]]
    for n in range(1, 6):
        result = client.post(play, json={**cfg, "presses": actions[:n]}).json()
        assert result["hits"] == [True] * n
        assert (result["code"] is None) == (n < 5)
    assert client.post(play, json={**cfg, "presses": [4]}).status_code == 422
    assert client.post(play, json={**cfg, "length": 4}).status_code == 422
    assert client.get("/api/vault/download/secrets").status_code in (404, 503)


@pytest.mark.skipif(
    not Path("runs/vault/manifest.json").exists(), reason="Full run required"
)
def test_kaggle_replays():
    client = TestClient(app)
    run = client.get("/api/vault/run").json()
    assert len(run["checkpoints"]) == 31
    path = "/api/vault/replay"
    assert client.post(path, json={"middle": 23}).status_code == 422
    for mode in ("memory", "visible", "cleared"):
        match = client.post(path, json={"mode": mode, "length": 8}).json()
        assert len(match["cells"]) == 9
        for c in match["cells"]:
            hits = []
            for i, d in enumerate(c["decisions"]):
                assert d["action"] == np.argmax(d["probs"])
                assert sum(d["probs"]) == pytest.approx(1.0)
                hits.append(match["pads"][d["action"]] == match["code"][i])
            assert hits == c["hits"]
            assert score(np.asarray(hits)).tolist() == c["rewards"]
