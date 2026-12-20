"""One mixed-mode PPO policy per architecture. All terminal results have zero bootstrap."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from agon.policy import KINDS, Policy, advance, history
from agon.train import BATCH, LR, advantages, append, update

from .tracking import Tracker, fit_tracker
from .env import ACTIONS, LIMIT, OBS, VERSION, Arena

N = 500
HORIZON = BATCH // N


def policy(kind):
    net = Policy(kind, OBS, len(ACTIONS))
    net.tracker = Tracker(kind)
    return net


def load(root, kind, step):
    state = torch.load(
        Path(root) / kind / f"{step}.pt", map_location="cpu", weights_only=True
    )
    if (state["version"], state["kind"], state["step"]) != (VERSION, kind, step):
        raise ValueError("Wrong Tank Arena checkpoint")
    net = policy(kind)
    net.load_state_dict(state["weights"])
    return net.eval()


@torch.no_grad()
def matches(
    net,
    seeds,
    battle=True,
    hard=False,
    other=None,
    record=False,
    forget=False,
    stationary=False,
    no_lead=False,
    seconds=12,
    shots=0,
):
    if record and len(seeds) != 1:
        raise ValueError("Record one match at a time")
    arena = Arena(len(seeds), battle, hard, seconds=seconds, shots=shots)
    h = history(arena.reset(seeds)[0])
    h2 = history(arena.observe(1)) if other is not None else None
    device = next(net.parameters()).device if isinstance(net, Policy) else "cpu"
    rng = np.random.default_rng(467)
    if record:
        frames = [arena.frame()]
        decisions = []
    for _ in range(arena.limit):
        gun = gun2 = np.nan
        if isinstance(net, str):
            a = (
                np.zeros(len(seeds), int)
                if net == "Idle"
                else rng.integers(len(ACTIONS), size=len(seeds))
            )
        else:
            x = torch.from_numpy(h).to(device)
            if forget:
                x = x[:, -1:].expand_as(x)
            logits, value = net(x)
            direction, point = net.tracker.aim(x, no_lead)
            gun = direction.cpu().numpy()
            a = logits.argmax(1).cpu().numpy()
        b = -2 if stationary else None
        if other is not None:
            x2 = torch.from_numpy(h2).to(device)
            other_logits = other(x2)[0]
            b = other_logits.argmax(1).cpu().numpy()
            gun2 = other.tracker.aim(x2)[0].cpu().numpy() + np.pi
        if record:
            decisions.append(
                dict(
                    action=int(a[0]),
                    aim=float(gun[0]),
                    point=point[0].tolist(),
                    probs=logits[0].softmax(0).tolist(),
                    obs=h[0, -1].tolist(),
                    value=float(value[0]),
                )
            )
            if other is not None:
                decisions[-1]["opponent"] = {
                    "action": int(b[0]),
                    "probs": other_logits[0].softmax(0).tolist(),
                }
        obs, _, done, _, info = arena.step(a, b, gun, gun2)
        advance(h, obs)
        if other is not None:
            advance(h2, arena.observe(1))
        if record:
            frames.append(arena.frame())
        if done.all():
            break
    if record:
        return dict(frames=frames, decisions=decisions, walls=arena.walls())
    s = arena.state()
    return [
        dict(
            seed=int(seed),
            outcome=int(r[-2]),
            ticks=int(r[-5]),
            shots=int(r[4]),
            hits=int(r[5]),
            bounces=int(r[-1]),
            closest=float(r[94]),
            hit_range=float(r[95]),
            direct=int(r[96]),
            score=float(score),
        )
        for seed, r, score in zip(seeds, s, arena.score)
    ]


@torch.no_grad()
def collect(net, env, h, rng, device):
    seq = []
    actions = []
    logs = []
    values = []
    rewards = []
    ends = []
    scores = []
    for _ in range(HORIZON):
        x = torch.from_numpy(h.copy()).to(device)
        logits, v = net(x)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        seq.append(x)
        actions.append(a)
        logs.append(dist.log_prob(a))
        values.append(v)
        gun = net.tracker.aim(x)[0].cpu().numpy()
        obs, r, done, _, _ = env.step(a.cpu().numpy(), gun=gun)
        rewards.append(r)
        ends.append(done)
        advance(h, obs)
        ids = np.flatnonzero(done)
        if len(ids):
            scores.extend(env.score[ids])
            env.reset_at(ids, rng.integers(1000, 350000, len(ids)))
            h[ids] = history(env.observe()[ids])
    last = net(torch.from_numpy(h).to(device))[1]
    v = torch.stack(values)
    adv = advantages(
        torch.tensor(np.stack(rewards), device=device),
        torch.tensor(np.stack(ends), device=device),
        v,
        last,
    )
    norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    return (
        (
            torch.cat(seq),
            torch.cat(actions),
            torch.cat(logs),
            norm.flatten(),
            (adv + v).flatten(),
        ),
        scores,
        torch.tensor(np.stack(ends), device=device),
    )


def checkpoints(steps):
    return sorted(
        {
            0,
            steps // 2,
            steps,
            *range(BATCH, min(steps, 100000) + 1, BATCH),
            *range(100000, steps + 1, 100000),
        }
    )


def train(root, kind, steps, seed, device, resume=False):
    if steps <= 0 or steps % (2 * BATCH):
        raise ValueError("Use a multiple of 20000")
    folder = Path(root) / kind
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = policy(kind).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5)
    config = dict(
        version=VERSION,
        seed=seed,
        kind=kind,
        steps=steps,
        parameters=sum(p.numel() for p in net.parameters()),
        device=device,
        actions=ACTIONS,
        observations=OBS,
        history=8,
        tracker_horizon=8,
        tracker_width=16,
        envs=N,
        horizon=HORIZON,
        epochs=4,
        minibatch=2500,
        lr=LR,
        gamma=0.99,
        gae=0.95,
        clip=0.2,
    )
    resume_file = folder / "resume.pt"
    first = 0
    elapsed = 0
    best = -float("inf")
    env = Arena(N, None, None)
    h = history(env.reset(rng.integers(1000, 350000, N))[0])
    if resume and resume_file.exists():
        saved = torch.load(resume_file, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Training configuration mismatch")
        first = saved["step"]
        elapsed = saved["elapsed"]
        best = saved["best"]
        net.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["cuda"])
        for name in ["training", "validation"]:
            file = folder / (name + ".csv")
            if not file.exists():
                continue
            with file.open() as f:
                rows = [r for r in csv.DictReader(f) if int(r["step"]) <= first]
            file.unlink()
            if rows:
                append(file, rows)
    elif (folder / "config.json").exists():
        raise FileExistsError(folder)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    start = time.perf_counter()

    def save(step):
        nonlocal best
        weights = dict(weights=net.state_dict(), kind=kind, version=VERSION, step=step)
        torch.save(weights, folder / f"{step}.pt")
        if step in (0, steps // 2, steps) or step % 500000 == 0:
            vals = []
            for mode in (0, 1):
                rows = matches(net, np.arange(360000, 360032), mode)
                vals.extend([dict(step=step, battle=mode, **r) for r in rows])
            append(folder / "validation.csv", vals)
            score = float(np.mean([r["score"] for r in vals]))
            if score > best:
                best = score
                torch.save(weights, folder / "best.pt")
        seconds = elapsed + time.perf_counter() - start
        torch.save(
            dict(
                **weights,
                config=config,
                optimizer=opt.state_dict(),
                rng=rng.bit_generator.state,
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                best=best,
                elapsed=seconds,
            ),
            folder / "resume.tmp",
        )
        (folder / "resume.tmp").replace(resume_file)
        print(kind, step, round(seconds, 1), "seconds", flush=True)

    if not first and not (resume and resume_file.exists()):
        save(0)
    for step in range(first + BATCH, steps + 1, BATCH):
        begin = time.perf_counter()
        data, scores, done = collect(net, env, h, rng, device)
        middle = time.perf_counter()
        frac = (step - BATCH) / steps
        opt.param_groups[0]["lr"] = LR * (1 - 0.85 * frac)
        stats = update(net, opt, data, 0.02 * (1 - 0.9 * frac), minibatch=2500)
        stats["tracking_mse"] = fit_tracker(net, opt, data[0], done)
        end = time.perf_counter()
        append(
            folder / "training.csv",
            [
                dict(
                    step=step,
                    episodes=len(scores),
                    reward=float(np.mean(scores)) if scores else None,
                    seconds=elapsed + end - start,
                    rollout_s=middle - begin,
                    update_s=end - middle,
                    **stats,
                )
            ],
        )
        if step in checkpoints(steps):
            save(step)
    return net


if __name__ == "__main__":
    torch.set_num_threads(1)
    for kind in KINDS:
        train("runs/tank-demo", kind, 100000, 469, "cpu", True)
