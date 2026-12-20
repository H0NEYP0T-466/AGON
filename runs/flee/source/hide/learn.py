"""Same eight-observation windows, clipped PPO and budget for each seeker."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from agon.policy import Policy, advance, history
from agon.train import BATCH, LR, advantages, append, update

from .game import (
    ACTIONS,
    HIDER_OBS,
    HIDER_VERSION,
    HIDERS,
    LIMIT,
    OBS,
    SEEKERS,
    VERSION,
    Rooms,
)

N = 500
HORIZON = BATCH // N
STEPS = 5_000_000
SEED = 471


class Player(Policy):
    """The four cardinal readings identify walls directly beside the seeker."""

    def forward(self, h):
        logits, value = super().forward(h)
        blocked = h[:, -1, 8:16:2] == 0
        move = logits[:, :4].masked_fill(blocked, -1e8)
        return torch.cat((move, logits[:, 4:]), 1), value


def checkpoints(steps):
    return sorted(
        {
            0,
            steps,
            steps // 2,
            *range(BATCH, min(steps, 100000) + 1, BATCH),
            *range(100000, steps + 1, 100000),
        }
    )


def load(root, kind, step, hiding=False):
    d = torch.load(
        Path(root) / kind / f"{step}.pt", map_location="cpu", weights_only=True
    )
    if (d["kind"], d["step"], d["version"]) != (
        kind,
        step,
        HIDER_VERSION if hiding else VERSION,
    ):
        raise ValueError("Wrong role or checkpoint")
    net = Player(kind, HIDER_OBS if hiding else OBS, len(ACTIONS))
    net.load_state_dict(d["weights"])
    return net.eval()


@torch.no_grad()
def evaluate(
    net,
    seeds,
    delay=2,
    mode=-1,
    forget=False,
    record=False,
    hiding=False,
    opponent=None,
):
    env = Rooms(len(seeds), mode, delay, hiding)
    h = history(env.reset(seeds)[0])
    if opponent is not None:
        other_history = history(env.observe(seeker=True))
    rng = np.random.default_rng(450)
    if record:
        assert len(seeds) == 1
        prep = [env.frame(i) for i in range(3)]
        frames = [env.frame()]
        decisions = []
    for _ in range(LIMIT):
        if isinstance(net, str):
            a = (
                rng.integers(len(ACTIONS), size=len(seeds))
                if net == "Random"
                else np.full(len(seeds), 6)
            )
        else:
            x = torch.from_numpy(h).to(next(net.parameters()).device)
            if forget:
                x = x[:, -1:].expand_as(x)
            logits, value = net(x)
            a = logits.argmax(1).cpu().numpy()
            if record:
                decisions.append(
                    {
                        "action": int(a[0]),
                        "value": float(value[0]),
                        "obs": h[0, -1].tolist(),
                        "probs": logits[0].softmax(0).tolist(),
                    }
                )
        other = None
        if opponent is not None:
            other = opponent(torch.from_numpy(other_history))[0].argmax(1).numpy()
            if record:
                decisions[-1]["opponentAction"] = int(other[0])
        obs, _, done, _, _ = env.step(a, other)
        if opponent is not None:
            advance(other_history, env.observe(seeker=True))
        advance(h, obs)
        if record:
            frames.append(env.frame())
        if done.all():
            break
    rows = []
    for seed, s, reward in zip(seeds, env.stats().tolist(), env.score):
        outcome, ticks, op, gap, lost, returns, total, longest = s[:8]
        rows.append(
            {
                "seed": int(seed),
                "delay": gap,
                "opponent": opponent.kind
                if opponent
                else (SEEKERS if hiding else HIDERS)[op],
                **({"escaped": int(outcome == 2), "exposed": s[8]} if hiding else {}),
                "caught": int(outcome == 1),
                "ticks": ticks,
                "lost": lost,
                "returns": returns,
                "total_gap": total,
                "longest": longest,
                "reward": round(float(reward), 5),
            }
        )
    if record:
        return {
            "prep": prep,
            "frames": frames,
            "decisions": decisions,
            "result": rows[0],
        }
    return rows


@torch.no_grad()
def collect(net, env, h, rng, device):
    seq, actions, logs, values, rewards, ends, scores, wins = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for _ in range(HORIZON):
        x = torch.from_numpy(h.copy()).to(device)
        logits, v = net(x)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        seq.append(x)
        actions.append(a)
        logs.append(dist.log_prob(a))
        values.append(v)
        obs, r, done, _, info = env.step(a.cpu().numpy())
        rewards.append(r)
        ends.append(done)
        advance(h, obs)
        ids = np.flatnonzero(done)
        if len(ids):
            scores.extend(env.score[ids])
            wins.extend(info["outcome"][ids] == (2 if env.hiding else 1))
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
        wins,
    )


def train(root, kind, device="cpu", steps=STEPS, seed=SEED, resume=False, hiding=False):
    version = HIDER_VERSION if hiding else VERSION
    success = "escape" if hiding else "capture"
    if steps <= 0 or steps % (2 * BATCH):
        raise ValueError("Use a multiple of 20000")
    folder = Path(root) / kind
    folder.mkdir(parents=True, exist_ok=resume)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Player(kind, HIDER_OBS if hiding else OBS, len(ACTIONS)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5)
    env = Rooms(N, -1, -1, hiding, practice=hiding)
    h = history(env.reset(rng.integers(1000, 350000, N))[0])
    config = {
        "version": version,
        "kind": kind,
        "seed": seed,
        "role": "hider" if hiding else "seeker",
        "steps": steps,
        "obs": HIDER_OBS if hiding else OBS,
        "actions": ACTIONS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "device": device,
        "history": 8,
        **({"practice_starts": True, "initial_entropy": 0.045} if hiding else {}),
        "envs": N,
        "horizon": HORIZON,
        "lr": LR,
        "minibatch": 2500,
        "epochs": 4,
        "clip": 0.2,
        "gamma": 0.99,
        "gae": 0.95,
    }
    first = elapsed = 0
    best = -1
    resume_file = folder / "resume.pt"
    if resume and resume_file.exists():
        data = torch.load(resume_file, map_location="cpu", weights_only=True)
        if data["config"] != config:
            raise ValueError("Incompatible run")
        net.load_state_dict(data["weights"])
        opt.load_state_dict(data["optimizer"])
        rng.bit_generator.state = data["rng"]
        torch.set_rng_state(data["torch"])
        if device == "cuda":
            torch.cuda.set_rng_state(data["cuda"])
        first, elapsed, best = data["step"], data["elapsed"], data["best"]
        env.world[:] = data["world"].numpy()
        env.score[:] = data["score"].numpy()
        h = data["h"].numpy()
        for name in ("training", "validation"):
            file = folder / f"{name}.csv"
            if file.exists():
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
        weights = {
            "weights": net.state_dict(),
            "version": version,
            "kind": kind,
            "step": step,
        }
        torch.save(weights, folder / f"{step}.pt")
        if step in (0, steps // 2, steps) or step % 500000 == 0:
            vals = []
            for delay in (2, 10):
                rows = evaluate(net, np.arange(360000, 360064), delay, hiding=hiding)
                vals.append(
                    {
                        "step": step,
                        "delay": delay,
                        success: float(
                            np.mean(
                                [r["escaped" if hiding else "caught"] for r in rows]
                            )
                        ),
                        "ticks": float(np.mean([r["ticks"] for r in rows])),
                    }
                )
            append(folder / "validation.csv", vals)
            avg = sum(r[success] for r in vals) / 2
            if avg > best:
                best = avg
                torch.save(weights, folder / "best.pt")
            print(kind, step, vals, flush=True)
        torch.save(
            dict(
                **weights,
                optimizer=opt.state_dict(),
                config=config,
                best=best,
                rng=rng.bit_generator.state,
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                world=torch.from_numpy(env.world),
                score=torch.from_numpy(env.score),
                h=torch.from_numpy(h),
                elapsed=elapsed + time.perf_counter() - start,
            ),
            folder / "resume.tmp",
        )
        (folder / "resume.tmp").replace(resume_file)

    if not resume_file.exists():
        save(0)
    for step in range(first + BATCH, steps + 1, BATCH):
        begin = time.perf_counter()
        batch, scores, wins = collect(net, env, h, rng, device)
        middle = time.perf_counter()
        frac = (step - BATCH) / steps
        opt.param_groups[0]["lr"] = LR * (1 - 0.85 * frac)
        logs = update(
            net,
            opt,
            batch,
            (0.045 if hiding else 0.02) * (1 - 0.9 * frac),
            minibatch=2500,
        )
        end = time.perf_counter()
        append(
            folder / "training.csv",
            [
                dict(
                    step=step,
                    seconds=elapsed + end - start,
                    rollout_s=middle - begin,
                    update_s=end - middle,
                    episodes=len(scores),
                    reward=float(np.mean(scores)) if scores else None,
                    **{success: float(np.mean(wins)) if wins else None},
                    **logs,
                )
            ],
        )
        if step in checkpoints(steps):
            save(step)
    return net

