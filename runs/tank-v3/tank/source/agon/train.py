"""On-policy clipped PPO. Works on CPU or CUDA, no simulator dependency beyond NumPy."""

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .policy import WIDTH, WINDOW, Policy, advance, history
from .velocity import ACTIONS, FEATURES, LIMIT, VERSION, Velocity

N_ENV = 200
HORIZON = 50
BATCH = N_ENV * HORIZON
GAMMA = 0.99
LAMBDA = 0.95
EPOCHS = 4
LR = 0.00065
CLIP = 0.2


def append(path, rows):
    first = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if first:
            writer.writeheader()
        writer.writerows(rows)


def device_of(net):
    return next(net.parameters()).device


@torch.no_grad()
def evaluate(net, seeds, hard=False, record=False, laps=1):
    env = Velocity(len(seeds), hard, laps)
    obs, _ = env.reset(seeds)
    h = history(obs)
    alive = np.ones(len(seeds), bool)
    result = []
    frames = [env.frame()] if record else []
    decisions = []
    for tick in range(1, LIMIT * laps + 1):
        logits, values = net(torch.from_numpy(h).to(device_of(net)))
        a = logits.argmax(-1).cpu().numpy()
        if record:
            decisions.append(
                dict(
                    action=int(a[0]),
                    probs=logits[0].softmax(0).cpu().tolist(),
                    value=float(values[0]),
                    obs=obs[0].tolist(),
                )
            )
        obs, _, term, trunc, info = env.step(a)
        advance(h, obs)
        if record:
            frames.append(env.frame())
        for j in np.flatnonzero(alive & (term | trunc)):
            result.append(
                dict(
                    seed=int(seeds[j]),
                    hard=int(hard),
                    steps=tick,
                    score=float(env.score[j]),
                    progress=float(env.progress[j]),
                    gates=int(env.gates[j]),
                    lap=int(info["lap"][j]),
                    crash=int(info["crash"][j]),
                    timeout=int(trunc[j]),
                )
            )
            alive[j] = False
        if not alive.any():
            break
    if record:
        return dict(
            track=env.geometry(), frames=frames, decisions=decisions, result=result[0]
        )
    return result


def advantages(reward, done, value, last):
    # Timeouts have a one-time bootstrap already folded into reward.
    adv = torch.empty_like(reward)
    carry = 0
    for i in reversed(range(len(reward))):
        cont = (~done[i]).float()
        carry = (
            reward[i] + GAMMA * cont * last - value[i] + GAMMA * LAMBDA * cont * carry
        )
        adv[i] = carry
        last = value[i]
    return adv


@torch.no_grad()
def rollout(net, env, h, rng):
    device = device_of(net)
    seq = []
    actions = []
    probs = []
    vals = []
    rewards = []
    ends = []
    outcomes = []
    sim_time = 0
    for _ in range(HORIZON):
        x = torch.from_numpy(h.copy()).to(device)
        logits, v = net(x)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        actions.append(a)
        probs.append(dist.log_prob(a))
        vals.append(v)
        seq.append(x)
        act = a.cpu().numpy()
        start = time.perf_counter()
        obs, r, term, trunc, info = env.step(act)
        advance(h, obs)
        if trunc.any():
            r[trunc] += (
                GAMMA * net(torch.from_numpy(h[trunc]).to(device))[1].cpu().numpy()
            )
        done = term | trunc
        ids = np.flatnonzero(done)
        if len(ids):
            outcomes.append(
                np.stack(
                    [
                        env.score[ids],
                        env.progress[ids],
                        info["lap"][ids],
                        info["crash"][ids],
                    ],
                    1,
                )
            )
            env.reset_at(ids, rng.integers(1000, 350000, len(ids)))
            h[ids] = history(env.observe()[ids])
        rewards.append(r)
        ends.append(done)
        sim_time += time.perf_counter() - start
    last = net(torch.from_numpy(h).to(device))[1]
    value = torch.stack(vals)
    adv = advantages(
        torch.tensor(np.stack(rewards), device=device),
        torch.tensor(np.stack(ends), device=device),
        value,
        last,
    )
    targets = (adv + value).flatten()
    norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    data = (
        torch.cat(seq),
        torch.cat(actions),
        torch.cat(probs),
        norm.flatten(),
        targets,
    )
    return data, np.concatenate(outcomes) if outcomes else np.empty((0, 4)), sim_time


def update(net, opt, data, entropy_weight, minibatch=1000):
    logs = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(data[1]), device=device_of(net)).split(minibatch):
            h, actions, old, adv, target = [a[idx] for a in data]
            logits, v = net(h)
            dist = torch.distributions.Categorical(logits=logits)
            change = dist.log_prob(actions) - old
            ratio = change.exp()
            policy = -torch.minimum(
                ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv
            ).mean()
            vf = 0.5 * (v - target).square().mean()
            entropy = dist.entropy().mean()
            loss = policy + 0.5 * vf - entropy_weight * entropy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            logs.append(
                torch.stack(
                    [
                        loss.detach(),
                        policy.detach(),
                        vf.detach(),
                        entropy.detach(),
                        grad,
                        ((ratio.detach() - 1) - change.detach()).mean(),
                        ((ratio.detach() - 1).abs() > CLIP).float().mean(),
                    ]
                )
            )
    means = torch.stack(logs).mean(0).cpu().numpy()
    if not np.isfinite(means).all():
        raise FloatingPointError(means)
    return dict(
        zip(
            (
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "gradient_norm",
                "approx_kl",
                "clip_fraction",
            ),
            means.tolist(),
        )
    )


def train(root, kind, steps=2000000, seed=466, device="cpu", resume=False):
    assert steps > 0 and steps % (2 * BATCH) == 0
    folder = Path(root) / kind
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Policy(kind).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5)
    cfg = dict(
        game=VERSION,
        kind=kind,
        seed=seed,
        steps=steps,
        window=WINDOW,
        width=WIDTH[kind],
        parameters=sum(p.numel() for p in net.parameters()),
        features=FEATURES,
        actions=ACTIONS,
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        device=str(device),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        batch=BATCH,
        environments=N_ENV,
        horizon=HORIZON,
        epochs=EPOCHS,
        minibatch=1000,
        gamma=GAMMA,
        gae_lambda=LAMBDA,
        clip=CLIP,
        learning_rate=LR,
        normalization="fixed scales, see velocity.py",
        train_seeds=[1000, 349999],
        validation=[360000, 360031],
        test=[410000, 410099],
    )
    start_step = 0
    elapsed = 0.0
    best = -float("inf")
    if resume:
        # Resume at an update boundary with fresh episodes. Never mix stale PPO rollouts.
        state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
        for key in ["steps", "kind", "seed", "game", "window"]:
            if cfg[key] != state["config"][key]:
                raise ValueError(key)
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        start_step = state["step"]
        elapsed = state["seconds"]
        best = state["best"]
        for name in ("training", "validation"):
            file = folder / (name + ".csv")
            if not file.exists():
                continue
            with file.open() as f:
                rows = [
                    row for row in csv.DictReader(f) if int(row["step"]) <= start_step
                ]
            file.unlink()
            if rows:
                append(file, rows)
    elif (folder / "config.json").exists():
        raise FileExistsError(folder)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    env = Velocity(N_ENV)
    h = history(env.reset(rng.integers(1000, 350000, N_ENV))[0])
    start = time.perf_counter()

    def save(step):
        nonlocal best
        weights = dict(config=cfg, step=step, weights=net.state_dict())
        torch.save(weights, folder / f"{step}.pt")
        rows = evaluate(net, np.arange(360000, 360032))
        append(folder / "validation.csv", [dict(step=step, **row) for row in rows])
        score = float(np.mean([r["score"] for r in rows]))
        laps = np.mean([r["lap"] for r in rows])
        if score > best:
            best = score
            torch.save(weights, folder / "best.pt")
        seconds = elapsed + time.perf_counter() - start
        torch.save(
            dict(
                **weights,
                optimizer=opt.state_dict(),
                torch_rng=torch.get_rng_state(),
                numpy_rng=rng.bit_generator.state,
                cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                seconds=seconds,
                best=best,
            ),
            folder / "resume.tmp",
        )
        (folder / "resume.tmp").replace(folder / "resume.pt")
        print(
            f"{kind} {step:,}/{steps:,} val reward {score:.2f} laps {laps:.1%} wall {seconds:.1f}s",
            flush=True,
        )

    if not resume:
        save(0)
    for step in range(start_step + BATCH, steps + 1, BATCH):
        s = time.perf_counter()
        data, events, sim = rollout(net, env, h, rng)
        mid = time.perf_counter()
        frac = (step - BATCH) / steps
        opt.param_groups[0]["lr"] = LR * (1 - 0.85 * frac)
        stats = update(net, opt, data, 0.015 * (1 - 0.9 * frac))
        end = time.perf_counter()
        metrics = events.mean(0).tolist() if len(events) else [None] * 4
        append(
            folder / "training.csv",
            [
                dict(
                    step=step,
                    seconds=elapsed + end - start,
                    episodes=len(events),
                    reward=metrics[0],
                    progress=metrics[1],
                    lap_rate=metrics[2],
                    crash_rate=metrics[3],
                    simulation_s=sim,
                    rollout_s=mid - s,
                    update_s=end - mid,
                    steps_per_second=BATCH / (end - s),
                    lr=opt.param_groups[0]["lr"],
                    **stats,
                )
            ],
        )
        # Keep every early PPO update, before lap completion saturates.
        if step <= 100000 or step % 100000 == 0 or step in (steps // 2, steps):
            save(step)
    return net

