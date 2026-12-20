"""Batched ordered recall. All replies are conditionally independent given the presentation."""

import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .game import DELAYS, LENGTHS, VERSION, scenarios, score

KINDS = ("RNN", "LSTM", "Transformer", "MLP")
STEPS = 3_000_000
INTERVAL = 100_000


class Policy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        width = {"RNN": 96, "LSTM": 48, "Transformer": 40, "MLP": 96}[kind]
        self.query = nn.Parameter(torch.randn(16, width) * 0.5)
        self.hint = nn.Linear(4, width, bias=False)
        if kind != "MLP":
            self.symbol = nn.Embedding(4, 32)
            self.ordinal = nn.Parameter(torch.randn(16, 32))
        if kind == "Transformer":
            self.keys = nn.Linear(32, width)
            self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
            self.norm = nn.LayerNorm(width)
        elif kind != "MLP":
            self.core = getattr(nn, kind)(32, width, batch_first=True)
            with torch.no_grad():
                if kind == "RNN":
                    nn.init.eye_(self.core.weight_hh_l0)
                    self.core.weight_ih_l0.mul_(0.35)
                else:
                    self.core.bias_ih_l0[width : 2 * width].fill_(1.5)
        self.head = nn.Sequential(
            nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.actor = nn.Linear(64, 4)
        self.critic = nn.Linear(64, 1)

    def forward(self, flashes, pads, delay, hints, clear=False):
        # Each query contains only the current slot number. No future cue
        # or other query can enter its keys. All episodes start from zero.
        n, length = flashes.shape
        q = self.query[:length].expand(n, -1, -1)
        if self.kind == "MLP":
            z = q
        else:
            tokens = self.symbol(flashes) * self.ordinal[:length]
            if clear:
                tokens = torch.zeros_like(tokens)
            tokens = F.pad(tokens, (0, 0, 0, delay))
            if self.kind == "Transformer":
                x = self.keys(tokens)
                z = self.norm(q + self.attention(q, x, x, need_weights=False)[0])
            else:
                memory = self.core(tokens)[0][:, -1:]
                z = q * memory
        h = self.head(z + self.hint(hints))
        # The same symbol-to-location permutation applies to every backbone.
        logits = self.actor(h).gather(2, pads[:, None].expand(-1, length, -1))
        return logits, self.critic(h).squeeze(-1)


def inputs(codes, pads, visible, device):
    x = torch.as_tensor(codes, device=device, dtype=torch.long)
    p = torch.as_tensor(pads, device=device, dtype=torch.long)
    hints = F.one_hot(x, 4).float() * torch.as_tensor(visible, device=device).reshape(
        -1, 1, 1
    )
    return x, p, hints


@torch.no_grad()
def evaluate(net, seeds, length, delay, mode="memory", cases=None):
    codes, pads = cases if cases is not None else scenarios(seeds, length)
    x, p, hints = inputs(codes, pads, mode == "visible", next(net.parameters()).device)
    logits, values = net(x, p, delay, hints, mode == "cleared")
    choices = logits.argmax(-1).cpu().numpy()
    hits = np.take_along_axis(pads, choices, axis=1) == codes
    return hits, choices, logits.softmax(-1).cpu().numpy(), values.cpu().numpy()


def curriculum(rng, step, remaining):
    levels = 1 + sum(step >= s for s in (200000, 500000, 1050000, 1900000))
    # Reserve the end of each block for complete 3- and 5-slot codes.
    if remaining <= 5000:
        if remaining % 5 == 0:
            return 5, remaining // 5
        n = remaining // 3
        while (remaining - n * 3) % 5:
            n -= 1
        return 3, n
    length = int(rng.choice(LENGTHS[:levels]))
    return length, 2500 // length


def train(root, kind, seed, steps, device, resume=False):
    root = Path(root) / kind
    root.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Policy(kind).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    step, elapsed, episodes = 0, 0.0, 0
    log = root / "training.csv"
    if resume and (root / "resume.pt").exists():
        state = torch.load(root / "resume.pt", map_location=device, weights_only=True)
        assert (state["version"], state["kind"], state["seed"]) == (VERSION, kind, seed)
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"].cpu())
        step, elapsed, episodes = state["step"], state["elapsed"], state["episodes"]
        rows = log.read_text().splitlines() if log.exists() else []
        if rows:
            log.write_text(
                "\n".join(
                    [rows[0]] + [r for r in rows[1:] if int(r.split(",")[0]) <= step]
                )
                + "\n"
            )
    elif log.exists():
        raise FileExistsError(log)
    start = time.perf_counter()
    while True:
        if step % INTERVAL == 0 or step == steps:
            duration = elapsed + time.perf_counter() - start
            state = {
                "version": VERSION,
                "kind": kind,
                "seed": seed,
                "step": step,
                "weights": net.state_dict(),
                "elapsed": duration,
                "episodes": episodes,
            }
            torch.save(state, root / f"{step}.pt")
            torch.save(
                {
                    **state,
                    "optimizer": opt.state_dict(),
                    "rng": rng.bit_generator.state,
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
                },
                root / "tmp.pt",
            )
            (root / "tmp.pt").replace(root / "resume.pt")
            if step:
                print(kind, step, round(duration, 1), flush=True)
            if step == steps:
                return net
        remaining = min(INTERVAL - step % INTERVAL, steps - step)
        length, n = curriculum(rng, step, remaining)
        delay = int(rng.choice(DELAYS[:3], p=[0.45, 0.35, 0.20]))
        codes = rng.integers(4, size=(n, length))
        pads = rng.random((n, 4)).argsort(1)
        visible = rng.random(n) < 0.12
        x, p, hints = inputs(codes, pads, visible, device)
        with torch.no_grad():
            logits, old_v = net(x, p, delay, hints)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            old_log = dist.log_prob(a)
            hits = np.take_along_axis(pads, a.cpu().numpy(), axis=1) == codes
            rewards = torch.as_tensor(score(hits), dtype=torch.float32, device=device)
            adv = torch.zeros_like(rewards)
            gae = 0.0
            for j in reversed(range(length)):
                v = old_v[:, j + 1] if j + 1 < length else 0.0
                gae = rewards[:, j] + 0.99 * v - old_v[:, j] + 0.99 * 0.95 * gae
                adv[:, j] = gae
            target = old_v + adv
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(4):
            logits, value = net(x, p, delay, hints)
            dist = torch.distributions.Categorical(logits=logits)
            ratio = (dist.log_prob(a) - old_log).exp()
            actor = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            critic = (value - target).square().mean()
            entropy = dist.entropy().mean()
            loss = actor + 0.15 * critic - 0.02 * entropy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(
                net.parameters(), 0.5, error_if_nonfinite=True
            )
            opt.step()
        episodes += n
        step += n * length
        with log.open("a", newline="") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(
                    [
                        "step",
                        "length",
                        "delay",
                        "episodes",
                        "accuracy",
                        "success",
                        "return",
                        "policy_loss",
                        "value_loss",
                        "entropy",
                        "gradient_norm",
                    ]
                )
            w.writerow(
                [
                    step,
                    length,
                    delay,
                    episodes,
                    hits.mean(),
                    hits.all(1).mean(),
                    float(rewards.sum(1).mean()),
                    float(actor.detach()),
                    float(critic.detach()),
                    float(entropy.detach()),
                    float(grad),
                ]
            )


def load(root, kind, step):
    state = torch.load(
        Path(root) / kind / f"{step}.pt", map_location="cpu", weights_only=True
    )
    if (state["version"], state["kind"], state["step"]) != (VERSION, kind, step):
        raise ValueError("Incompatible vault checkpoint")
    model = Policy(kind)
    model.load_state_dict(state["weights"])
    return model.eval()


def replay(net, seed, length, delay, mode):
    hits, choices, probs, values = evaluate(net, [seed], length, delay, mode)
    return {
        "decisions": [
            {"action": int(a), "probs": p.tolist(), "value": float(v)}
            for a, p, v in zip(choices[0], probs[0], values[0], strict=True)
        ],
        "hits": hits[0].tolist(),
        "rewards": score(hits[0]).tolist(),
    }

