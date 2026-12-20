"""Per-projectile danger estimates for the five unarmed movement options."""

from pathlib import Path

import torch
from torch import nn

from agon.policy import Policy
from .env import ACTIONS, VERSION

MOVES = (0, 1, 2, 8, 9)
RAYS = (0, 4, 6, 2)
VELOCITIES = ((0, 0), (3.6, 0), (-3.1, 0), (0, -3.3), (0, 3.3))
SAMPLES = 4_000_000


def examples(n, device):
    # Random orientations, ranges and impact offsets in the tank's frame.
    # Only the label generator sees velocity. All features are past positions.
    angle = torch.rand(n, 1, device=device) * 6.283185
    speed = 6 + torch.rand(n, 1, device=device) * 3
    velocity = torch.cat((angle.cos(), angle.sin()), 1) * speed
    cross = torch.cat((-angle.sin(), angle.cos()), 1)
    distance = (torch.rand(n, 1, device=device) * 2 - 1) * 60
    pos = cross * distance - velocity * (torch.rand(n, 1, device=device) * 19 - 4)
    lookback = torch.arange(-7, 1, device=device)[None, :, None]
    offsets = velocity[:, None, :] * lookback
    # Include recently reflected trajectories and short observations.
    cut = torch.randint(1, 13, (n, 1, 1), device=device)
    reflect = torch.randint(0, 2, (n, 1, 1), device=device)
    offsets = offsets - (lookback + cut).clamp(max=0) * velocity[:, None, :] * (
        1 + reflect
    )
    x = torch.cat((pos[:, None, :].expand(-1, 8, -1) / 80, offsets / 40), 2)
    return x, velocity / 10


def risks(pos, velocity):
    # Project each learned velocity against all five possible tank movements.
    delta = velocity[:, None, :] - pos.new_tensor(VELOCITIES)
    t = (
        -(delta * pos[:, None, :]).sum(2) / delta.square().sum(2).clamp(min=0.01)
    ).clamp(0, 10)
    miss = (pos[:, None, :] + delta * t[:, :, None]).norm(dim=2)
    return ((24 - miss) / 14).clamp(min=0)


class Evader(Policy):
    def __init__(self, kind):
        super().__init__(kind, 4, 2)

    def tracks(self, h):
        # Convert relative sightings to world coordinates before matching.
        # Associate by nearest position, without receiving any engine IDs.
        scale = h.new_tensor([360, 240])
        shells = h[:, :, 17:35].reshape(-1, 8, 6, 3)
        xy = (shells[:, :, :, :2] + h[:, :, None, :2]) * scale
        latest = xy[:, -1]
        now = latest - h[:, -1, None, :2] * scale
        dist = now.norm(dim=-1)
        batch, obj = torch.where((shells[:, -1, :, 2] > 0) & (dist < 145))
        point = latest[batch, obj]
        pos = [point]
        for j in range(6, -1, -1):
            candidates = xy[batch, j]
            d = (candidates - point[:, None, :]).square().sum(-1)
            d.masked_fill_(shells[batch, j, :, 2] == 0, 1e6)
            error, idx = d.min(-1)
            prev = xy[batch, j, idx]
            point = torch.where((error < 100)[:, None], prev, point)
            pos.append(point)
        offset = torch.stack(pos[::-1], 1) - latest[batch, obj, None, :]
        cs, sn = h[batch, -1, 2:4].unbind(1)
        rot = torch.stack((cs, -sn, sn, cs), 1).reshape(-1, 2, 2)
        x = torch.cat((now[batch, obj, None, :].expand(-1, 8, -1) / 80, offset / 40), 2)
        return (x.reshape(-1, 16, 2) @ rot).reshape(-1, 8, 4), batch

    def forward(self, h):
        x, batch = self.tracks(h)
        risk = h.new_zeros(len(h), 5)
        if len(batch):
            velocity = super().forward(x)[0] * 10
            danger = risks(x[:, -1, :2] * 80, velocity)
            risk.index_add_(0, batch, danger)
        # Use clearance rays and a mild preference for open space near midfield.
        free = h[:, -1, 9:17][:, RAYS] * 84
        cs, sn = h[:, -1, 2:4].unbind(1)
        rot = torch.stack((cs, sn, -sn, cs), 1).reshape(-1, 2, 2)
        center = h.new_tensor([156, 120])
        delta = h[:, -1, None, :2] * h.new_tensor([360, 240]) - center
        penalty = (delta + h.new_tensor(VELOCITIES) @ rot).norm(dim=2) - delta.norm(
            dim=2
        )
        score = -risk - 0.029 * penalty
        score[:, 1:] -= 0.060 + 0.13 * (1 - free / 35).clamp(min=0) + (free < 6) * 2.0
        logits = h.new_full((len(h), len(ACTIONS)), -1e4)
        logits[:, MOVES] = score * 12
        return logits, risk[:, 0]

    def aim(self, h, no_lead=False):
        return torch.atan2(h[:, -1, 3], h[:, -1, 2]), h[:, -1, 35:37] * 360

    @property
    def tracker(self):
        return self


def load_evader(root, kind, step):
    data = torch.load(
        Path(root) / kind / f"{step}.pt", weights_only=True, map_location="cpu"
    )
    if (data["kind"], data["step"], data["version"]) != (kind, step, VERSION):
        raise ValueError("Invalid survival checkpoint")
    net = Evader(kind)
    net.load_state_dict(data["weights"])
    return net.eval()


def train_evader(root, kind, device, seed=470, steps=SAMPLES):
    from .learn import checkpoints
    from agon.train import append

    torch.manual_seed(seed)
    folder = Path(root) / kind
    folder.mkdir(parents=True, exist_ok=False)
    net = Evader(kind).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.0015)

    def save(step):
        torch.save(
            dict(weights=net.state_dict(), step=step, kind=kind, version=VERSION),
            folder / f"{step}.pt",
        )

    save(0)
    for step in range(10000, steps + 1, 10000):
        opt.param_groups[0]["lr"] = 0.0015 * (1 - 0.93 * step / steps)
        x, y = examples(10000, device)
        for xx, yy in zip(x.split(1000), y.split(1000)):
            logits = Policy.forward(net, xx)[0]
            loss = nn.functional.mse_loss(logits, yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        append(
            folder / "training.csv",
            [
                dict(
                    step=step,
                    loss=loss.item(),
                    mae=(logits.detach() - yy).abs().mean().item(),
                )
            ],
        )
        if step in checkpoints(steps):
            save(step)
        if step % 500000 == 0:
            print(kind, step, loss.item(), flush=True)
    return net.eval()


def experiment(root, device):
    import json
    import shutil
    import time
    import numpy as np
    import matplotlib.pyplot as plt
    from .report import SOURCES, KINDS, matches, aggregate, write, read, digest
    from .learn import checkpoints

    torch.set_num_threads(1)
    root = Path(root)
    stats, episodes, timings = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for i, kind in enumerate(KINDS):
        start = time.perf_counter()
        train_evader(root, kind, device)
        timings.append(dict(kind=kind, seconds=round(time.perf_counter() - start, 2)))
        log = read(root / kind / "training.csv")
        axes[0].plot(
            [int(r["step"]) for r in log],
            [float(r["mae"]) * 10 for r in log],
            label=kind,
        )
        for step in [0, SAMPLES // 2, SAMPLES]:
            net = load_evader(root, kind, step)
            for hard in [0, 1]:
                for reset in [0, 1] if hard and step == SAMPLES else [0]:
                    group = dict(kind=kind, step=step, battle=0, hard=hard, reset=reset)
                    games = matches(
                        net, np.arange(410000, 410100), False, hard, forget=reset
                    )
                    row = dict(**group, **aggregate(games))
                    stats.append(row)
                    episodes.extend(dict(**group, **game) for game in games)
                    print(row, flush=True)
        axes[1].bar(
            np.arange(2) + 0.20 * (i - 1.5),
            [
                s["wins"]
                for s in stats
                if s["kind"] == kind and s["step"] == SAMPLES and not s["reset"]
            ],
            0.2,
            label=kind,
        )
    axes[0].set(
        xlabel="Training examples", ylabel="Velocity MAE (units/tick)", yscale="log"
    )
    axes[0].legend()
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["Standard", "Hard"],
        ylabel="Survived out of 100",
        ylim=(0, 120),
    )
    fig.suptitle("Tank Arena · Survival specialists")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(root / ("survival." + ext), dpi=180)
    for name, data in [
        ("summary", stats),
        ("episodes", episodes),
        ("timings", timings),
    ]:
        write(root / (name + ".csv"), data)
    for rel in (*SOURCES, "tank/survival.py"):
        dst = root / "source" / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(rel, dst)
    meta = dict(
        game=VERSION,
        task="survival",
        steps=SAMPLES,
        seed=470,
        checkpoints=checkpoints(SAMPLES),
        hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        torch=str(torch.__version__),
    )
    meta["files"] = {
        str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()
    }
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))
    shutil.make_archive(str(root), "zip", root)

