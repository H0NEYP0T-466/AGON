"""Estimate a lead from the last eight observed target positions.

The training label is the opponent's subsequent eight-tick displacement.
Only complete, same-episode windows contribute. Inference needs no labels.
"""

import torch
from torch import nn


class Tracker(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "Transformer":
            self.embed = nn.Linear(4, 16)
            self.pos = nn.Parameter(torch.randn(1, 8, 16) * 0.1)
            self.attn = nn.MultiheadAttention(16, 2, batch_first=True)
        elif kind == "MLP":
            self.core = nn.Sequential(nn.Linear(4, 16), nn.Tanh())
        else:
            self.core = getattr(nn, kind)(4, 16, batch_first=True)
        self.output = nn.Linear(16, 2)
        nn.init.normal_(self.output.weight, std=0.015)
        nn.init.zeros_(self.output.bias)

    def forward(self, h):
        # Positions in units of 360 on both axes, in the player's coordinates.
        positions = h[:, :, 35:37]
        relative = (positions - positions[:, -1:]) * 20
        x = torch.cat((relative, positions - 0.5), dim=-1)
        if self.kind == "Transformer":
            x = self.embed(x) + self.pos
            z = self.attn(x[:, -1:], x, x, need_weights=False)[0][:, 0]
        elif self.kind == "MLP":
            z = self.core(x[:, -1])
        else:
            z = self.core(x)[0][:, -1]
        return self.output(z).tanh()

    @torch.no_grad()
    def aim(self, h, no_lead=False):
        # A turret servo points at the forecast, limited by mechanical slew.
        # A shell keeps its launch direction after leaving the muzzle.
        t = h[:, -1]
        enemy = t[:, 35:37] * 360
        own = torch.stack((t[:, 0] * 360, t[:, 1] * 240), 1)
        velocity = self(h) * 3.6 if not no_lead else torch.zeros_like(enemy)
        travel = (t[:, 8] * 433 / (t[:, 37] * 10)).clamp(1, 18)
        point = enemy + velocity * travel[:, None]
        delta = point - own
        return torch.atan2(delta[:, 1], delta[:, 0]), point


def fit_tracker(net, opt, seq, done):
    steps, n = done.shape
    hist = seq.reshape(steps, n, *seq.shape[1:])
    valid = ~done.unfold(0, 8, 1)[:-1].any(dim=2)
    source = hist[:-8][valid]
    target = (hist[8:, :, -1, 35:37] - hist[:-8, :, -1, 35:37])[valid] * (
        360 / (8 * 3.6)
    )
    if len(source) == 0:
        return 0.0
    losses = []
    for batch in torch.randperm(len(source), device=seq.device).split(1500):
        loss = (net.tracker(source[batch]) - target[batch]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.tracker.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
    return float(torch.stack(losses).mean())

