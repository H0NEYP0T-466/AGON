"""Every decision uses the same bounded history. No hidden state crosses a reset."""

import torch
from torch import nn

from .velocity import ACTIONS, OBS

KINDS = ("RNN", "LSTM", "Transformer", "MLP")
WINDOW = 8
WIDTH = dict(RNN=112, LSTM=48, Transformer=40, MLP=128)


class Policy(nn.Module):
    def __init__(self, kind, obs=OBS, actions=len(ACTIONS)):
        super().__init__()
        self.kind = kind
        d = WIDTH[kind]
        self.embed = nn.Sequential(nn.Linear(obs, 32), nn.Tanh())
        if kind == "Transformer":
            self.project = nn.Linear(32, d)
            self.pos = nn.Parameter(torch.randn(1, WINDOW, d) * 0.03)
            self.attn = nn.MultiheadAttention(d, 4, dropout=0, batch_first=True)
            self.norm = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        elif kind == "MLP":
            self.core = nn.Sequential(
                nn.Linear(32, 96), nn.Tanh(), nn.Linear(96, d), nn.Tanh()
            )
        else:
            self.core = getattr(nn, kind)(32, d, batch_first=True)
        self.features = nn.Sequential(nn.Linear(d, 48), nn.Tanh())
        self.actor = nn.Linear(48, actions)
        self.critic = nn.Linear(48, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.05)
        nn.init.zeros_(self.actor.bias)

    def forward(self, h):
        if self.kind == "MLP":
            z = self.core(self.embed(h[:, -1]))
        elif self.kind == "Transformer":
            x = self.project(self.embed(h)) + self.pos
            # Last query only: keys/values are all observed, no future tokens exist.
            z = self.norm(
                x[:, -1] + self.attn(x[:, -1:], x, x, need_weights=False)[0][:, 0]
            )
            z = z + self.ff(z)
        else:
            z = self.core(self.embed(h))[0][:, -1]
        z = self.features(z)
        return self.actor(z), self.critic(z).squeeze(-1)


def history(obs):
    return obs[:, None, :].repeat(WINDOW, axis=1)


def advance(h, obs):
    h[:, :-1] = h[:, 1:].copy()
    h[:, -1] = obs

