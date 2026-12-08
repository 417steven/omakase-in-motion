"""Group E: a small residual policy on top of the frozen D policy (2026-12-08).

The D Diffusion Policy (learned from the Oracle teacher) still decides the whole motion; the
residual adds a bounded correction to its 9-dim action, learned with PPO in rl_residual_D.py:

    xyz  (both the tracker-relative and the absolute target, only one is used)  +- 3 mm
    gripper command                                                               +- 3 units (~1.5 mm)

Input: the low-dim observation the student already has (FragileObs state, pad force estimate)
plus D's own action. No images, so the network is tiny and runs on CPU in every worker.
Shared by rl_residual_D.py (training) and eval_policy_fragile.py --residual (testing).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

LIM = np.array([0.003, 0.003, 0.003, 3.0], np.float32)     # m, m, m, gripper units
HOLD = 3                                                    # control steps per residual decision


def features(st, a_pol, force_est):
    """policy input: FragileObs state + D's 9-dim action + pad force estimate (N)"""
    return np.concatenate([np.asarray(st, np.float32), np.asarray(a_pol, np.float32),
                           np.array([force_est], np.float32)])


def apply(a_pol, u):
    """D action (9) + residual u (4, in [-1, 1] after clipping) -> corrected 9-dim action"""
    d = LIM * np.clip(np.asarray(u, np.float32), -1.0, 1.0)
    a = np.asarray(a_pol, np.float32).copy()
    a[0:3] += d[:3]
    a[3:6] += d[:3]
    a[7] += d[3]
    return a, d


def _mlp(n_in, n_out, hid):
    return nn.Sequential(nn.Linear(n_in, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, n_out))


class Residual(nn.Module):
    """Gaussian actor (mean starts at exactly 0 = plain D) + critic, with fixed input normalisation
    (mean / std buffers, updated by the learner between iterations)."""

    def __init__(self, n_in, hid=128, log_std=-1.0):
        super().__init__()
        self.pi = _mlp(n_in, len(LIM), hid)
        self.v = _mlp(n_in, 1, hid)
        nn.init.zeros_(self.pi[-1].weight)
        nn.init.zeros_(self.pi[-1].bias)
        self.log_std = nn.Parameter(torch.full((len(LIM),), float(log_std)))
        self.register_buffer("mu_x", torch.zeros(n_in))
        self.register_buffer("sd_x", torch.ones(n_in))

    def _n(self, x):
        return torch.clamp((x - self.mu_x) / self.sd_x, -10, 10)

    def forward(self, x):
        z = self._n(x)
        return self.pi(z), self.v(z).squeeze(-1)

    def dist(self, x):
        mu, v = self(x)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu)), v

    @torch.no_grad()
    def act(self, x, rng=None, deterministic=False):
        """numpy in / out for the rollout workers: (u, logp, value)"""
        xt = torch.as_tensor(x, dtype=torch.float32)[None]
        d, v = self.dist(xt)
        if deterministic:
            u = d.mean
        else:
            eps = torch.as_tensor(rng.standard_normal(len(LIM)), dtype=torch.float32)[None]
            u = d.mean + d.stddev * eps
        return u[0].numpy(), float(d.log_prob(u).sum(-1)), float(v[0])


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = Residual(ck["n_in"], ck.get("hid", 128))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net
