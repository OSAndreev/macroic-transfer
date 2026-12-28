"""Upstream in-context Ridge. Kept separate to avoid importing simulator dependencies."""

import torch

RIDGE_PENALTY = 0.0001
RIDGE_MIN_PAIRS = 3
RIDGE_MOVE_FLOOR = 1e-10
ORACLE_CLAMP = 10.0


def _in_context_ridge(states, prev_actions, actions, steps, lam=RIDGE_PENALTY):
    """At position t, ridge-regress a_tau - a_{tau-1} on s_tau - s_{tau-1} over tau < t and predict
    a_t = a_{t-1} + G_hat (s_t - s_{t-1}), clamped to ORACLE_CLAMP running RMS of past action changes;
    persistence until there are RIDGE_MIN_PAIRS pairs.

    states: [B, L, S]; prev_actions, actions: [B, L, A]; steps: [B, L] bool, usable positions."""
    s, pa, a = states.double(), prev_actions.double(), actions.double()
    x = torch.zeros_like(s)
    x[:, 1:] = s[:, 1:] - s[:, :-1]
    use = steps & torch.cat([torch.zeros_like(steps[:, :1]), steps[:, :-1]], 1)
    xm, ym = x * use.unsqueeze(-1), (a - pa) * use.unsqueeze(-1)
    exclusive = lambda z: torch.cat([torch.zeros_like(z[:, :1]), torch.cumsum(z, 1)[:, :-1]], 1)
    xtx = exclusive(xm.unsqueeze(-1) * xm.unsqueeze(-2))  # [B, L, S, S], pairs tau < t
    xty = exclusive(xm.unsqueeze(-1) * ym.unsqueeze(-2))  # [B, L, S, A]
    d = torch.sqrt(torch.diagonal(xtx, dim1=-2, dim2=-1))  # [B, L, S]
    moving = d > RIDGE_MOVE_FLOOR
    d = torch.where(moving, d, 1.0)
    gram = xtx / (d.unsqueeze(-1) * d.unsqueeze(-2)) + lam * torch.eye(s.shape[-1], dtype=s.dtype)
    coef = torch.linalg.solve(gram, xty / d.unsqueeze(-1))  # standardized G_hat, [B, L, S, A]
    step = torch.einsum("bls,blsa->bla", torch.where(moving, x / d, 0.0), coef)
    n_pairs = exclusive(use.double())  # [B, L]
    bound = ORACLE_CLAMP * torch.sqrt(exclusive(ym * ym) / n_pairs.clamp(min=1).unsqueeze(-1))
    step = torch.maximum(torch.minimum(step, bound), -bound)
    return (pa + torch.where((n_pairs >= RIDGE_MIN_PAIRS).unsqueeze(-1), step, 0.0)).float()
