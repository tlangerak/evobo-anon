"""Bradley-Terry utility estimation from pairwise comparison history.

For each round we have one winner and zero or more losers. The BT model
assigns a latent utility score s_i to every design such that:

    P(i beats j) = exp(s_i) / (exp(s_i) + exp(s_j))

We maximize the log-likelihood over all accumulated rounds using L-BFGS,
then return the estimated scores as the GP observation targets.

One design's score is fixed to 0 to remove the translation invariance
(we pin the first observation seen).
"""
from __future__ import annotations

import warnings
import torch
from torch import Tensor


def fit_bradley_terry(
    comparisons: list[tuple[int, list[int]]],
    n_items: int,
    max_iter: int = 200,
    n_restarts: int = 3,
    reg: float = 1e-3,
) -> Tensor:
    """Estimate BT utility scores for all items.

    Parameters
    ----------
    comparisons:
        List of (winner_idx, [loser_idx, ...]) tuples. Items are identified
        by integer index into the observation list.
    n_items:
        Total number of items (= number of observations).
    max_iter:
        L-BFGS iterations per restart.
    n_restarts:
        Number of random restarts (first restart always starts from zeros).
    reg:
        L2 regularisation on scores (keeps the optimisation well-conditioned
        when some items appear in only one round).

    Returns
    -------
    scores : Tensor, shape (n_items,)
        Estimated latent utility scores. Items that never appeared in any
        comparison receive score 0.
    """
    if not comparisons:
        return torch.zeros(n_items, dtype=torch.float64)

    # Collect which items actually appear
    active: set[int] = set()
    for winner, losers in comparisons:
        active.add(winner)
        active.update(losers)

    if len(active) < 2:
        scores = torch.zeros(n_items, dtype=torch.float64)
        for idx in active:
            scores[idx] = 1.0
        return scores

    # Map active items to contiguous indices for the optimisation
    active_list = sorted(active)
    local_idx = {g: l for l, g in enumerate(active_list)}
    m = len(active_list)

    def neg_log_likelihood(s: Tensor) -> Tensor:
        """Negative BT log-likelihood + L2 regularisation."""
        loss = torch.zeros(1, dtype=torch.float64)
        for winner, losers in comparisons:
            if winner not in local_idx:
                continue
            w = local_idx[winner]
            valid_losers = [local_idx[l] for l in losers if l in local_idx]
            if not valid_losers:
                continue
            # For each loser: log P(winner beats loser) = s_w - log(exp(s_w) + exp(s_l))
            for l in valid_losers:
                diff = s[w] - s[l]
                loss = loss - diff + torch.log1p(torch.exp(diff))
        loss = loss + reg * (s * s).sum()
        return loss

    best_loss = float("inf")
    best_s = torch.zeros(m, dtype=torch.float64)

    for restart in range(n_restarts):
        if restart == 0:
            s_init = torch.zeros(m, dtype=torch.float64)
        else:
            s_init = torch.randn(m, dtype=torch.float64) * 0.5

        s = s_init.clone().requires_grad_(True)
        opt = torch.optim.LBFGS(
            [s],
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-7,
            tolerance_change=1e-10,
        )

        def closure(s=s):
            opt.zero_grad()
            loss = neg_log_likelihood(s)
            loss.backward()
            return loss

        try:
            opt.step(closure)
            with torch.no_grad():
                final_loss = neg_log_likelihood(s).item()
        except RuntimeError as e:
            warnings.warn(f"BT fitting restart {restart} failed: {e}", RuntimeWarning)
            continue

        if final_loss < best_loss:
            best_loss = final_loss
            best_s = s.detach().clone()

    # Map back to full item array; unobserved items get score 0
    scores = torch.zeros(n_items, dtype=torch.float64)
    for global_i, local_i in local_idx.items():
        scores[global_i] = best_s[local_i]

    # Centre scores around 0 (remove mean over active items only)
    scores[active_list] -= scores[active_list].mean()

    return scores
