"""Core DiffusionNFT utilities for conditional audio flow models.

This module is intentionally independent from :mod:`restor.trainer`.  It
implements the modality-agnostic pieces of Algorithm 1 from DiffusionNFT and
keeps the repository's existing CFM time orientation (noise at t=0, data at
t=1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


@dataclass(frozen=True)
class OptimalityBatch:
    raw: torch.Tensor
    centered: torch.Tensor
    normalized: torch.Tensor
    probability: torch.Tensor
    global_std: torch.Tensor
    clipped_fraction: torch.Tensor
    zero_variance_fraction: torch.Tensor


def paired_standardized_gain(deltas: np.ndarray) -> float:
    """Mean paired improvement in units of its sample standard deviation."""
    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("paired deltas must be a finite vector with at least two values")
    return float(values.mean() / max(values.std(ddof=1), 1e-12))


def target_gain_reached(gain: float, target: float) -> bool:
    """Inclusive target boundary used by target-gain DiffusionNFT runs."""
    return bool(np.isfinite(gain) and np.isfinite(target) and gain >= target)


def validate_group_counts(group_ids: torch.Tensor, expected_count: int) -> None:
    """Require every rollout condition to contribute exactly ``expected_count`` items."""
    if group_ids.ndim != 1 or group_ids.numel() == 0:
        raise ValueError("group_ids must be a non-empty rank-one tensor")
    if expected_count <= 0:
        raise ValueError("expected_count must be positive")
    _, counts = torch.unique(group_ids, return_counts=True)
    if not torch.all(counts == expected_count):
        raise ValueError(
            f"each reward group must contain {expected_count} candidates; "
            f"observed counts={counts.tolist()}"
        )


def optimality_probabilities(
    raw_rewards: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    eps: float = 1.0e-4,
) -> OptimalityBatch:
    """Apply the group-centering/global-std transform from Algorithm 1.

    ``group_ids`` identifies candidates generated from the same restoration
    condition.  Every group is centered independently, while ``Z_c`` is the
    current rollout buffer's global population standard deviation.
    """
    if raw_rewards.ndim != 1 or group_ids.ndim != 1:
        raise ValueError("raw_rewards and group_ids must be rank-one tensors")
    if raw_rewards.shape != group_ids.shape or raw_rewards.numel() == 0:
        raise ValueError("raw_rewards and group_ids must have equal non-zero length")
    if not torch.isfinite(raw_rewards).all():
        raise ValueError("raw rewards contain NaN or Inf")
    unique = torch.unique(group_ids, sorted=True)
    centered = torch.empty_like(raw_rewards)
    zero_groups = torch.zeros((), device=raw_rewards.device, dtype=torch.float32)
    for group_id in unique:
        mask = group_ids == group_id
        values = raw_rewards[mask]
        centered[mask] = values - values.mean()
        zero_groups += (values.std(unbiased=False) <= eps).to(torch.float32)
    global_std = raw_rewards.std(unbiased=False)
    normalized = centered / (global_std + eps)
    clipped = normalized.clamp(-1.0, 1.0)
    probability = 0.5 + 0.5 * clipped
    return OptimalityBatch(
        raw=raw_rewards,
        centered=centered,
        normalized=normalized,
        probability=probability,
        global_std=global_std,
        clipped_fraction=(normalized.abs() > 1.0).to(torch.float32).mean(),
        zero_variance_fraction=zero_groups / unique.numel(),
    )


def hybrid_optimality_probabilities(
    aa_pq: torch.Tensor,
    instrument_mixing: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    disagreement_weight: float = 0.1,
    recenter_combined: bool = False,
    eps: float = 1.0e-4,
) -> tuple[OptimalityBatch, dict[str, torch.Tensor]]:
    """Combine independently normalized AA-PQ and SongBench advantages."""
    if aa_pq.shape != instrument_mixing.shape or aa_pq.shape != group_ids.shape:
        raise ValueError("hybrid reward components and group_ids must have equal shapes")
    if disagreement_weight < 0:
        raise ValueError("disagreement_weight must be non-negative")
    aa = optimality_probabilities(aa_pq, group_ids, eps=eps)
    songbench = optimality_probabilities(instrument_mixing, group_ids, eps=eps)
    if aa.global_std <= eps or songbench.global_std <= eps:
        raise ValueError("hybrid reward component standard deviation is below the safety floor")
    equal_mean = 0.5 * (aa.normalized + songbench.normalized)
    disagreement = float(disagreement_weight) * (
        aa.normalized - songbench.normalized
    ).abs()
    combined_uncentered = equal_mean - disagreement
    combined = combined_uncentered.clone()
    if recenter_combined:
        for group_id in torch.unique(group_ids, sorted=True):
            mask = group_ids == group_id
            combined[mask] -= combined[mask].mean()
    clipped = combined.clamp(-1.0, 1.0)
    unique = torch.unique(group_ids, sorted=True)
    zero_groups = torch.stack([
        (combined[group_ids == group_id].std(unbiased=False) <= eps).to(torch.float32)
        for group_id in unique
    ]).mean()
    batch = OptimalityBatch(
        raw=combined,
        centered=combined,
        normalized=combined,
        probability=0.5 + 0.5 * clipped,
        global_std=combined.std(unbiased=False),
        clipped_fraction=(combined.abs() > 1.0).to(torch.float32).mean(),
        zero_variance_fraction=zero_groups,
    )
    return batch, {
        "aa_pq_centered": aa.centered,
        "aa_pq_normalized": aa.normalized,
        "aa_pq_global_std": aa.global_std.expand_as(aa_pq),
        "instrument_mixing_centered": songbench.centered,
        "instrument_mixing_normalized": songbench.normalized,
        "instrument_mixing_global_std": songbench.global_std.expand_as(instrument_mixing),
        "equal_normalized_mean": equal_mean,
        "disagreement_penalty": disagreement,
        "combined_before_recentering": combined_uncentered,
    }


def rectified_flow_tuple(
    clean_latent: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``z_t`` and velocity in this repository's CFM orientation."""
    if clean_latent.shape != noise.shape:
        raise ValueError("clean_latent and noise must have identical shapes")
    if t.shape != (clean_latent.shape[0],):
        raise ValueError(f"expected t shape {(clean_latent.shape[0],)}, got {tuple(t.shape)}")
    t_view = t.view(-1, *([1] * (clean_latent.ndim - 1)))
    return (1.0 - t_view) * noise + t_view * clean_latent, clean_latent - noise


def diffusion_nft_loss(
    actor_velocity: torch.Tensor,
    old_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    optimality: torch.Tensor,
    *,
    implicit_beta: float = 1.0,
    reference_velocity: torch.Tensor | None = None,
    reference_coefficient: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the dual positive/negative forward-process DiffusionNFT loss."""
    if implicit_beta <= 0:
        raise ValueError("implicit_beta must be positive")
    if actor_velocity.shape != old_velocity.shape or actor_velocity.shape != target_velocity.shape:
        raise ValueError("actor, old, and target velocities must have identical shapes")
    if optimality.shape != (actor_velocity.shape[0],):
        raise ValueError("optimality must contain one scalar per sample")
    if not torch.all((optimality >= 0.0) & (optimality <= 1.0)):
        raise ValueError("optimality must lie in [0, 1]")

    old = old_velocity.detach()
    positive_velocity = (1.0 - implicit_beta) * old + implicit_beta * actor_velocity
    negative_velocity = (1.0 + implicit_beta) * old - implicit_beta * actor_velocity
    reduce_dims = tuple(range(1, actor_velocity.ndim))
    positive_loss = (positive_velocity - target_velocity).square().mean(dim=reduce_dims)
    negative_loss = (negative_velocity - target_velocity).square().mean(dim=reduce_dims)
    policy_per_sample = optimality * positive_loss + (1.0 - optimality) * negative_loss
    policy_loss = policy_per_sample.mean()

    reference_loss = actor_velocity.new_zeros(())
    if reference_velocity is not None:
        if reference_velocity.shape != actor_velocity.shape:
            raise ValueError("reference velocity shape mismatch")
        reference_loss = (actor_velocity - reference_velocity.detach()).square().mean()
    total = policy_loss + float(reference_coefficient) * reference_loss
    stats = {
        "positive_loss": positive_loss.mean().detach(),
        "negative_loss": negative_loss.mean().detach(),
        "policy_loss": policy_loss.detach(),
        "reference_loss": reference_loss.detach(),
        "total_loss": total.detach(),
        "actor_old_mse": (actor_velocity.detach() - old).square().mean(),
    }
    if reference_velocity is not None:
        stats["actor_reference_mse"] = (
            actor_velocity.detach() - reference_velocity.detach()
        ).square().mean()
    return total, stats


@torch.no_grad()
def update_ema_(target: torch.nn.Module, source: torch.nn.Module, decay: float) -> None:
    """Update all floating state in ``target`` from ``source`` in place."""
    if not 0.0 <= decay <= 1.0:
        raise ValueError("EMA decay must lie in [0, 1]")
    target_state = target.state_dict()
    source_state = source.state_dict()
    if target_state.keys() != source_state.keys():
        raise ValueError("EMA modules have different state dictionaries")
    for name, target_value in target_state.items():
        source_value = source_state[name].detach().to(target_value.device)
        if target_value.is_floating_point():
            target_value.mul_(decay).add_(source_value, alpha=1.0 - decay)
        else:
            target_value.copy_(source_value)


@torch.no_grad()
def euler_sample(
    model: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    condition: torch.Tensor,
    initial_noise: torch.Tensor,
    *,
    steps: int = 10,
) -> torch.Tensor:
    """Sample a repository-oriented rectified flow with a uniform Euler grid."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if condition.shape != initial_noise.shape:
        raise ValueError("condition and initial_noise shapes differ")
    z = initial_noise.clone()
    grid = torch.linspace(0.0, 1.0, steps + 1, device=z.device, dtype=z.dtype)
    for index in range(steps):
        t = grid[index].expand(z.shape[0])
        z = z + (grid[index + 1] - grid[index]) * model(z, t, condition)
    return z
