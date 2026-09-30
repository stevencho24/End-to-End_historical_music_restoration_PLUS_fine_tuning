import torch

from restor.diffusion_nft import (
    diffusion_nft_loss,
    hybrid_optimality_probabilities,
    optimality_probabilities,
    rectified_flow_tuple,
)


def test_optimality_is_centered_and_bounded():
    rewards = torch.tensor([1.0, 2.0, 9.0, 11.0])
    groups = torch.tensor([0, 0, 1, 1])
    result = optimality_probabilities(rewards, groups)
    assert torch.allclose(result.centered, torch.tensor([-0.5, 0.5, -1.0, 1.0]))
    assert bool(((result.probability >= 0) & (result.probability <= 1)).all())


def test_conservative_hybrid_is_normalized_component_minimum():
    groups = torch.tensor([0, 0, 0])
    aa = torch.tensor([-1.0, 0.0, 2.0])
    song = torch.tensor([2.0, 0.0, -1.0])
    _, diagnostics = hybrid_optimality_probabilities(
        aa, song, groups, disagreement_weight=0.5
    )
    expected = torch.minimum(
        diagnostics["aa_pq_normalized"], diagnostics["instrument_mixing_normalized"]
    )
    torch.testing.assert_close(diagnostics["combined_before_recentering"], expected)


def test_loss_backpropagates_only_through_actor():
    actor = torch.randn(3, 2, requires_grad=True)
    old = torch.randn_like(actor, requires_grad=True)
    reference = torch.randn_like(actor, requires_grad=True)
    target = torch.randn_like(actor)
    loss, _ = diffusion_nft_loss(
        actor, old, target, torch.tensor([0.0, 0.5, 1.0]),
        implicit_beta=1.0, reference_velocity=reference, reference_coefficient=1e-4,
    )
    loss.backward()
    assert actor.grad is not None
    assert old.grad is None
    assert reference.grad is None


def test_rectified_flow_orientation():
    clean = torch.tensor([[[3.0]]])
    noise = torch.tensor([[[1.0]]])
    state, velocity = rectified_flow_tuple(clean, torch.tensor([0.25]), noise)
    torch.testing.assert_close(state, torch.tensor([[[1.5]]]))
    torch.testing.assert_close(velocity, torch.tensor([[[2.0]]]))
