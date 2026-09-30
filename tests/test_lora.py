import torch

from restor.lora import (
    apply_all_projection_lora,
    assert_only_lora_trainable,
    load_lora_state_dict,
    lora_state_dict,
)
from restor.models.denoiser import CFMDiTVelocityNet40M


def tiny_model():
    return CFMDiTVelocityNet40M()


def test_all_projection_lora_preserves_initial_output_and_freezes_base():
    torch.manual_seed(4)
    model = tiny_model()
    z = torch.randn(1, 256, 4)
    condition = torch.randn_like(z)
    time = torch.tensor([0.4])
    expected = model(z, time, condition)
    targets = apply_all_projection_lora(model, rank=8, alpha=8)
    actual = model(z, time, condition)
    trainable, total = assert_only_lora_trainable(model)
    assert torch.equal(expected, actual)
    assert any(name.endswith("attn.in_proj_weight") for name in targets)
    assert any(name.endswith("adaLN.1.weight") for name in targets)
    assert any(name == "output_proj.weight" for name in targets)
    assert 0 < trainable < total


def test_lora_only_round_trip():
    first = tiny_model()
    second = tiny_model()
    apply_all_projection_lora(first, rank=8, alpha=8)
    apply_all_projection_lora(second, rank=8, alpha=8)
    with torch.no_grad():
        for parameter in first.parameters():
            if parameter.requires_grad:
                parameter.add_(torch.randn_like(parameter))
    state = lora_state_dict(first)
    load_lora_state_dict(second, state)
    assert all(torch.equal(value, lora_state_dict(second)[name]) for name, value in state.items())


def test_lora_parameters_inherit_target_weight_dtype_and_device():
    model = tiny_model().double()
    expected_device = next(model.parameters()).device
    apply_all_projection_lora(model, rank=8, alpha=8)
    for parameter in lora_state_dict(model).values():
        assert parameter.dtype == torch.float64
    for name, parameter in model.named_parameters():
        if name.endswith((".lora_A", ".lora_B")):
            assert parameter.device == expected_device
