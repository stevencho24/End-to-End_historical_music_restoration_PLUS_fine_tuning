"""Small, dependency-free LoRA parametrizations for the CFM DiT."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class LoRAWeight(nn.Module):
    """Add a trainable low-rank update to an existing two-dimensional weight."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        rank: int,
        alpha: float,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        if rank <= 0 or rank > min(out_features, in_features):
            raise ValueError("LoRA rank must be positive and fit the target weight")
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, self.rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + (self.lora_B @ self.lora_A).to(weight.dtype) * self.scaling


def apply_all_projection_lora(model: nn.Module, rank: int = 8, alpha: float = 8.0) -> list[str]:
    """Freeze ``model`` and adapt every Linear weight plus fused MHA QKV weight."""

    model.requires_grad_(False)
    targets: list[str] = []
    modules = list(model.named_modules())
    for name, module in modules:
        if isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
            out_features, in_features = module.in_proj_weight.shape
            parametrize.register_parametrization(
                module,
                "in_proj_weight",
                LoRAWeight(
                    out_features, in_features, rank, alpha,
                    device=module.in_proj_weight.device,
                    dtype=module.in_proj_weight.dtype,
                ),
            )
            targets.append(f"{name}.in_proj_weight")
        if isinstance(module, nn.Linear):
            out_features, in_features = module.weight.shape
            parametrize.register_parametrization(
                module,
                "weight",
                LoRAWeight(
                    out_features, in_features, rank, alpha,
                    device=module.weight.device,
                    dtype=module.weight.dtype,
                ),
            )
            targets.append(f"{name}.weight")
    if not targets:
        raise RuntimeError("No CFM linear projections were found for LoRA")
    return targets


def lora_named_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    values = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    }
    if not values:
        raise RuntimeError("Model has no LoRA parameters")
    return values


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in lora_named_parameters(model).items()
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    parameters = lora_named_parameters(model)
    if parameters.keys() != state.keys():
        missing = sorted(parameters.keys() - state.keys())
        unexpected = sorted(state.keys() - parameters.keys())
        raise RuntimeError(f"LoRA state mismatch: missing={missing}, unexpected={unexpected}")
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = state[name]
            if parameter.shape != value.shape:
                raise RuntimeError(f"LoRA shape mismatch for {name}")
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


def assert_only_lora_trainable(model: nn.Module) -> tuple[int, int]:
    lora = lora_named_parameters(model)
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if trainable.keys() != lora.keys():
        raise RuntimeError(
            "Only LoRA parameters may be trainable; "
            f"observed extra/missing={sorted(trainable.keys() ^ lora.keys())}"
        )
    return sum(value.numel() for value in trainable.values()), sum(
        value.numel() for value in model.parameters()
    )
