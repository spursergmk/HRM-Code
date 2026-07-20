"""Parameter-scope controls for HRM post-training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from torch import nn


TrainableScope = Literal["all", "low", "high"]


@dataclass(frozen=True)
class TrainableScopeReport:
    scope: str
    total_parameters: int
    trainable_parameters: int
    trainable_fraction: float
    trainable_tensors: int
    frozen_tensors: int
    trainable_names: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def is_parameter_selected(name: str, scope: TrainableScope) -> bool:
    if scope == "all":
        return True
    module_name = "L_level" if scope == "low" else "H_level"
    return name.startswith(f"model.{module_name}.")


def apply_trainable_scope(model: nn.Module, scope: TrainableScope) -> TrainableScopeReport:
    """Freeze parameters outside the requested HRM module and return an audit."""
    if scope not in {"all", "low", "high"}:
        raise ValueError(f"unknown trainable scope: {scope!r}")

    total_parameters = 0
    trainable_parameters = 0
    trainable_names: list[str] = []
    frozen_tensors = 0

    for name, parameter in model.named_parameters():
        selected = is_parameter_selected(name, scope)
        parameter.requires_grad_(selected)
        total_parameters += parameter.numel()
        if selected:
            trainable_parameters += parameter.numel()
            trainable_names.append(name)
        else:
            frozen_tensors += 1

    if trainable_parameters == 0:
        raise RuntimeError(
            f"trainable_scope={scope!r} selected zero parameters; "
            "the model naming convention may have changed"
        )

    if scope == "low" and any("H_level" in name for name in trainable_names):
        raise RuntimeError("low scope unexpectedly selected H_level parameters")
    if scope == "high" and any("L_level" in name for name in trainable_names):
        raise RuntimeError("high scope unexpectedly selected L_level parameters")

    return TrainableScopeReport(
        scope=scope,
        total_parameters=total_parameters,
        trainable_parameters=trainable_parameters,
        trainable_fraction=trainable_parameters / total_parameters,
        trainable_tensors=len(trainable_names),
        frozen_tensors=frozen_tensors,
        trainable_names=trainable_names,
    )
