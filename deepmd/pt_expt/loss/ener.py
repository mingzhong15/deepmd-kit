# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.loss.ener import (
    EnergyLoss,
)
from deepmd.dpmodel.loss.reduction import (
    masked_frame_mean,
)
from deepmd.dpmodel.utils.neighbor_graph.graph import (
    frame_id_from_n_node,
)
from deepmd.dpmodel.utils.neighbor_graph.segment import (
    segment_sum,
)
from deepmd.utils.data import (
    DataRequirementItem,
)

__all__ = ["ElectronicEnergyLoss", "EnergyLoss"]


class ElectronicEnergyLoss(EnergyLoss):
    """Fit frame entropy or T*S alongside the usual free-energy targets."""

    def __init__(
        self,
        *,
        start_pref_se: float = 0.0,
        limit_pref_se: float = 0.0,
        start_pref_ts: float = 0.0,
        limit_pref_ts: float = 0.0,
        relative_ts: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if relative_ts is not None and relative_ts <= 0:
            raise ValueError("relative_ts must be positive.")
        self.relative_ts = relative_ts
        self.terms = {
            key: (start, limit)
            for key, start, limit in (
                ("se", start_pref_se, limit_pref_se),
                ("ts", start_pref_ts, limit_pref_ts),
            )
            if start or limit
        }

    def serialize(self) -> dict:
        """Preserve the entropy schedule and relative-error scale."""
        data = super().serialize()
        data["@class"] = "ElectronicEnergyLoss"
        data["relative_ts"] = self.relative_ts
        for key, (start, limit) in self.terms.items():
            data[f"start_pref_{key}"] = start
            data[f"limit_pref_{key}"] = limit
        return data

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        return [
            *super().label_requirement,
            DataRequirementItem(
                "ele_entropy", ndof=1, atomic=False, must=False, high_prec=True
            ),
        ]

    @property
    def training_metric_names(self) -> tuple[str, ...]:
        prefix = "rmse" if self.loss_func == "mse" else "mae"
        return super().training_metric_names + tuple(
            f"{prefix}_{key}" for key in self.terms
        )

    def _additional_loss(
        self,
        learning_rate: float,
        model_dict: dict[str, torch.Tensor],
        label_dict: dict[str, torch.Tensor],
        mae: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pred = model_dict["ele_entropy"].reshape(-1)
        te = model_dict["fparam"].to(pred).reshape_as(pred)
        # A system without entropy labels can share the same training run.
        found = label_dict.get("find_ele_entropy", 0.0)
        total = model_dict["energy"].reshape(-1)[:0].sum()
        metrics = {}
        if "ele_entropy" not in label_dict or not found:
            for key in self.terms:
                prefix = "rmse" if self.loss_func == "mse" else "mae"
                metrics[f"{prefix}_{key}"] = pred.new_full((), torch.nan)
            return total, metrics

        target = label_dict["ele_entropy"].to(pred).reshape_as(pred)
        mask = model_dict.get("mask")
        if "n_node" in model_dict:
            count = model_dict["n_node"]
            if mask is not None:
                frames = frame_id_from_n_node(count, n_total=mask.shape[0])
                count = segment_sum(mask.reshape(-1).to(pred), frames, count.shape[0])
        elif mask is not None:
            count = mask.reshape(pred.shape[0], -1).sum(dim=1)
        else:
            count = torch.full_like(pred, model_dict["atom_energy"].shape[1])
        inv = (count > 0).to(pred) / count.to(pred).clamp_min(1)
        frame_mask = label_dict.get("frame_mask")
        for key, (start, limit) in self.terms.items():
            pref = limit + (start - limit) * learning_rate / self.starter_learning_rate
            residual = pred - target
            if key == "ts":
                residual = te * residual
                if self.relative_ts is not None:
                    residual = residual / ((te * target).abs() + self.relative_ts)
            weight = te if key == "se" else 1.0
            if self.loss_func == "mse":
                squared = weight * residual.square()
                term = masked_frame_mean(
                    squared * inv ** (2 if self.intensive_ener_virial else 1),
                    frame_mask,
                )
                metrics[f"l2_{key}_loss"] = masked_frame_mean(
                    squared.detach(), frame_mask
                )
                metrics[f"rmse_{key}"] = masked_frame_mean(
                    (residual.detach() * inv).square(), frame_mask
                ).sqrt()
            else:
                term = masked_frame_mean(weight * residual.abs() * inv, frame_mask)
            if self.loss_func == "mae" or mae:
                metrics[f"mae_{key}"] = masked_frame_mean(
                    residual.detach().abs() * inv, frame_mask
                )
            total = total + pref * found * term
        return total, metrics
