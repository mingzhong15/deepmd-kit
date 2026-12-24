# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable radial compression for temperature-conditioned graph models."""

import math
from typing import (
    Any,
)

import torch


class ThermalRadialTable(torch.nn.Module):
    """Tabulate only the distance-dependent MLP, keeping T and types dynamic.

    Each interval stores the quintic matching values and two derivatives at
    both ends. The lookup uses ordinary tensor operators so the graph can
    differentiate through it for forces and virials before AOT compilation.
    """

    def __init__(self, descriptor: Any, stride: float) -> None:
        super().__init__()
        if not math.isfinite(stride) or stride <= 0:
            raise ValueError("The radial stride must be finite and positive.")
        compact = hasattr(descriptor, "radial_mode_head")
        if not compact and (
            descriptor.spin_embedding is not None
            or len(set(descriptor.block_rcut)) != 1
        ):
            raise ValueError("Thermal DPA4 tables require one cutoff and no spin.")
        if getattr(descriptor, "compress", False):
            raise ValueError("Cannot combine fused and thermal radial tables.")
        self.rcut = float(descriptor.rcut)
        self.count = math.ceil(self.rcut / stride)
        self.step = self.rcut / self.count
        ref = descriptor.radial_basis.adam_freqs
        x = torch.linspace(
            0, self.rcut, self.count + 1, dtype=ref.dtype, device=ref.device
        ).reshape(-1, 1)

        def profiles(r: torch.Tensor) -> torch.Tensor:
            if compact:
                radial, modes = descriptor._radial_profiles(r)
                return radial if modes is None else torch.cat([radial, modes], dim=1)
            return descriptor.radial_embedding(descriptor.radial_basis(r))

        def first(r: torch.Tensor) -> torch.Tensor:
            # Reverse-over-reverse also supports activations such as SiLU
            # without a forward AD rule for their backward kernel.
            return torch.autograd.functional.jvp(
                profiles, r, torch.ones_like(r), create_graph=True
            )[1]

        with torch.no_grad():
            value = profiles(x)
            slope, curvature = torch.autograd.functional.jvp(
                first, x, torch.ones_like(x)
            )
            slope = slope * self.step
            curvature = curvature * self.step**2
            a, b, c = value[:-1], slope[:-1], curvature[:-1] / 2
            dy = value[1:] - a - b - c
            ds = slope[1:] - b - 2 * c
            dc = curvature[1:] - 2 * c
            d = 10 * dy - 4 * ds + dc / 2
            e = -15 * dy + 7 * ds - dc
            f = 6 * dy - 3 * ds + dc / 2
            coeff = torch.stack([a, b, c, d, e, f], dim=1)
            if not torch.isfinite(coeff).all():
                raise ValueError("Non-finite derivatives in the thermal radial table.")
            self.register_buffer("coeff", coeff)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        """Interpolate an (edges, 1) column of pair distances."""
        pos = distance.clamp(0, self.rcut) / self.step
        index = pos.to(torch.long).clamp(max=self.count - 1)
        u = pos - index
        a, b, c, d, e, f = self.coeff.index_select(0, index.flatten()).unbind(1)
        return a + u * (b + u * (c + u * (d + u * (e + u * f))))
