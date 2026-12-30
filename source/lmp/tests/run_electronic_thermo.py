# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check thermal .pt2 archives with a plugin-enabled LAMMPS executable.

Run on the one-species models from test_ec_dpa4c.py, with a built-in or loaded
DeePMD pair style. Each run samples the same geometry before one NVE step.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

INPUT = """
units metal
atom_style atomic
atom_modify map yes
boundary p p p
region box block -4 8 -4 8 -4 8
create_box 1 box
create_atoms 1 single 0 0 0
create_atoms 1 single 2.7 0 0
create_atoms 1 single 1.4 2.5 0
mass 1 196.97
pair_style deepmd ${model} fparam ${te}
pair_coeff * *
compute a all deepmd/thermo free_energy
compute s all deepmd/thermo ele_entropy
compute u all deepmd/thermo internal_energy
compute ce all deepmd/thermo ele_heat_capacity
thermo_style custom step pe c_a c_s c_u c_ce
thermo_modify format float %.16g
fix integrator all nve
run 1
"""


def evaluate(executable: str, model: Path, temperature: float) -> np.ndarray:
    """Read the initial and advanced frames without a second model evaluation."""
    result = subprocess.run(
        [
            executable,
            "-log",
            "none",
            "-var",
            "model",
            str(model.resolve()),
            "-var",
            "te",
            str(temperature),
        ],
        input=INPUT,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    lines = result.stdout.splitlines()
    header = next(
        i for i, line in enumerate(lines) if "c_ce" in line and "Step" in line
    )
    frames = np.loadtxt(lines[header + 1 : header + 3])
    np.testing.assert_array_equal(frames[:, 0], [0, 1])
    _, pe, free, entropy, internal, capacity = frames.T
    np.testing.assert_allclose(pe, free, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        internal, free + temperature * entropy, rtol=1e-10, atol=1e-12
    )
    return frames[:, 2:]


def check(executable: str, model: Path) -> np.ndarray:
    """Check both temperature derivatives of the fixed initial frame."""
    t, step = 1000.0, 0.5
    frames = evaluate(executable, model, t)
    hi = evaluate(executable, model, t + step)[0]
    lo = evaluate(executable, model, t - step)[0]
    derivative = (hi - lo) / (2 * step)
    np.testing.assert_allclose(
        derivative[[0, 2]], [-frames[0, 1], frames[0, 3]], rtol=1e-5, atol=1e-10
    )
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("compressed", type=Path)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--plugin", type=Path)
    args = parser.parse_args()
    if args.plugin:
        INPUT = f'plugin load "{args.plugin.resolve()}"\n' + INPUT
    np.testing.assert_allclose(
        check(args.lmp, args.frozen),
        check(args.lmp, args.compressed),
        rtol=1e-5,
        atol=1e-10,
    )
