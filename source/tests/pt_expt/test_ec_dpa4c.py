# SPDX-License-Identifier: LGPL-3.0-or-later
"""Electronic-temperature DPA4 and DPA4C on small, synthetic Au frames."""

import os
import tempfile
import unittest
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.entrypoints.compress import (
    enable_compression,
)
from deepmd.pt_expt.entrypoints.main import (
    freeze,
    get_trainer,
)
from deepmd.pt_expt.model import (
    BaseModel,
    get_model,
)
from deepmd.pt_expt.train.training import (
    get_loss,
)
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt_expt.utils.env import (
    DEVICE,
)
from deepmd.utils.argcheck import (
    normalize,
)


class TestHipNeighborGraph(unittest.TestCase):
    def test_auto_search(self) -> None:
        """An importable CUDA-only neighbor wheel cannot serve a HIP device."""
        from deepmd.pt_expt.utils.graph_builder import (
            resolve_auto_graph_builder,
        )

        with (
            patch.object(torch.version, "hip", "6.0"),
            patch(
                "deepmd.pt_expt.utils.vesin_neighbor_list.is_vesin_torch_available",
                return_value=True,
            ),
            patch(
                "deepmd.pt_expt.utils.cell_graph_builder.is_cell_search_available"
            ) as cell,
        ):
            for available in (True, False):
                cell.return_value = available
                for nf in (1, 2):
                    self.assertEqual(
                        resolve_auto_graph_builder("cuda", nf),
                        "cell" if available else "dense",
                    )


class TestElectronicDPA4C(unittest.TestCase):
    def model_config(self) -> dict:
        return {
            "type_map": ["Au"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 8,
                "precision": "float64",
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [16, 16],
                "numb_fparam": 1,
                "precision": "float64",
                "seed": 2,
            },
            "electronic_temperature": True,
        }

    def setUp(self) -> None:
        self.config = self.model_config()
        self.model = get_model(self.config).to(DEVICE)
        # Keep the untrained network away from activation saturation.
        self.model.get_fitting_net().fparam_inv_std.fill_(1.0 / 5000)
        self.coord = torch.tensor(
            [[0, 0, 0], [2.7, 0, 0], [1.4, 2.5, 0]],
            dtype=torch.float64,
            device=DEVICE,
        ).repeat(2, 1, 1)
        self.atype = torch.zeros((2, 3), dtype=torch.long, device=DEVICE)
        self.te = torch.tensor([[1000.0], [5000.0]], dtype=torch.float64, device=DEVICE)

    def test_thermodynamic_derivatives(self) -> None:
        self.model.eval()
        te = self.te.clone().requires_grad_()
        pred = self.model(self.coord, self.atype, fparam=te)
        se = pred["ele_entropy"]
        ce = te * torch.autograd.grad(se.sum(), te)[0]
        step = 0.5
        plus = self.model(self.coord, self.atype, fparam=self.te + step)
        minus = self.model(self.coord, self.atype, fparam=self.te - step)
        self.assertFalse(self.te.requires_grad)
        self.assertGreater(se.abs().max().item(), 1e-12)
        for key, expected in (("energy", -se), ("internal_energy", ce)):
            fd = (plus[key] - minus[key]) / (2 * step)
            torch.testing.assert_close(fd, expected, rtol=1e-5, atol=1e-10)
        torch.testing.assert_close(pred["internal_energy"], pred["energy"] + te * se)

    def test_joint_fit(self) -> None:
        loss = get_loss(
            {"start_pref_v": 1.0, "limit_pref_v": 1.0, "start_pref_ts": 2.0},
            0.001,
            1,
            self.model,
        )
        wrapper = ModelWrapper(self.model, loss)
        ref = self.model(self.coord, self.atype, fparam=self.te)
        labels = {}
        for name in ("energy", "force", "virial", "ele_entropy"):
            labels[name] = torch.zeros_like(ref[name])
            labels["find_" + name] = 1.0
        _, objective, metrics = wrapper(
            self.coord, self.atype, fparam=self.te, cur_lr=0.001, label=labels
        )
        self.assertIn("rmse_ts", metrics)
        objective.backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_entropy_only(self) -> None:
        loss = get_loss(
            {
                "start_pref_e": 0.0,
                "limit_pref_e": 0.0,
                "start_pref_f": 0.0,
                "limit_pref_f": 0.0,
                "start_pref_se": 1.0,
                "start_pref_ts": 2.0,
                "relative_ts": 0.01,
            },
            0.001,
            1,
            self.model,
        )
        loss = type(loss).deserialize(loss.serialize())
        wrapper = ModelWrapper(self.model, loss)
        target = torch.full_like(self.te, 0.0001)
        pred, objective, metrics = wrapper(
            self.coord,
            self.atype,
            fparam=self.te,
            cur_lr=0.001,
            label={"ele_entropy": target, "find_ele_entropy": 1.0},
        )
        diff = pred["ele_entropy"] - target
        relative = self.te * diff / ((self.te * target).abs() + 0.01)
        expected = ((self.te * diff.square() + 2 * relative.square()) / 3).mean()
        torch.testing.assert_close(objective, expected)
        torch.testing.assert_close(
            metrics["rmse_ts"], (relative / 3).square().mean().sqrt()
        )
        optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-5)
        objective.backward()
        optimizer.step()
        updated = self.model(self.coord, self.atype, fparam=self.te)
        self.assertFalse(torch.equal(updated["ele_entropy"], pred["ele_entropy"]))
        _, missing, metrics = wrapper(
            self.coord, self.atype, fparam=self.te, cur_lr=0.001, label={}
        )
        missing.backward()
        self.assertEqual(missing.item(), 0.0)
        self.assertTrue(torch.isnan(metrics["rmse_ts"]))

    def test_round_trip_and_ragged(self) -> None:
        restored = BaseModel.deserialize(self.model.serialize()).to(DEVICE)
        ref = self.model(self.coord, self.atype, fparam=self.te)
        flat = restored.forward_ragged(
            self.coord.flatten(0, 1),
            self.atype.flatten(),
            n_node=torch.tensor([3, 3], dtype=torch.long, device=DEVICE),
            fparam=self.te,
        )
        for key in ("energy", "ele_entropy", "internal_energy"):
            torch.testing.assert_close(flat[key], ref[key])

    def test_checkpoint(self) -> None:
        wrapper = ModelWrapper(self.model, model_params=self.config)
        self.model.eval()
        ref = self.model(self.coord, self.atype, fparam=self.te)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.pt")
            torch.save({"model": wrapper.state_dict()}, path)
            dp = DeepPot(path, auto_batch_size=False)
            self.assertTrue(dp.has_electronic_entropy)
            output = dp.eval_full(
                self.coord.cpu().numpy(),
                None,
                self.atype[0].cpu().numpy(),
                fparam=self.te.cpu().numpy(),
            )
            for key in ("ele_entropy", "internal_energy"):
                expected = ref[key].detach().cpu()
                actual = torch.from_numpy(output[key]).reshape_as(expected)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-10)

    def test_thermal_compression(self) -> None:
        """The tabulated graph keeps differentiable, dynamic temperatures."""
        self.model.eval()
        coords = self.coord + 0.013 * torch.sin(self.coord)
        ref = self.model(coords, self.atype, fparam=self.te)
        self.assertFalse(self.model.compression_needs_min_nbor_dist())
        with self.assertRaises(ValueError):
            self.model.enable_compression(table_stride_1=0.0)
        self.model.enable_compression()
        with self.assertRaises(ValueError):
            self.model.enable_compression()
        restored = BaseModel.deserialize(self.model.serialize()).to(DEVICE).eval()
        self.assertTrue(hasattr(restored.get_descriptor(), "thermal_radial_table"))
        actual = restored(coords, self.atype, fparam=self.te)
        for key in ("energy", "force", "virial", "ele_entropy", "internal_energy"):
            torch.testing.assert_close(actual[key], ref[key], rtol=1e-6, atol=1e-8)

    def test_freeze_and_compress(self) -> None:
        """Check the exported graph as well as the serialized model."""
        wrapper = ModelWrapper(self.model, model_params=self.config)
        self.model.eval()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.pt")
            torch.save({"model": wrapper.state_dict()}, path)
            frozen = path + "e"
            compressed = str(Path(directory) / "table.pte")
            freeze(path, output=frozen, with_comm=False)
            enable_compression(frozen, compressed)
            inputs = (
                self.coord.cpu().numpy(),
                None,
                self.atype[0].cpu().numpy(),
            )
            temp = self.te.cpu().numpy()
            ref = DeepPot(path, auto_batch_size=False).eval_full(*inputs, fparam=temp)
            for filename in (frozen, compressed):
                dp = DeepPot(filename, auto_batch_size=False)
                self.assertTrue(dp.has_electronic_entropy)
                pred = dp.eval_full(*inputs, fparam=temp)
                for key in (
                    "energy_redu",
                    "energy_derv_r",
                    "energy_derv_c_redu",
                    "ele_entropy",
                    "internal_energy",
                ):
                    np.testing.assert_allclose(
                        pred[key], ref[key], rtol=1e-6, atol=1e-8
                    )

    def test_train_from_npy(self) -> None:
        """Exercise data requirements, the optimizer, metrics and a real checkpoint."""
        with tempfile.TemporaryDirectory() as directory:
            original = os.getcwd()
            try:
                os.chdir(directory)
                data = Path(directory) / "frames"
                frames = data / "set.000"
                frames.mkdir(parents=True)
                (data / "type.raw").write_text("0 0 0\n")
                (data / "type_map.raw").write_text("Au\n")
                for key, values in {
                    "box": np.tile(12.0 * np.eye(3).reshape(1, 9), (2, 1)),
                    "coord": self.coord.cpu().numpy().reshape(2, 9),
                    "fparam": self.te.cpu().numpy(),
                    "energy": np.array([-3.0, -3.5]),
                    "force": np.zeros((2, 9)),
                    "virial": np.zeros((2, 9)),
                    "ele_entropy": np.array([[0.0001], [0.0002]]),
                }.items():
                    np.save(frames / f"{key}.npy", values)
                config = normalize(
                    {
                        "model": {**self.config, "data_stat_nbatch": 1},
                        "optimizer": {"type": "Adam"},
                        "learning_rate": {"type": "exp", "start_lr": 0.001},
                        "loss": {
                            "type": "ener",
                            "start_pref_v": 1.0,
                            "limit_pref_v": 1.0,
                            "start_pref_ts": 10.0,
                            "limit_pref_ts": 1.0,
                            "relative_ts": 0.0003125,
                        },
                        "training": {
                            "training_data": {"systems": [str(data)], "batch_size": 2},
                            "numb_steps": 2,
                            "disp_freq": 1,
                            "save_freq": 2,
                            "seed": 17,
                        },
                    }
                )
                get_trainer(config).run()
                curve = Path("lcurve.out")
                self.assertIn("rmse_ts", curve.read_text())
                self.assertTrue(np.isfinite(np.loadtxt(curve)).all())
                dp = DeepPot(
                    str(next(Path(directory).glob("*.pt"))), auto_batch_size=False
                )
                self.assertTrue(dp.has_electronic_entropy)
            finally:
                os.chdir(original)

    def test_masked_entropy_loss(self) -> None:
        loss = get_loss(
            {
                "start_pref_e": 0.0,
                "limit_pref_e": 0.0,
                "start_pref_f": 0.0,
                "limit_pref_f": 0.0,
                "start_pref_ts": 1.0,
                "limit_pref_ts": 1.0,
                "loss_func": "mae",
            },
            0.001,
            1,
            self.model,
        )
        target = torch.zeros_like(self.te)
        labels = {"ele_entropy": target, "find_ele_entropy": 1.0}
        pred = {
            "energy": target,
            "ele_entropy": torch.full_like(self.te, 0.001),
            "fparam": self.te,
            "mask": torch.tensor([[1, 1, 0], [1, 1, 1]], device=DEVICE),
        }
        expected = (1 / 2 + 5 / 3) / 2
        rectangular, _ = loss(0.001, 3, pred, labels)
        self.assertAlmostEqual(rectangular.item(), expected)
        pred["n_node"] = torch.tensor([2, 3], dtype=torch.long, device=DEVICE)
        pred["mask"] = torch.ones(5, dtype=torch.long, device=DEVICE)
        ragged, _ = loss(0.001, 5, pred, labels)
        torch.testing.assert_close(ragged, rectangular)

    def test_finite_temperature_control(self) -> None:
        """Turning off entropy supervision must keep thermodynamic outputs."""
        loss = get_loss(
            {"start_pref_ts": 0.0, "limit_pref_ts": 0.0, "relative_ts": 0.0003125},
            0.001,
            1,
            self.model,
        )
        wrapper = ModelWrapper(self.model, loss)
        target = {
            "energy": torch.zeros_like(self.te),
            "force": torch.zeros_like(self.coord),
            "find_energy": 1.0,
            "find_force": 1.0,
        }
        pred, objective, metrics = wrapper(
            self.coord, self.atype, fparam=self.te, cur_lr=0.001, label=target
        )
        self.assertNotIn("rmse_ts", metrics)
        self.assertGreater(pred["ele_entropy"].abs().max().item(), 1e-12)
        torch.testing.assert_close(
            pred["internal_energy"], pred["energy"] + self.te * pred["ele_entropy"]
        )
        objective.backward()

    def test_opt_in(self) -> None:
        with self.assertRaisesRegex(ValueError, "fparam"):
            self.model(self.coord, self.atype)
        plain = get_model({**self.config, "electronic_temperature": False}).to(DEVICE)
        self.assertNotIn("ele_entropy", plain(self.coord, self.atype, fparam=self.te))
        with self.assertRaisesRegex(ValueError, "electronic_temperature"):
            get_loss({"start_pref_ts": 1.0}, 0.001, 1, plain)
        with self.assertRaisesRegex(ValueError, "one frame parameter"):
            get_model({**self.config, "fitting_net": {"numb_fparam": 2}})


class TestElectronicDPA4(TestElectronicDPA4C):
    """Apply the same temperature and entropy contract to the DPA4 GLU head."""

    def model_config(self) -> dict:
        config = super().model_config()
        config["type"] = "dpa4"
        config["descriptor"].update(
            type="dpa4", channels=16, mmax=1, n_blocks=2, sel=20
        )
        config["fitting_net"].update(type="dpa4_ener", neuron=[0])
        return config
