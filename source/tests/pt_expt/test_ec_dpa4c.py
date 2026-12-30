# SPDX-License-Identifier: LGPL-3.0-or-later
"""Eager electronic-temperature DeepPot-SE and DPA4C on small, synthetic Au frames."""

import os
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np
import torch

from deepmd.dpmodel.loss.factory import build_losses
from deepmd.infer import DeepPot
from deepmd.pt_expt.checkpoint import CheckpointPath
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.model import (
    BaseModel,
    get_model,
)
from deepmd.pt_expt.model.checkpoint import restore_checkpoint
from deepmd.pt_expt.model.state import ModelState
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.utils.argcheck import (
    normalize,
)


def get_loss(params, model):
    config = {"model": {}, "loss": params, "learning_rate": {"start_lr": 0.001}}
    return build_losses(config, {"Default": model}, backend="pt_expt")["Default"]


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
        torch.testing.assert_close(pred["ele_heat_capacity"], ce)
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
            self.model,
        )
        wrapper = ModelWrapper(self.model, loss)
        ref = self.model(self.coord, self.atype, fparam=self.te)
        labels = {}
        for name in ("energy", "force", "virial", "ele_entropy"):
            labels[name] = torch.zeros_like(ref[name])
            labels["find_" + name] = 1.0
        objective, metrics, _ = wrapper(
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
            self.model,
        )
        loss = type(loss).deserialize(loss.serialize())
        wrapper = ModelWrapper(self.model, loss)
        target = torch.full_like(self.te, 0.0001)
        pred = self.model(self.coord, self.atype, fparam=self.te)
        objective, metrics, _ = wrapper(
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
        missing, metrics, _ = wrapper(
            self.coord, self.atype, fparam=self.te, cur_lr=0.001, label={}
        )
        missing.backward()
        self.assertEqual(missing.item(), 0.0)
        self.assertTrue(torch.isnan(metrics["rmse_ts"]))

    def test_round_trip_and_ragged(self) -> None:
        restored = BaseModel.deserialize(self.model.serialize()).to(DEVICE)
        ref = self.model(self.coord, self.atype, fparam=self.te)
        if not restored.mixed_types():
            flat = restored(self.coord, self.atype, fparam=self.te)
        else:
            flat = restored.forward_ragged(
                self.coord.flatten(0, 1),
                self.atype.flatten(),
                n_node=torch.tensor([3, 3], dtype=torch.long, device=DEVICE),
                fparam=self.te,
            )
        for key in ("energy", "ele_entropy", "internal_energy"):
            torch.testing.assert_close(flat[key], ref[key])

    def test_checkpoint(self) -> None:
        state = ModelState(self.model, self.config).state_dict()
        restored = restore_checkpoint(state).model.to(DEVICE).eval()
        ref = self.model.eval()(self.coord, self.atype, fparam=self.te)
        out = restored(self.coord, self.atype, fparam=self.te)
        for key in ("energy", "ele_entropy", "internal_energy"):
            torch.testing.assert_close(out[key], ref[key])

    def test_freeze_and_compress(self) -> None:
        """Trace both derivatives, then evaluate at temperatures absent from tracing."""
        from deepmd.pt_expt.export.checkpoint import export_checkpoint
        from deepmd.pt_expt.export.compress import compress_file
        from deepmd.pt_expt.export.serialization import serialize_from_file

        ref = self.model.eval()(self.coord, self.atype, fparam=self.te)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            checkpoint = str(work / "model.ckpt.pt")
            self.model.min_nbor_dist = 1.7
            state = ModelState(self.model, self.config).state_dict()
            torch.save({"model": state}, checkpoint)
            frozen = str(work / "frozen.pte")
            compressed = str(work / "compressed.pte")
            export_checkpoint(
                checkpoint,
                frozen,
                head=None,
                lower_kind="auto",
                with_comm=False,
                compress=False,
            )
            compress_file(
                input_file=frozen,
                output=compressed,
                stride=0.01,
                extrapolate=5,
                check_frequency=-1,
                training_script=None,
                recompute_min_nbor_dist=False,
            )
            record = serialize_from_file(compressed)
            self.assertFalse(record.get("auxiliary_tables", False))
            if self.config["descriptor"]["type"] == "dpa4c":
                self.assertEqual(record["model"]["thermal_radial_stride"], 0.01)
            else:
                self.assertIn("compress", record["model"]["descriptor"])
            for path in (frozen, compressed):
                dp = DeepPot(path, auto_batch_size=False)
                self.assertTrue(dp.has_electronic_entropy)
                full = dp.eval_full(
                    self.coord.cpu().numpy(),
                    None,
                    self.atype[0].cpu().numpy(),
                    fparam=self.te.cpu().numpy(),
                )
                for name in (
                    "energy",
                    "force",
                    "virial",
                    "ele_entropy",
                    "internal_energy",
                    "ele_heat_capacity",
                ):
                    key = {
                        "energy": "energy_redu",
                        "force": "energy_derv_r",
                        "virial": "energy_derv_c_redu",
                    }.get(name, name)
                    expected = ref[name].detach().cpu().numpy()
                    np.testing.assert_allclose(
                        full[key].reshape(expected.shape),
                        expected,
                        rtol=1e-5,
                        atol=1e-10,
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
                path = next(Path(directory).glob("*.pt"))
                restored = restore_checkpoint(CheckpointPath.load(str(path))).model
                self.assertTrue(restored.electronic_temperature)
                dp = DeepPot(str(path), auto_batch_size=3)
                self.assertTrue(dp.has_electronic_entropy)
                inputs = (self.coord.cpu().numpy(), None, self.atype[0].cpu().numpy())
                full = dp.eval_full(*inputs, fparam=self.te.cpu().numpy())
                energy, force, virial = dp.eval(*inputs, fparam=self.te.cpu().numpy())
                np.testing.assert_allclose(energy, full["energy_redu"].reshape(-1, 1))
                np.testing.assert_allclose(
                    full["internal_energy"],
                    energy + self.te.cpu().numpy() * full["ele_entropy"],
                    atol=1e-10,
                )
                ref = restored.to(DEVICE).eval()(self.coord, self.atype, fparam=self.te)
                np.testing.assert_allclose(
                    force, ref["force"].detach().cpu().numpy(), atol=1e-9
                )
                np.testing.assert_allclose(
                    virial,
                    ref["virial"].detach().cpu().numpy().reshape(-1, 9),
                    atol=1e-9,
                )
                for key in ("ele_entropy", "internal_energy", "ele_heat_capacity"):
                    np.testing.assert_allclose(
                        full[key], ref[key].detach().cpu().numpy(), atol=1e-10
                    )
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

    def test_partial_entropy_labels(self) -> None:
        """Missing labels and padding must not affect the gradient."""
        loss = get_loss(
            {
                "start_pref_e": 0.0,
                "limit_pref_e": 0.0,
                "start_pref_f": 0.0,
                "limit_pref_f": 0.0,
                "start_pref_ts": 1.0,
                "limit_pref_ts": 1.0,
            },
            self.model,
        )
        entropy = torch.full_like(self.te, 0.001, requires_grad=True)
        pred = {
            "energy": torch.zeros_like(entropy),
            "ele_entropy": entropy,
            "fparam": self.te,
        }
        target = torch.zeros_like(entropy)
        target[1] = float("nan")
        valid = torch.tensor([True, False], device=DEVICE)
        for flags in (
            {"find_ele_entropy": valid},
            {"find_ele_entropy": 1.0, "frame_mask": valid},
        ):
            value, metrics = loss(0.001, 3, pred, {"ele_entropy": target, **flags})
            self.assertAlmostEqual(value.item(), 1 / 3)
            self.assertAlmostEqual(metrics["rmse_ts"].item(), 1 / 3)
            (grad,) = torch.autograd.grad(value, entropy)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad[1].item(), 0.0)

    def test_finite_temperature_control(self) -> None:
        """Turning off entropy supervision must keep thermodynamic outputs."""
        loss = get_loss(
            {"start_pref_ts": 0.0, "limit_pref_ts": 0.0, "relative_ts": 0.0003125},
            self.model,
        )
        wrapper = ModelWrapper(self.model, loss)
        target = {
            "energy": torch.zeros_like(self.te),
            "force": torch.zeros_like(self.coord),
            "find_energy": 1.0,
            "find_force": 1.0,
        }
        pred = self.model(self.coord, self.atype, fparam=self.te)
        objective, metrics, _ = wrapper(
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
        force = self.model(
            self.coord, self.atype, fparam=self.te, request=frozenset({"force"})
        )
        self.assertIn("force", force)
        plain = get_model({**self.config, "electronic_temperature": False}).to(DEVICE)
        self.assertNotIn("ele_entropy", plain(self.coord, self.atype, fparam=self.te))
        with self.assertRaisesRegex(ValueError, "electronic_temperature"):
            get_loss({"start_pref_ts": 1.0}, plain)
        with self.assertRaisesRegex(ValueError, "standard DeepPot-SE"):
            get_model({**self.config, "bridging_method": "ZBL"})
        with self.assertRaisesRegex(ValueError, "one frame parameter"):
            get_model({**self.config, "fitting_net": {"numb_fparam": 2}})


class TestElectronicDP(TestElectronicDPA4C):
    def model_config(self):
        config = super().model_config()
        config["descriptor"] = {
            "type": "se_e2_a",
            "sel": [8],
            "rcut": 4.0,
            "rcut_smth": 3.5,
            "neuron": [4, 8],
            "axis_neuron": 2,
            "precision": "float64",
            "seed": 1,
        }
        return config
