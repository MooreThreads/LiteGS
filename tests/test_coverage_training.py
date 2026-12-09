from argparse import ArgumentParser
import json
from pathlib import Path
import random
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

if torch.cuda.is_available():
    from litegs import config, data, training
    from litegs.arguments import DensifyParams
    from litegs.training.tailor import coverage_checkpoint, coverage_training
    from litegs.training.tailor.primitive_selection import select_primitives
else:
    DensifyParams = runpy.run_path(str(ROOT / "litegs/arguments.py"))["DensifyParams"]


def _write_scene(root):
    sparse = root / "sparse/0"
    sparse.mkdir(parents=True)
    (root / "images").mkdir()
    (sparse / "cameras.txt").write_text("1 PINHOLE 32 32 30 30 16 16\n")
    names = [f"{i}.png" for i in range(4)]
    points = np.random.default_rng(7).uniform((-.6, -.6, 2), (.6, .6, 3), size=(128, 3))
    point_records = []
    for row, (x, y, z) in enumerate(points):
        track = " ".join(f"{i+1} {row}" for i in range(4))
        point_records.append(f"{row+1} {x} {y} {z} 128 96 64 0 {track}\n")
    (sparse / "points3D.txt").write_text("".join(point_records))
    features = " ".join(f"16 16 {i+1}" for i in range(len(points)))
    records = []
    for index, name in enumerate(names):
        Image.new("RGB", (32, 32), (64, 96, 128)).save(root / "images" / name)
        records.append(f"{index+1} 1 0 0 0 {index*.1} 0 0 1 {name}\n{features}\n")
    (sparse / "images.txt").write_text("".join(records))
    (root / "train_test_split.json").write_text(json.dumps({"train": names[:3], "test": names[3:]}))
    return names


class CoverageArgumentsTest(unittest.TestCase):
    def test_omitted_and_explicit_numeric_budget(self):
        defaults = DensifyParams.get_class_default_obj()
        parser = ArgumentParser()
        DensifyParams.add_cmdline_arg(defaults, parser)
        ordinary = DensifyParams.extract(parser.parse_args([]))
        self.assertFalse(ordinary.tailor)
        self.assertEqual(ordinary.target_primitives, 1_000_000)
        self.assertFalse(DensifyParams.has_fixed_target(ordinary))
        enabled = DensifyParams.extract(parser.parse_args(["--tailor", "--seed", "42", "--tailor_threshold_scale", "4"]))
        self.assertEqual((enabled.tailor, enabled.seed, enabled.tailor_threshold_scale), (True, 42, 4.0))
        self.assertFalse(DensifyParams.has_fixed_target(enabled))
        for target in (128, 1_000_000):
            explicit = DensifyParams.extract(parser.parse_args(["--tailor", "--target_primitives", str(target)]))
            self.assertTrue(DensifyParams.has_fixed_target(explicit))
            defaults.target_primitives = target
            self.assertTrue(DensifyParams.has_fixed_target(defaults))


@unittest.skipUnless(torch.cuda.is_available(), "LiteGS training needs a CUDA or ROCm device")
class CoverageTrainingTest(unittest.TestCase):
    def test_invalid_combinations_fail_before_reading_the_scene(self):
        lp, op, pp, dp = config.get_default_arg()
        dp.tailor = True
        for obj, key, value, message in (
            (dp, "target_primitives", 1_000_000, "target_primitives"),
            (pp, "cluster_size", 64, "cluster_size"),
            (pp, "sparse_grad", False, "sparse_grad"),
            (op, "learnable_viewproj", True, "learnable_viewproj"),
            (dp, "tailor_threshold_scale", float("nan"), "threshold_scale"),
            (dp, "seed", -1, "seed"),
        ):
            with self.subTest(key=key), patch.object(obj, key, value), self.assertRaisesRegex(ValueError, message):
                training.start(lp, op, pp, dp)
        for kwargs in ({"save_checkpoint": ["unknown"]}, {"start_checkpoint": "missing-checkpoint.pth"}):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                training.start(lp, op, pp, dp, **kwargs)
        with TemporaryDirectory() as source, self.assertRaisesRegex(ValueError, "points3D"):
            lp.source_path = source
            training.start(lp, op, pp, dp)

    def test_seed_and_camera_generator(self):
        _, op, pp, dp = config.get_default_arg()
        def sample():
            generator = coverage_training.configure(dp, op, pp)
            first = torch.randperm(19, generator=generator)
            values = (random.random(), np.random.rand(), torch.rand(()).item(), torch.rand((), device="cuda").item())
            torch.rand(100)
            return first.tolist(), values, torch.randperm(19, generator=generator).tolist()
        self.assertEqual(sample(), sample())
        original = sample()
        dp.seed += 1
        self.assertNotEqual(original, sample())

    def test_boundary_and_finish_ply_from_aligned_sfm(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            names = _write_scene(root)
            sparse = root / "sparse/0"

            lp, op, pp, dp = config.get_default_arg()
            lp.source_path, lp.model_path, lp.eval = str(root), str(root / "model"), True
            op.iterations, dp.tailor = 53, True  # 17 complete epochs of three views.
            epochs = []
            finish = coverage_training.CoverageTraining.finish_epoch

            def record(run, optimizer, epoch, parameters, bounds, degree, totals, scheduler):
                if epoch == 0:
                    self.assertTrue(all(p.is_contiguous() for p in parameters))
                result, bounds = finish(run, optimizer, epoch, parameters, bounds, degree, totals, scheduler)
                epochs.append((scheduler.last_epoch, result[-1].numel(), id(optimizer)))
                return result, bounds

            with patch.object(coverage_training.CoverageTraining, "finish_epoch", record), \
                 patch.object(coverage_training.BudgetedGrowthController, "step", autospec=True,
                              side_effect=coverage_training.BudgetedGrowthController.step) as density, \
                 patch.object(coverage_training, "score_training_views", wraps=coverage_training.score_training_views) as scoring:
                training.start(lp, op, pp, dp, test_epochs=[1], save_ply=[14])
            scoring.assert_called_once()
            self.assertEqual([f.name for f in scoring.call_args.args[1].frames], names[:3])
            self.assertFalse(coverage_training.StatisticsHelperInst.cached_sorted_tile_list)
            self.assertEqual([call.args[2] for call in density.call_args_list], list(range(14)))
            self.assertEqual([updates for updates, _, _ in epochs], list(range(3, 52, 3)))
            self.assertEqual(len({opt for _, _, opt in epochs}), 1)
            count = epochs[14][1]
            self.assertEqual(count % 128, 0)
            self.assertTrue(all(n == count for _, n, _ in epochs[14:]))
            for directory in ("iteration_14", "finish"):
                ply = PlyData.read(root / "model/point_cloud" / directory / "point_cloud.ply")
                self.assertEqual(ply["vertex"].count, count)

            # A second Python run uses every view, including the previous holdout.
            lp.eval, op.iterations = False, 60
            initial_ply = sparse / "points3D.ply"
            vertices = PlyData.read(initial_ply, mmap=False)["vertex"].data[:40]
            PlyData([PlyElement.describe(vertices, "vertex")]).write(initial_ply)
            with patch.object(coverage_training, "score_training_views", wraps=coverage_training.score_training_views) as scoring:
                training.start(lp, op, pp, dp)
            self.assertEqual([f.name for f in scoring.call_args.args[1].frames], names)
            op.iterations = 12
            with self.assertRaisesRegex(ValueError, "iterations"):
                training.start(lp, op, pp, dp)


@unittest.skipUnless(torch.cuda.is_available(), "LiteGS training needs a CUDA or ROCm device")
class CoverageCheckpointTest(unittest.TestCase):
    @classmethod
    def train(cls, output, *, checkpoint=None, epochs=(), source=None, scale=1.0):
        lp, op, pp, dp = config.get_default_arg()
        lp.source_path, lp.model_path, lp.eval = str(source or cls.scene), str(output), True
        op.iterations, dp.tailor, dp.tailor_threshold_scale = 53, True, scale
        visits = []
        get_view = data.CameraFrameDataset.__getitem__

        def visit(dataset, index):
            visits.append(dataset.frames[index].name)
            return get_view(dataset, index)

        with patch.object(data.CameraFrameDataset, "__getitem__", visit):
            training.start(lp, op, pp, dp, save_checkpoint=epochs, start_checkpoint=checkpoint)
        return visits

    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.scene = cls.root / "scene"
        _write_scene(cls.scene)
        cls.original = cls.root / "original"
        with patch.object(coverage_training, "score_training_views", wraps=coverage_training.score_training_views) as score:
            cls.original_visits = cls.train(cls.original, epochs=[0, 13, 14, 15, 16, "teacher"])
            score.assert_called_once()

    def test_numeric_resume_restores_state_and_camera_order(self):
        restore = coverage_checkpoint.CoverageCheckpoints.restore
        for epoch in (0, 13, 14, 15, 16):
            with self.subTest(epoch=epoch):
                source = self.original / f"chkpnt{epoch}.pth"
                state = torch.load(source, map_location="cpu", weights_only=True)

                def inspect(checkpoints, run, radius):
                    result = restore(checkpoints, run, radius)
                    _, optimizer, scheduler, (next_epoch, degree, bounds) = result
                    self.assertEqual((next_epoch, degree, scheduler.last_epoch), (epoch + 1, state["sh_degree"], 3 * (epoch + 1)))
                    self.assertTrue(optimizer.bCluster)
                    for group, saved in zip(optimizer.param_groups, state["optimizer"]["param_groups"]):
                        p = group["params"][0]
                        self.assertTrue(torch.equal(p.cpu(), state["parameters"][group["name"]]))
                        moments = state["optimizer"]["state"].get(saved["params"][0])
                        if moments is None:
                            # Opacity decay clears Adam state until the next training update.
                            self.assertNotIn(p, optimizer.state)
                        else:
                            for key in ("step", "exp_avg", "exp_avg_sq"):
                                self.assertTrue(torch.equal(optimizer.state[p][key].cpu(), moments[key]))
                    for bound, saved in zip(bounds, state["bounds"]):
                        self.assertTrue(torch.equal(bound.cpu(), saved))
                    for key, saved in state["feedback"].items():
                        self.assertTrue(torch.equal(getattr(checkpoints.frames, key), saved))
                    if state["phase"] != "complete":
                        for key, cache in state["tiles"].items():
                            actual = getattr(coverage_training.StatisticsHelperInst, key)
                            self.assertEqual(actual.keys(), cache.keys())
                            for name, value in cache.items():
                                self.assertTrue(torch.equal(actual[name].cpu(), value))
                    self.assertEqual(random.getstate(), state["python_rng"])
                    self.assertEqual(np.random.get_state()[1].tolist(), state["numpy_rng"][1])
                    self.assertTrue(torch.equal(torch.get_rng_state(), state["torch_rng"]))
                    self.assertTrue(torch.equal(torch.cuda.get_rng_state(), state["cuda_rng"]))
                    for generator, saved in zip(checkpoints.generators, state["generators"]):
                        self.assertTrue(torch.equal(generator.get_state(), saved))
                    return result

                output = self.root / f"epoch-{epoch}"
                with patch.object(coverage_checkpoint.CoverageCheckpoints, "restore", inspect), \
                     patch.object(coverage_training, "score_training_views", wraps=coverage_training.score_training_views) as score:
                    visits = self.train(output, checkpoint=source)
                self.assertEqual(visits, self.original_visits[3 * (epoch + 1):])
                self.assertEqual(score.call_count, int(epoch < 14))
                final = Path("point_cloud/finish/point_cloud.ply")
                self.assertTrue((output / final).is_file())
                if epoch == 16:
                    self.assertEqual((output / final).read_bytes(), (self.original / final).read_bytes())

    def test_one_teacher_supports_two_lambda_values(self):
        teacher_path = self.original / "teacher.pth"
        teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
        masks = []
        for scale in (1, 4):
            output = self.root / f"scale-{scale}"
            with patch.object(coverage_training, "score_training_views", side_effect=AssertionError("rescored teacher")), \
                 patch.object(coverage_training, "compute_coverage", side_effect=AssertionError("recomputed coverage")), \
                 patch.object(coverage_training.BudgetedGrowthController, "step", side_effect=AssertionError("repeated growth")):
                visits = self.train(output, checkpoint=teacher_path, epochs=[14], scale=scale)
            self.assertEqual(visits, self.original_visits[45:])
            selected = torch.load(output / "chkpnt14.pth", map_location="cpu", weights_only=True)
            mask = select_primitives(teacher["scores"], scale).keep_mask
            masks.append(mask)
            self.assertEqual(selected["phase"], "refinement")
            self.assertEqual(selected["scheduler"], teacher["scheduler"])
            for group in teacher["optimizer"]["param_groups"]:
                name, index = group["name"], group["params"][0]
                before = teacher["parameters"][name].flatten(-2)
                self.assertTrue(torch.equal(before[..., mask], selected["parameters"][name].flatten(-2)))
                for key in ("exp_avg", "exp_avg_sq"):
                    moments = teacher["optimizer"]["state"][index][key].flatten(-2)
                    retained = selected["optimizer"]["state"][index][key].flatten(-2)
                    self.assertTrue(torch.equal(moments[..., mask], retained))
            count = PlyData.read(output / "point_cloud/finish/point_cloud.ply")["vertex"].count
            self.assertEqual(count, int(mask.sum()))
        self.assertFalse((masks[1] & ~masks[0]).any())

    def test_incompatible_or_interrupted_resume_preserves_outputs(self):
        teacher = self.original / "teacher.pth"
        output = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "teacher.pth"):
            self.train(output, checkpoint=self.original / "chkpnt15.pth", scale=4)
        changed = self.root / "changed-scene"
        shutil.copytree(self.scene, changed)
        (changed / "train_test_split.json").write_text(json.dumps({"train": ["1.png", "2.png", "3.png"], "test": ["0.png"]}))
        with self.assertRaisesRegex(ValueError, "split"):
            self.train(output, checkpoint=teacher, source=changed)
        state = torch.load(teacher, map_location="cpu", weights_only=True)
        state["scores"][0] += 1
        damaged = self.root / "damaged.pth"
        torch.save(state, damaged)
        with self.assertRaisesRegex(ValueError, "order"):
            self.train(output, checkpoint=damaged)
        with patch.object(coverage_training, "score_training_views", side_effect=RuntimeError("scoring interrupted")), \
             self.assertRaisesRegex(RuntimeError, "scoring interrupted"):
            self.train(output, checkpoint=self.original / "chkpnt13.pth", epochs=["teacher"])
        self.assertFalse(output.exists())

        def interrupt(state, file):
            file.write(b"partial")
            raise OSError("interrupted write")

        original = teacher.read_bytes()
        with patch.object(torch, "save", interrupt), self.assertRaisesRegex(OSError, "interrupted write"):
            coverage_checkpoint._write_atomic(teacher, {})
        self.assertEqual(teacher.read_bytes(), original)
        self.assertFalse(list(self.original.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
