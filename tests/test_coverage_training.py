from argparse import ArgumentParser
import json
from pathlib import Path
import random
import runpy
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
    from litegs import config, training
    from litegs.arguments import DensifyParams
    from litegs.training import coverage_training
else:
    DensifyParams = runpy.run_path(str(ROOT / "litegs/arguments.py"))["DensifyParams"]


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
        for kwargs in ({"save_checkpoint": [1]}, {"start_checkpoint": "teacher.pth"}):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                training.start(lp, op, pp, dp, **kwargs)
        with TemporaryDirectory() as source, self.assertRaisesRegex(ValueError, "points3D"):
            lp.source_path = source
            training.start(lp, op, pp, dp)

    def test_seed_and_camera_generator(self):
        _, op, pp, dp = config.get_default_arg()
        def sample():
            generator = coverage_training.configure(dp, op, pp, [], None)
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

            lp, op, pp, dp = config.get_default_arg()
            lp.source_path, lp.model_path, lp.eval = str(root), str(root / "model"), True
            op.iterations, dp.tailor = 53, True  # 17 complete epochs of three views.
            epochs = []
            finish = coverage_training.CoverageTraining.finish_epoch

            def record(run, optimizer, epoch, parameters, bounds, degree, totals, updates):
                if epoch == 0:
                    self.assertTrue(all(p.is_contiguous() for p in parameters))
                result, bounds = finish(run, optimizer, epoch, parameters, bounds, degree, totals, updates)
                epochs.append((updates, result[-1].numel(), id(optimizer)))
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


if __name__ == "__main__":
    unittest.main()
