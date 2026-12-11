import math
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

if torch.cuda.is_available():
    from litegs import data, render
    from litegs.arguments import OptimizationParams, PipelineParams
    from litegs.training.tailor import rgb_score
    from litegs.training.tailor.budgeted_growth import BudgetedGrowthController, make_growth_optimizer
    from litegs.training.tailor.primitive_selection import select_primitives
    from litegs.utils.statistic_helper import StatisticsHelperInst as stats
else:
    # LiteGS eagerly initializes its renderer. The retention rule itself also works on CPU.
    select_primitives = runpy.run_path(str(ROOT / "litegs/training/tailor/primitive_selection.py"))["select_primitives"]


class SelectionRuleTest(unittest.TestCase):
    def test_strict_threshold_and_stable_ties(self):
        threshold = 1.0861312095724554e-05
        scores = torch.full((256,), threshold, dtype=torch.float64)
        scores[-2] = math.nextafter(threshold, 0.0)
        scores[-1] = math.nextafter(threshold, math.inf)
        selection = select_primitives(scores)
        self.assertEqual((selection.threshold, selection.raw_count, selection.retained_count), (threshold, 1, 128))
        self.assertEqual(selection.keep_mask.nonzero().flatten().tolist(), [*range(127), 255])
        self.assertEqual(select_primitives(scores, 4).raw_count, 0)

    def test_floor_alignment_and_population_limit(self):
        for population, raw, kept in [(2560, 0, 256), (2561, 0, 384), (512, 256, 256),
                                      (512, 257, 384), (193, 192, 193), (31, 31, 31)]:
            with self.subTest(population=population, raw=raw):
                scores = torch.zeros(population)
                scores[:raw] = 1
                selected = select_primitives(scores, 0)
                self.assertEqual((selected.raw_count, selected.retained_count), (raw, kept))
                self.assertEqual(selected.keep_mask.tolist(), [True] * kept + [False] * (population - kept))

    def test_invalid_scores_and_scales(self):
        for values in ([], [[0]], [-1], [math.inf], [math.nan], [1j]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                select_primitives(torch.tensor(values))
        for scale in (-1, math.inf, math.nan):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                select_primitives(torch.ones(1), scale)


def training_fixture():
    cameras, frames = {}, []
    for i, (width, height) in enumerate(((24, 16), (16, 16), (24, 16))):
        cameras[i] = data.PinHoleCameraInfo(i, width, height, np.array([18., 18., width / 2, height / 2]))
        frame = data.ImageFrame(i, [1, 0, 0, 0], [0.1 * i, 0, 0], i, f"view{i}", "", np.empty((0, 2)))
        frame.image[1] = np.zeros((3, height, width), dtype=np.uint8)
        frames.append(frame)
    dataset = data.CameraFrameDataset(cameras, frames, 1, bDevice=False)
    rows = torch.arange(256, device="cuda", dtype=torch.float32)
    xyz = torch.stack(((rows % 16 - 7.5) / 16, (rows // 16 - 7.5) / 16, 2 + rows / 1024))
    scale = torch.full_like(xyz, math.log(0.08))
    rot = xyz.new_zeros(4, 256)
    rot[0] = 1
    tensors = (xyz, scale, rot, xyz.new_zeros(1, 3, 256), xyz.new_zeros(3, 3, 256), rows[None] / 256 - 1)
    parameters = tuple(torch.nn.Parameter(t.unflatten(-1, (2, 128))) for t in tensors)
    pipeline = PipelineParams.get_class_default_obj()
    pipeline.cluster_size, pipeline.tile_size, pipeline.sparse_grad = 128, (8, 16), True
    return parameters, dataset, pipeline


@unittest.skipUnless(torch.cuda.is_available(), "requires the LiteGS GPU rasterizer")
class FrozenSelectionTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(stats.__dict__.update, vars(stats).copy())
        stats.reset(2, 128, lambda epoch: True)
        stats.cached_sorted_tile_list = {}
        self.params, self.dataset, self.pipeline = training_fixture()

    def test_fixed_view_order_weights_and_repeated_ids(self):
        calls = []

        def tile_scores(parameters, bounds, view, projection, frustum, size, pipeline, degree):
            self.assertTrue(view.is_contiguous() and projection.is_contiguous())
            calls.append(size)
            return (torch.tensor([7, 5, 7], device="cuda"),
                    torch.tensor([1, 2, 3], dtype=torch.float64, device="cuda") * len(calls))

        weights = {"view2": 0.5, "view0": 0.25, "view1": 0.0}
        with patch.object(rgb_score, "_score_view", side_effect=tile_scores):
            scores = rgb_score.score_training_views(self.params, self.dataset, weights, self.pipeline, 1)
        self.assertEqual(calls, [(16, 24), (16, 16), (16, 24)])
        factor = (0.25 + 3 * 0.5) / math.sqrt(16 * 24)
        expected = torch.zeros(256, dtype=torch.float64, device="cuda")
        expected[5], expected[7] = 2 * factor, 4 * factor
        torch.testing.assert_close(scores, expected, rtol=1e-15, atol=0)
        for bad in ({"view0": 1}, dict(weights, view2=math.nan)):
            with self.assertRaises(ValueError):
                rgb_score.score_training_views(self.params, self.dataset, bad, self.pipeline, 1)

    def test_real_scoring_preserves_active_training_state(self):
        stats.cur_sample, stats.bStart = "training-frame", True
        stats.visible_count.fill_(19)
        mask = stats.compact_mask = torch.tensor([1], device="cuda")
        tiles = stats.cached_sorted_tile_list["training-frame"] = torch.zeros(4, dtype=torch.int32, device="cuda")
        self.params[0].grad = torch.ones_like(self.params[0])
        parameters = [p.detach().clone() for p in self.params]
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        weights = dict.fromkeys((f.name for f in self.dataset.frames), 1.)
        first = rgb_score.score_training_views(self.params, self.dataset, weights, self.pipeline, 1)
        native = rgb_score.litegs_fused
        cull = native.frustum_culling_aabb

        def reversed_chunks(*args):
            visible, n, ids = cull(*args)
            return visible, n, ids.sort(descending=True).values

        with patch.object(native, "frustum_culling_aabb", side_effect=reversed_chunks), \
                patch.object(native, "cull_compact_activate", wraps=native.cull_compact_activate) as activate:
            second = rgb_score.score_training_views(self.params, self.dataset, weights, self.pipeline, 1)
        for call in activate.call_args_list:
            self.assertEqual(call.args[1].tolist(), [0, 1])
        self.assertTrue((first > 0).any() and torch.equal(first, second))
        self.assertFalse(first.requires_grad)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state()))
        self.assertTrue(stats.bStart and (stats.visible_count == 19).all())
        self.assertEqual(stats.cur_sample, "training-frame")
        self.assertIs(stats.compact_mask, mask)
        self.assertIs(stats.cached_sorted_tile_list["training-frame"], tiles)
        self.assertTrue(all(torch.equal(p, old) for p, old in zip(self.params, parameters)))
        self.assertTrue((self.params[0].grad == 1).all() and all(p.grad is None for p in self.params[1:]))

    def test_fully_culled_training_views_score_zero(self):
        for planes in self.dataset.frustumplanes:
            planes[:] = [0, 0, 0, -1]
        weights = dict.fromkeys((f.name for f in self.dataset.frames), 1.)
        scores = rgb_score.score_training_views(self.params, self.dataset, weights, self.pipeline, 1)
        self.assertEqual(scores.dtype, torch.float64)
        self.assertEqual(scores.shape, (256,))
        self.assertEqual(scores.count_nonzero().item(), 0)

    def test_retention_preserves_adam_rows_and_can_refine(self):
        optimizer, scheduler = make_growth_optimizer(self.params, 1., OptimizationParams.get_class_default_obj(), self.pipeline)
        controller = BudgetedGrowthController(1., 256, 512, 150, clustered=True)
        rows = torch.arange(256, device="cuda")
        keep = rows % 2 == 1
        for p in self.params:
            moments = rows.to(p.dtype).reshape(2, 128).expand_as(p).clone()
            optimizer.state[p] = dict(step=torch.tensor(9.), exp_avg=moments, exp_avg_sq=moments+1)
        # Adam initializes groups lazily, e.g. before a higher SH degree first receives a gradient.
        del optimizer.state[self.params[4]]
        params, bounds, selection = controller.select_for_refinement(optimizer, keep.double())
        self.assertTrue(torch.equal(selection.keep_mask, keep))
        self.assertEqual(bounds[0].shape, (3, 1))
        self.assertEqual(stats.visible_count.shape, (1, 128))
        self.assertFalse(stats.is_statistics_enabled(150))
        for i, (old, new) in enumerate(zip(self.params, params)):
            self.assertTrue(torch.equal(old.flatten(-2)[..., keep], new.flatten(-2)))
            self.assertNotIn(old, optimizer.state)
            if i == 4:
                self.assertNotIn(new, optimizer.state)
            else:
                state = optimizer.state[new]
                self.assertEqual(state["step"].item(), 9)
                expected = rows[keep].to(new.dtype).expand_as(new)
                torch.testing.assert_close(state["exp_avg"], expected)
                torch.testing.assert_close(state["exp_avg_sq"], expected+1)

        view, projection, planes, target, _ = self.dataset[0]
        view, projection, planes = (torch.as_tensor(m, device="cuda").contiguous()[None] for m in (view, projection, planes))
        chunks, n, *active = render.render_preprocess(*bounds, planes, view, *params, None, None, self.pipeline, 1)
        image, _, _, _, visible = render.render(view, projection, *active, n*128, None, None, 1, target.shape[-2:], self.pipeline)
        before = params[-1].detach().clone()
        image.square().mean().backward()
        optimizer.step(chunks, n, visible)
        scheduler.step()
        self.assertTrue(torch.isfinite(image).all() and not torch.equal(before, params[-1]))
        self.assertIn("exp_avg", optimizer.state[params[4]])

    def test_all_kept_and_invalid_scores_preserve_optimizer_parameters(self):
        optimizer, _ = make_growth_optimizer(self.params, 1., OptimizationParams.get_class_default_obj(), self.pipeline)
        controller = BudgetedGrowthController(1., 256, 512, 150, clustered=True)
        with self.assertRaises(ValueError):
            controller.select_for_refinement(optimizer, torch.zeros(128))
        params, _, selection = controller.select_for_refinement(optimizer, torch.ones(256))
        self.assertTrue(selection.keep_mask.all())
        self.assertTrue(all(a is b for a, b in zip(self.params, params)))
        self.assertEqual(len(optimizer.state), 0)


if __name__ == "__main__":
    unittest.main()
