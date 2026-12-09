from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if torch.cuda.is_available():
    import litegs_fused
    from litegs import render
    from litegs.training.tailor.pruning_score import PruningScore
    from litegs.utils.wrapper import GaussiansRasterFunc


def raster_inputs(colors, opacities, tile=(8, 8), precision=0.0):
    n = len(colors)
    ids = torch.arange(n, device="cuda", dtype=torch.int32)[None]
    starts = torch.tensor([[-1, 0, n]], device="cuda", dtype=torch.int32)
    ndc = torch.zeros((1, 4, n), device="cuda")
    cov = torch.zeros((1, 2, 2, n), device="cuda")
    cov[:, 0, 0] = cov[:, 1, 1] = precision
    color = torch.tensor(colors, dtype=torch.float32, device="cuda").T[None].contiguous().requires_grad_()
    opacity = torch.tensor([opacities], dtype=torch.float32, device="cuda")
    return ids, starts, ndc, cov, color, opacity, None, *tile, *tile


def constant_footprint_scores(colors, opacities, pixels):
    scores = []
    for i, opacity in enumerate(opacities):
        behind = [0.0, 0.0, 0.0]
        for j in reversed(range(i + 1, len(opacities))):
            behind = [opacities[j] * c + (1 - opacities[j]) * b for c, b in zip(colors[j], behind)]
        transmittance = 1.0
        for a in opacities[:i]:
            transmittance *= 1 - a
        projected = transmittance * sum(c - b for c, b in zip(colors[i], behind))
        scores.append(pixels * (opacity * projected) ** 2)
    return torch.tensor(scores, device="cuda")


@unittest.skipUnless(torch.cuda.is_available(), "requires the GPU rasterizer")
class PruningScoreTest(unittest.TestCase):
    def test_suffix_color_and_channel_cancellation(self):
        colors = [[0.5, 0, 0], [0, 0, 1]]
        opacities = [0.5, 0.5]
        for tile in ((8, 8), (8, 16), (12, 16), (16, 16)):
            with self.subTest(tile=tile):
                args = raster_inputs(colors, opacities, tile)
                image, trans, _, last, packed, _, _ = litegs_fused.rasterize_forward(*args, False, False, False)
                backward = (*args[:2], packed, None, trans, last, torch.zeros_like(image),
                            None, None, None, *tile, *tile, False)
                plain = litegs_fused.rasterize_backward(*backward)
                scored = litegs_fused.rasterize_backward_with_pruning_score(*backward)
                self.assertEqual((len(plain), len(scored)), (6, 7))
                for ordinary, collected in zip(plain, scored):
                    torch.testing.assert_close(ordinary, collected, rtol=0, atol=0)
                expected = constant_footprint_scores(colors, opacities, tile[0] * tile[1])
                torch.testing.assert_close(scored[-1][0], expected, rtol=0, atol=0)
                self.assertEqual(expected[0].item(), 0)
                self.assertGreater(expected[1].item(), 0)

    def test_weight_uses_primitive_opacity_across_the_footprint(self):
        args = raster_inputs([[0.5, 0.5, 0.5]], [0.5], precision=0.12)
        totals = torch.zeros(1, device="cuda")
        image = GaussiansRasterFunc.apply(*args, False, False, PruningScore(totals))[0]
        self.assertGreater((image.max() - image.min()).item(), 0.1)
        image.sum().backward()
        # All 64 pixels see this primitive against black. Its base opacity is 0.5.
        torch.testing.assert_close(totals, torch.tensor([36.0], device="cuda"), rtol=0.003, atol=0)

    def test_each_backward_uses_its_own_chunk_mapping(self):
        colors = [[1, 0, 0], [0, 0.5, 0], [0, 0, 0.25], [0.5, 0.5, 0.5]]
        opacities = [0.5, 0.25, 0.5, 0.125]
        args = raster_inputs(colors, opacities)
        totals = torch.zeros((4, 2), device="cuda")
        def draw(ids, count=None):
            ids = torch.tensor(ids, device="cuda", dtype=torch.int64)
            valid = None if count is None else torch.tensor([count], device="cuda", dtype=torch.int32)
            return GaussiansRasterFunc.apply(*args, False, False, PruningScore(totals, ids, valid))[0]

        first = draw([2, 0])
        second = draw([0, 999], 1)
        empty = draw([-1, 999], 0)
        ordinary = GaussiansRasterFunc.apply(*args, False, False)[0]
        for image in (ordinary, empty, second, first):
            image.sum().backward()
        compact = constant_footprint_scores(colors, opacities, 64).view(2, 2)
        zero = torch.zeros_like(compact[0])
        expected = torch.stack([compact[1] + compact[0], zero, compact[0], zero])
        torch.testing.assert_close(totals, expected, rtol=0.003, atol=0)

    def test_render_collects_only_when_requested(self):
        pp = SimpleNamespace(tile_size=(8, 8), enable_transmitance=False, enable_depth=False)
        camera = torch.eye(4, device="cuda")[None]
        xyz = torch.tensor([[0.0], [0.0], [2.0], [1.0]], device="cuda")
        scale = torch.full((3, 1), 0.4, device="cuda")
        rotation = torch.tensor([[1.0], [0.0], [0.0], [0.0]], device="cuda")
        color = torch.full((1, 3, 1), 0.5, device="cuda", requires_grad=True)
        opacity = torch.full((1, 1), 0.5, device="cuda")
        args = (camera, camera, xyz, scale, rotation, color, opacity, None, None, None, 0, (8, 8), pp)
        totals = torch.zeros(1, device="cuda")
        scored = render.render(*args, pruning_score=PruningScore(totals))[0]
        ordinary = render.render(*args)[0]
        torch.testing.assert_close(scored, ordinary, rtol=0, atol=0)
        ordinary_grad = torch.autograd.grad(ordinary.sum(), color)[0]
        self.assertEqual(totals.item(), 0)
        scored_grad = torch.autograd.grad(scored.sum(), color)[0]
        self.assertGreater(totals.item(), 0)
        torch.testing.assert_close(scored_grad, ordinary_grad, rtol=0, atol=0)

    def test_render_with_no_visible_chunks(self):
        pp = SimpleNamespace(cluster_size=128, sparse_grad=True, tile_size=(8, 8),
                             enable_transmitance=False, enable_depth=False)
        def zeros(*shape):
            return torch.zeros(shape, device="cuda")

        xyz = zeros(3, 1, 128)
        rotation = zeros(4, 1, 128)
        rotation[0] = 1
        camera = torch.eye(4, device="cuda")[None]
        planes = zeros(1, 6, 4)
        planes[0, 0] = torch.tensor([1, 0, 0, -10], device="cuda")
        ids, count, *activated = render.render_preprocess(
            zeros(3, 1), zeros(3, 1), planes, camera, xyz, zeros(3, 1, 128), rotation,
            zeros(1, 3, 1, 128), zeros(3, 3, 1, 128), zeros(1, 1, 128), None, None, pp, 0)
        self.assertEqual(count.item(), 0)
        activated[3].requires_grad_()
        totals = torch.ones((1, 128), device="cuda")
        image, _, _, _, visible = render.render(
            camera, camera, *activated, count * 128, None, None, 0, (8, 8), pp,
            pruning_score=PruningScore(totals, ids, count))
        image.sum().backward()
        self.assertEqual(image.count_nonzero().item(), 0)
        self.assertEqual(visible.count_nonzero().item(), 0)
        torch.testing.assert_close(totals, torch.ones_like(totals))


if __name__ == "__main__":
    unittest.main()
