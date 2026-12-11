from pathlib import Path
import sys
import unittest

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if torch.cuda.is_available():
    import litegs_fused
    from litegs.training.tailor.rgb_score import rgb_score_tiles


def raster_forward(colors, opacities, tile, *, image_size=None, centers=None, precision=None,
                   ids=None, starts=None, tiles=None):
    n = len(colors)
    height, width = image_size or tile
    ids = torch.tensor([range(n) if ids is None else ids], device="cuda", dtype=torch.int32)
    starts = torch.tensor([[-1, 0, n] if starts is None else starts], device="cuda", dtype=torch.int32)
    if tiles is not None:
        tiles = torch.tensor([tiles], device="cuda", dtype=torch.int32)
    ndc = torch.zeros((1, 4, n), device="cuda")
    covariance = torch.zeros((1, 2, 2, n), device="cuda")
    if centers is not None:
        ndc[0, :2] = torch.tensor(centers, device="cuda").T
    if precision is not None:
        covariance[0] = torch.tensor(precision, device="cuda").permute(1, 2, 0)
    color = torch.tensor(colors, dtype=torch.float32, device="cuda").T.contiguous()[None]
    opacity = torch.tensor([opacities], dtype=torch.float32, device="cuda")
    _, trans, _, last, packed, _, _ = litegs_fused.rasterize_forward(
        ids, starts, ndc, covariance, color, opacity, tiles, height, width, *tile, False, False, False)
    return ids, starts, packed, tiles, trans, last


def removed_primitive_error(colors, alpha):
    """Render the full image and one image per omitted layer in float64."""
    colors = torch.tensor(colors, dtype=torch.float64)

    def composite(omit=None):
        image = torch.zeros((*alpha.shape[1:], 3), dtype=torch.float64)
        trans = torch.ones_like(alpha[0])
        for i, color in enumerate(colors):
            if i != omit:
                image += (trans * alpha[i])[..., None] * color
                trans = trans * (1 - alpha[i])
        return image

    full = composite()
    return torch.stack([(full - composite(i)).square().sum() for i in range(len(colors))])


@unittest.skipUnless(torch.cuda.is_available(), "requires the LiteGS GPU rasterizer")
class RgbScoreTest(unittest.TestCase):
    def test_removed_layers_across_tile_shapes(self):
        scenes = [
            ([[0.5, 0.5, 0.5]], [0.5]),
            ([[0.5, 0, 0], [0, 0, 1]], [0.5, 0.5]),
            ([[0.25, 0.5, 0.75], [0.5, 0.25, 0.5], [1, 0, 0.5]], [0.25, 0.5, 0.125]),
        ]
        for tile in ((8, 8), (8, 16), (12, 16), (16, 16)):
            for colors, opacities in scenes:
                with self.subTest(tile=tile, colors=colors):
                    buffers = raster_forward(colors, opacities, tile)
                    ids, scores = rgb_score_tiles(*buffers, tile)
                    alpha = torch.tensor(opacities, dtype=torch.float64)[:, None, None].expand(-1, *tile)
                    self.assertEqual(ids.tolist(), list(range(len(colors))))
                    torch.testing.assert_close(scores.cpu(), removed_primitive_error(colors, alpha), rtol=0, atol=1e-5)

    def test_opposing_channels_cancel_only_in_the_growth_score(self):
        tile = (8, 8)
        buffers = raster_forward([[0.5, 0, 0], [0, 0, 1]], [0.5, 0.5], tile)
        grad = torch.zeros((1, 3, *tile), device="cuda")
        projected = litegs_fused.rasterize_backward_with_pruning_score(
            *buffers, grad, None, None, None, *tile, *tile, False)[-1]
        _, rgb = rgb_score_tiles(*buffers, tile)
        self.assertEqual(projected[0, 0].item(), 0)
        self.assertEqual(rgb[0].item(), 8)

    def test_nonconstant_footprint_on_padded_edge_tile(self):
        tile, shape = (8, 8), (7, 6)
        colors = [[0.25, 1, 0.5], [0.5, 0, 0.75]]
        opacity = [0.5, 0.75]
        centers = [(0.0, 0.0), (0.25, -0.25)]
        precision = [[[0.25, 0.05], [0.05, 0.125]], [[0.1, 0.0], [0.0, 1.0]]]
        buffers = raster_forward(colors, opacity, tile, image_size=shape, centers=centers, precision=precision)
        _, scores = rgb_score_tiles(*buffers, tile)
        y, x = torch.meshgrid(*(torch.arange(s, dtype=torch.float64) for s in tile), indexing="ij")
        alpha = []
        for (cx, cy), ((a, b), (_, c)), base in zip(centers, precision, opacity):
            dx = x - ((cx + 1) * shape[1] / 2 - 0.5)
            dy = y - ((cy + 1) * shape[0] / 2 - 0.5)
            value = base * torch.exp(-0.5 * (a * dx.square() + 2 * b * dx * dy + c * dy.square()))
            alpha.append(torch.where(value >= 1/256, value, 0))
        expected = removed_primitive_error(colors, torch.stack(alpha))
        torch.testing.assert_close(scores.cpu(), expected, rtol=0.003, atol=1e-5)

    def test_opacity_cutoffs_and_occlusion(self):
        tile = (8, 8)
        colors = [[1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 1]]
        buffers = raster_forward(colors, [1/512, 1/256, 1.0, 1.0], tile)
        ids, scores = rgb_score_tiles(*buffers, tile)
        self.assertEqual(ids.tolist(), [1, 2, 3])
        alpha = torch.tensor([0, 1/256, 255/256, 255/256], dtype=torch.float64)[:, None, None].expand(-1, *tile)
        torch.testing.assert_close(scores.cpu(), removed_primitive_error(colors, alpha)[1:], rtol=0.003, atol=1e-5)
        opaque = raster_forward([[1, 0, 0], [0, 0, 1], [0, 1, 0]], [1.0, 1.0, 0.5], tile)
        self.assertEqual(rgb_score_tiles(*opaque, tile)[0].tolist(), [0, 1])

    def test_table_order_and_compacted_ids(self):
        tile = (8, 8)
        colors = [[1, 0, 0], [0, 0.5, 0], [0, 0, 0.25], [0.5, 0.5, 0.5], [1, 1, 1], [1, 1, 1]]
        opacity = [0.5, 0.25, 0.5, 0.125, 0.75, 0.75]
        # Slots 0 and 1 are padding. Tile 2 is empty and shares its start with tile 3.
        local_ids = [3, 0, 0, 1, 1, 3]
        table = [999, -1, *local_ids]
        starts = [0, 2, 4, 4, 6, 8]
        mapping = torch.tensor([5, 2, -999], device="cuda")
        expected = []
        for a, b in zip(local_ids[::2], local_ids[1::2]):
            alpha = torch.tensor([opacity[a], opacity[b]], dtype=torch.float64)[:, None, None].expand(-1, *tile)
            expected.append(removed_primitive_error([colors[a], colors[b]], alpha))
        expected = torch.cat(expected)
        for order, slots in [(None, list(range(6))), ([4, 1, 3], list(range(6))), ([4, 1], [0, 1, 4, 5])]:
            with self.subTest(order=order):
                buffers = raster_forward(colors, opacity, tile, image_size=(8, 32), ids=table, starts=starts, tiles=order)
                ids, scores = rgb_score_tiles(*buffers, tile)
                self.assertEqual(ids.tolist(), [local_ids[i] for i in slots])
                torch.testing.assert_close(scores.cpu(), expected[slots], rtol=0, atol=1e-5)
                global_ids, mapped = rgb_score_tiles(*buffers, tile, chunk_ids=mapping, chunk_size=2)
                torch.testing.assert_close(global_ids, mapping[ids // 2] * 2 + ids % 2)
                torch.testing.assert_close(mapped, scores, rtol=0, atol=0)

    def test_blank_view_has_no_contributions(self):
        tile = (8, 8)
        buffers = raster_forward([[1, 1, 1]], [1.0], tile, ids=[-1], starts=[0, -1, 1])
        ids, scores = rgb_score_tiles(*buffers, tile)
        self.assertEqual((ids.numel(), scores.numel()), (0, 0))
        self.assertEqual((ids.dtype, scores.dtype), (torch.int64, torch.float64))

    def test_empty_tile_does_not_score_its_neighbors_first_slot(self):
        tile = (8, 8)
        colors = [[1, 0, 0], [0, 1, 0]]
        # Tile 2 stores the end of tile 1. Its index also points to the first slot of tile 4.
        starts = [-1, 0, 1, -1, 1, 2]
        for selected, expected_ids in [([2], []), (None, [0, 1])]:
            with self.subTest(tiles=selected):
                buffers = raster_forward(colors, [0.5, 0.5], tile, image_size=(8, 32),
                                         starts=starts, tiles=selected)
                ids, scores = rgb_score_tiles(*buffers, tile)
                self.assertEqual(ids.tolist(), expected_ids)
                self.assertEqual(scores.tolist(), [16.0] * len(expected_ids))

    def test_empty_tile_order_and_mismatched_inputs(self):
        tile = (8, 8)
        ids, starts, packed, _, trans, last = raster_forward([[1, 1, 1]], [0.5], tile)
        empty = torch.empty((1, 0), dtype=torch.int32, device="cuda")
        self.assertEqual(rgb_score_tiles(ids, starts, packed, empty, trans, last, tile)[0].numel(), 0)
        with self.assertRaisesRegex(RuntimeError, "matching padded"):
            rgb_score_tiles(ids, starts, packed, None, trans, last[:, :, :-1], tile)
        with self.assertRaisesRegex(ValueError, "chunk ID"):
            rgb_score_tiles(ids, starts, packed, None, trans, last, tile, chunk_size=2)


if __name__ == "__main__":
    unittest.main()
