import math

import litegs_fused
import torch

from ...render import _project_and_bin, render_preprocess
from ...scene import cluster


@torch.no_grad()
def rgb_score_tiles(sorted_ids: torch.Tensor, tile_starts: torch.Tensor, packed_params: torch.Tensor,
                    tiles: torch.Tensor | None, transmittance: torch.Tensor, last_contributor: torch.Tensor,
                    tile_size: tuple[int, int], *, chunk_ids: torch.Tensor | None = None,
                    chunk_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return primitive IDs and float64 RGB leave-one-out contributions in binning-table order.

    Use the padded transmittance and contributor buffers from one raster forward.
    A primitive can occur in several tiles. For a compacted view, pass the visible
    chunk IDs in forward order and the number of primitives per chunk.
    """
    if sorted_ids.ndim != 2 or sorted_ids.size(0) != 1:
        raise ValueError("RGB scoring expects one view")
    if chunk_ids is None:
        if chunk_size is not None:
            raise ValueError("A chunk size requires chunk IDs")
    elif (chunk_size is None or chunk_size <= 0 or chunk_ids.ndim != 1 or chunk_ids.dtype != torch.int64
          or chunk_ids.device != sorted_ids.device or chunk_ids.numel() * chunk_size != packed_params.size(1)):
        raise ValueError("Expected one int64 chunk ID per packed chunk on the raster device")

    scores = litegs_fused.rasterize_rgb_score(sorted_ids, tile_starts, packed_params, tiles,
                                             transmittance, last_contributor, *tile_size)[0]
    # Unused binning slots can contain unspecified IDs. Filter before indexing the chunk map.
    active = scores != 0
    ids = sorted_ids[0, active].long()
    if chunk_ids is not None:
        ids = chunk_ids[ids // chunk_size] * chunk_size + ids % chunk_size
    return ids, scores[active].double()


def _score_view(parameters, bounds, view, projection, frustum, image_size, pipeline, sh_degree):
    chunks, count, xyz, scale, rot, color, opacity = render_preprocess(
        *bounds, frustum, view, *parameters, None, None, pipeline, sh_degree, frozen=True)
    valid_length = count * pipeline.cluster_size if count is not None else None
    ids, starts, ndc, inv_cov, _ = _project_and_bin(
        view, projection, xyz, scale, rot, opacity, valid_length, None, None,
        image_size, pipeline.tile_size, collect_statistics=False)
    _, trans, _, last, packed, _, _ = litegs_fused.rasterize_forward(
        ids, starts, ndc, inv_cov, color, opacity, None, *image_size, *pipeline.tile_size, False, False, False)
    return rgb_score_tiles(ids, starts, packed, None, trans, last, pipeline.tile_size,
                           chunk_ids=chunks, chunk_size=pipeline.cluster_size if chunks is not None else None)


@torch.no_grad()
def score_training_views(parameters, dataset, weights_by_filename, pipeline, sh_degree) -> torch.Tensor:
    """Accumulate frozen RGB scores in dataset order, weighted by coverage and loaded image size."""
    names = [frame.name for frame in dataset.frames]
    if not names or len(set(names)) != len(names) or set(names) != weights_by_filename.keys():
        raise ValueError("RGB scoring needs one coverage weight per training frame")
    if any(not math.isfinite(w) or w < 0 for w in weights_by_filename.values()):
        raise ValueError("Coverage weights must be finite and nonnegative")
    xyz, scale, rot = parameters[:3]
    bounds = (cluster.get_cluster_AABB(xyz, scale.exp(), torch.nn.functional.normalize(rot, dim=0))
              if pipeline.cluster_size else (None, None))
    scores = xyz.new_zeros(parameters[-1].numel(), dtype=torch.float64)

    for index, frame in enumerate(dataset.frames):
        # Native projection reads contiguous, batched matrices. The training loader normally stacks them.
        matrices = (frame.get_viewmatrix(), dataset.cameras[frame.camera_id].get_project_matrix(),
                    dataset.frustumplanes[index])
        view, projection, planes = (torch.as_tensor(m, device=xyz.device).contiguous().unsqueeze(0) for m in matrices)
        height, width = frame.load_image(dataset.downsample).shape[-2:]
        ids, tiles = _score_view(parameters, bounds, view, projection, planes, (height, width), pipeline, sh_degree)
        if ids.numel():
            # Keep bin order within each primitive. Each reduced ID then writes a distinct score.
            ids, order = ids.sort(stable=True)
            unique, counts = ids.unique_consecutive(return_counts=True)
            per_view = torch.segment_reduce(tiles[order], "sum", lengths=counts)
            factor = weights_by_filename[frame.name] / math.sqrt(width * height)
            scores[unique] += per_view * factor
    return scores
