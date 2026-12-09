import litegs_fused
import torch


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
