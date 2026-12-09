from dataclasses import dataclass

import litegs_fused
import torch


@dataclass(frozen=True)
class PruningScore:
    """Accumulate one render's backward score into an epoch's float32 totals.

    For clustered renders, pass totals shaped [chunks, chunk_size] and the
    chunk IDs and valid count returned by render_preprocess for this view.
    For unclustered renders, pass a flat vector of primitive totals.
    """

    totals: torch.Tensor
    chunk_ids: torch.Tensor | None = None
    valid_chunks: torch.Tensor | None = None

    def __post_init__(self):
        if self.totals.dtype != torch.float32 or not self.totals.is_contiguous():
            raise ValueError("Pruning totals must be contiguous float32")
        if self.chunk_ids is None:
            if self.totals.ndim != 1 or self.valid_chunks is not None:
                raise ValueError("Unclustered pruning needs flat totals and no chunk count")
            return
        ids = self.chunk_ids
        if self.totals.ndim != 2 or ids.ndim != 1 or ids.dtype != torch.int64 or not ids.is_contiguous():
            raise ValueError("Clustered pruning needs a matrix of totals and a contiguous int64 vector of chunk IDs")
        if ids.device != self.totals.device:
            raise ValueError("Chunk IDs and pruning totals must share a device")
        count = self.valid_chunks
        if count is not None and (count.numel() != 1 or count.dtype != torch.int32 or count.device != ids.device):
            raise ValueError("The valid chunk count must be one int32 on the totals device")

    def rasterize_backward(self, *args):
        *gradients, scores = litegs_fused.rasterize_backward_with_pruning_score(*args)
        self.accumulate(scores)
        return gradients

    @torch.no_grad()
    def accumulate(self, scores):
        if scores.device != self.totals.device:
            raise ValueError("Pruning scores and totals must share a device")
        scores = scores[0] if scores.size(0) == 1 else scores.sum(dim=0)
        if self.chunk_ids is None:
            self.totals.add_(scores.view_as(self.totals))
        elif self.chunk_ids.numel():
            chunks = scores.view(self.chunk_ids.numel(), self.totals.size(1))
            if self.valid_chunks is None:
                self.totals.index_add_(0, self.chunk_ids, chunks)
            else:
                # The allocated tail may contain invalid IDs. The device count bounds the scatter.
                litegs_fused.gpu_driven_pipeline_sparse_op(self.totals.unsqueeze(0), chunks.unsqueeze(0),
                                                          self.chunk_ids, self.valid_chunks, "add")
