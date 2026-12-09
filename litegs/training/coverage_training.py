from dataclasses import dataclass
import math
from pathlib import Path
import random

import litegs_fused
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..arguments import DensifyParams
from ..io_manager.colmap import load_pointcloud
from ..io_manager.colmap_observations import ObservationScene
from ..render.pruning_score import PruningScore
from ..render.rgb_score import score_training_views
from ..scene import cluster, create_gaussians
from ..utils.statistic_helper import StatisticsHelperInst
from .budgeted_growth import BudgetedGrowthController, make_growth_optimizer
from .view_coverage import compute_coverage


def _clear_tile_cache():
    # A later Python run can reuse image names at a different resolution.
    StatisticsHelperInst.cached_sorted_tile_list.clear()
    StatisticsHelperInst.cached_tiles_blend_count.clear()
    StatisticsHelperInst.cached_complex_tile.clear()
    StatisticsHelperInst.cur_sample = None


def configure(params, optimization, pipeline):
    """Validate the opt-in before opening a scene and seed its private camera stream."""
    if DensifyParams.has_fixed_target(params):
        raise ValueError("Omit --target_primitives when using --tailor to derive the budget from coverage")
    if pipeline.cluster_size != 128 or not pipeline.sparse_grad:
        raise ValueError("--tailor requires --cluster_size 128 and sparse_grad=True")
    if tuple(pipeline.tile_size) not in ((8, 8), (8, 16), (12, 16), (16, 16)):
        raise ValueError("--tailor requires a supported raster tile size, e.g. (8, 16)")
    if optimization.learnable_viewproj:
        raise ValueError("Omit --learnable_viewproj with --tailor to score the registered cameras")
    if not math.isfinite(params.tailor_threshold_scale) or params.tailor_threshold_scale < 0:
        raise ValueError("--tailor_threshold_scale must be finite and nonnegative")
    if not isinstance(params.seed, int) or not 0 <= params.seed < 2**63:
        raise ValueError("--seed must be an integer between 0 and 2**63-1")
    for operation in ("rasterize_backward_with_pruning_score", "rasterize_rgb_score"):
        if not hasattr(litegs_fused, operation):
            raise RuntimeError(f"--tailor needs {operation}. Rebuild with pip install ./litegs/submodules/gaussian_raster")

    random.seed(params.seed)
    np.random.seed(params.seed % 2**32)
    torch.manual_seed(params.seed)
    _clear_tile_cache()
    return torch.Generator().manual_seed(params.seed)


@dataclass
class _EpochPruningScores:
    totals: torch.Tensor

    def for_view(self, chunk_ids, valid_chunks):
        return PruningScore(self.totals, chunk_ids, valid_chunks)


class CoverageTraining:
    """Set up view coverage and drive growth and selection from the shared trainer."""

    def __init__(self, model, optimization, pipeline, params, save_checkpoint, start_checkpoint):
        self.generator = configure(params, optimization, pipeline)
        self.eval_generator = torch.Generator()
        self.model = model
        self.optimization = optimization
        self.pipeline = pipeline
        self.seed = params.seed
        self.threshold_scale = params.tailor_threshold_scale
        self.checkpoints = None
        if save_checkpoint or start_checkpoint is not None:
            from .coverage_checkpoint import CoverageCheckpoints
            self.checkpoints = CoverageCheckpoints(self, save_checkpoint, start_checkpoint)

    def load_scene(self, source, images):
        sparse = Path(source) / "sparse/0"
        if not any((sparse / name).is_file() for name in ("points3D.bin", "points3D.txt")):
            raise ValueError("--tailor needs COLMAP point tracks in sparse/0/points3D.bin or points3D.txt")
        try:
            self.scene = ObservationScene(source, images)
        except FileNotFoundError as error:
            raise ValueError("--tailor needs matching COLMAP cameras and images in sparse/0") from error
        xyz, color = load_pointcloud(source)
        return self.scene.cameras, self.scene.frames, xyz, color

    def measure(self, training_frames, test_frames):
        cached = (self.checkpoints.match_scene(self.scene, training_frames, test_frames, self.model.resolution)
                  if self.checkpoints else None)
        self.coverage = cached or compute_coverage(
            self.scene.training_observations(training_frames, test_frames, self.model.resolution))
        del self.scene

    def initialize(self, dataset, radius, xyz, color, total_epochs, frames_buffer):
        self.dataset = dataset
        self.total_epochs = total_epochs
        self.controller = BudgetedGrowthController(
            radius, len(xyz), self.coverage.exploration_cap, self.total_epochs, clustered=True)
        # Evaluation must not advance the generator that shuffles the training cameras.
        self.evaluation_loader = DataLoader(dataset, batch_size=1, generator=self.eval_generator)
        if self.checkpoints:
            self.checkpoints.prepare(self, xyz, color, frames_buffer)
            if self.checkpoints.saved is not None:
                return self.checkpoints.restore(self, radius)
        print(f"Coverage growth: views={len(dataset)} seed={self.seed} cap={self.coverage.exploration_cap} "
              f"boundary_epoch={self.controller.densify_params.densify_until} total_epochs={self.total_epochs}")
        parameters = create_gaussians(torch.tensor(xyz, dtype=torch.float32, device="cuda"),
                                      torch.tensor(color, dtype=torch.float32, device="cuda"), self.model.sh_degree)
        width = self.pipeline.cluster_size
        count = parameters[0].size(-1)
        if 0 < count < width // 2:
            # LiteGS pads from the last rows. A very small cloud needs more than one copy.
            rows = torch.arange(width, device=parameters[0].device) % count
            parameters = tuple(p.index_select(-1, rows) for p in parameters)
        # An aligned SfM cloud skips padding and may still have transposed strides.
        parameters = tuple(torch.nn.Parameter(p.contiguous()) for p in cluster.cluster_points(width, *parameters))
        optimizer, scheduler = make_growth_optimizer(parameters, radius, self.optimization, self.pipeline)
        return parameters, optimizer, scheduler, (0, 0, (None, None))

    def pruning_scores(self, epoch, opacity):
        if self.controller.is_soft_prune_epoch(epoch):
            return _EpochPruningScores(opacity.new_zeros(opacity.shape[-2:]))
        return None

    @torch.no_grad()
    def select(self, optimizer, scores, epoch, updates):
        parameters, bounds, selected = self.controller.select_for_refinement(optimizer, scores, self.threshold_scale)
        print(f"Coverage selection: epoch={epoch} updates={updates} teacher={scores.numel()} "
              f"threshold={selected.threshold} raw={selected.raw_count} aligned={selected.retained_count}")
        return parameters, bounds

    @torch.no_grad()
    def finish_epoch(self, optimizer, epoch, parameters, bounds, sh_degree, pruning, scheduler):
        boundary = self.controller.densify_params.densify_until
        if epoch < boundary:
            parameters = self.controller.step(optimizer, epoch, pruning.totals if pruning else None)
        elif epoch == boundary:
            scores = score_training_views(parameters, self.dataset, self.coverage.weights_by_filename, self.pipeline, sh_degree)
            if self.checkpoints and "teacher" in self.checkpoints.epochs:
                self.checkpoints.save(epoch, sh_degree, parameters, bounds, optimizer, scheduler, scores)
            parameters, bounds = self.select(optimizer, scores, epoch, scheduler.last_epoch)
        if self.checkpoints and epoch in self.checkpoints.epochs:
            self.checkpoints.save(epoch, sh_degree, parameters, bounds, optimizer, scheduler)
        if epoch == self.total_epochs - 1:
            print(f"Coverage finish: updates={scheduler.last_epoch} primitives={parameters[-1].numel()}")
            _clear_tile_cache()
        return parameters, bounds
