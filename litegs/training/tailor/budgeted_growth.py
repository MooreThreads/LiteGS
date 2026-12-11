"""Grow toward the exploration cap computed from training-view coverage."""

from copy import copy
import math

import torch

from ...arguments import DensifyParams
from ...scene import cluster
from ...utils.statistic_helper import StatisticsHelperInst
from ..densify import DensityControllerTamingGS
from ..optimizer import get_optimizer
from .primitive_selection import select_primitives


_SOFT_KEEP_RATIO = 0.60


def make_growth_optimizer(parameters, scene_extent, optimization, pipeline):
    """Decay positions over the requested iterations and train higher-order SH at 1/20 rate."""
    settings = copy(optimization)
    settings.position_lr_max_steps = settings.iterations
    return get_optimizer(*parameters, scene_extent, settings, pipeline, sh_rest_lr_divisor=20.0)


def _weighted_sample(weights, count):
    if not weights.any():
        return weights.new_empty((0,), dtype=torch.long)
    if weights.numel() <= 2**24:
        return torch.multinomial(weights, count, replacement=False)
    # Above the multinomial category limit, Gumbel top-k samples without replacement.
    uniform = torch.rand_like(weights).clamp_(1e-12, 1.0 - 1e-12)
    keys = weights.log() - (-uniform.log()).log()
    return keys.topk(count, sorted=False).indices


class BudgetedGrowthController(DensityControllerTamingGS):
    """Schedule growth and soft pruning in complete training epochs."""

    def __init__(self, scene_extent: float, initial_count: int, exploration_cap: int,
                 total_epochs: int, *, clustered: bool):
        if initial_count <= 0 or exploration_cap <= 0:
            raise ValueError("Budgeted growth needs a positive initial count and exploration cap")
        if total_epochs < 5:
            raise ValueError("Increase --iterations to allow at least five complete training epochs")

        params = DensifyParams.get_class_default_obj()
        params.target_primitives = exploration_cap
        params.percent_dense = 0.001
        params.opacity_reset_mode = "decay"

        scale = total_epochs / 150
        scaled_interval = max(1, round(5 * scale))
        params.densification_interval = min(5, scaled_interval)
        params.densify_from = max(1, round(3 * scale))
        params.opacity_reset_interval = max(1, round(10 * scale))
        opacity_cycles = int(total_epochs * 0.8 / params.opacity_reset_interval)
        params.densify_until = opacity_cycles * params.opacity_reset_interval + 1
        if not params.densify_from < params.densify_until < total_epochs - 1:
            raise ValueError("Increase --iterations to allow complete epochs for growth, consolidation and refinement")

        self.soft_prune_from = max(params.densify_from + 1, round(13 * scale))
        # Soft pruning must fall on both the reference five-epoch grid and the scaled grid.
        self.soft_prune_interval = math.lcm(5, scaled_interval)
        super().__init__(scene_extent, params, clustered, initial_count)

    def is_soft_prune_epoch(self, epoch: int) -> bool:
        return (self.is_densify_actived(epoch) and epoch >= self.soft_prune_from
                and epoch % self.soft_prune_interval == 0)

    def needs_statistics(self, epoch: int) -> bool:
        return self.is_densify_actived(epoch) or epoch == self.densify_params.densify_until

    def is_opacity_epoch(self, epoch: int) -> bool:
        params = self.densify_params
        return params.densify_from <= epoch < params.densify_until and epoch % params.opacity_reset_interval == 0

    def is_reorder_epoch(self, epoch: int) -> bool:
        """Spatial reordering starts one epoch out of phase and continues through refinement."""
        return (epoch - 1) % self.densify_params.densification_interval == 0

    @torch.no_grad()
    def select_for_refinement(self, optimizer, scores: torch.Tensor, threshold_scale: float = 1.0):
        """Apply the frozen scores in teacher order and rebuild the retained model's bounds."""
        parameters = self._get_params_from_optimizer(optimizer)
        if not self.bCluster or parameters[0].size(-1) != 128:
            raise ValueError("Refinement selection requires 128-wide primitive chunks")
        if scores.numel() != parameters[-1].numel():
            raise ValueError("Expected one RGB score per teacher primitive")
        selection = select_primitives(scores, threshold_scale)
        if selection.retained_count < scores.numel():
            self._prune_optimizer(selection.keep_mask.to(parameters[0].device), optimizer)
            parameters = self._get_params_from_optimizer(optimizer)
        xyz, scale, rot = parameters[:3]
        bounds = cluster.get_cluster_AABB(xyz, scale.exp(), torch.nn.functional.normalize(rot, dim=0))
        StatisticsHelperInst.reset(xyz.size(-2), xyz.size(-1), lambda epoch: False)
        return parameters, bounds, selection

    def _sample_parents(self, score, target_count, scale, opacity, epoch):
        population = score.numel()
        survivors = _SOFT_KEEP_RATIO * population if self.is_soft_prune_epoch(epoch) else population
        budget = min(max(int(target_count - survivors), 1), population)
        return _weighted_sample(score.reshape(-1), budget)

    def _parent_keep_mask(self, scores, opacity):
        count = opacity.numel()
        if (scores is None or scores.device != opacity.device
                or scores.shape not in ((count,), opacity.shape[1:])):
            raise ValueError("Soft pruning needs one score per pre-growth primitive on the optimizer device")
        scores = scores.reshape(-1)
        keep_count = max(1, int(_SOFT_KEEP_RATIO * count))
        keep = torch.zeros_like(scores, dtype=torch.bool)
        keep[scores.topk(keep_count, sorted=False).indices] = True
        if self.bCluster:
            remainder = (count - keep_count) % opacity.size(-1)
            if remainder:
                # Remove whole chunks' worth of rows, taking removals in source order.
                keep[(~keep).nonzero(as_tuple=True)[0][-remainder:]] = True
        return keep

    @torch.no_grad()
    def step(self, optimizer, epoch: int, scores: torch.Tensor | None = None):
        grow = self.is_densify_actived(epoch)
        decay = self.is_opacity_epoch(epoch)
        if grow:
            keep = None
            if self.is_soft_prune_epoch(epoch):
                opacity = self._get_params_from_optimizer(optimizer)[-1]
                keep = self._parent_keep_mask(scores, opacity)
            sampled_parents = self.split_and_clone(optimizer, epoch)
            if sampled_parents and keep is not None:
                # The scores address the old order. Every appended child survives this prune.
                opacity = self._get_params_from_optimizer(optimizer)[-1]
                children = keep.new_ones(opacity.numel() - keep.numel())
                self._prune_optimizer(torch.cat((keep, children)), optimizer)
        if decay:
            self.reset_opacity(optimizer, epoch)
        parameters = self._get_params_from_optimizer(optimizer)
        if grow or decay:
            xyz = parameters[0]
            StatisticsHelperInst.reset(xyz.size(-2), xyz.size(-1), self.needs_statistics)
            torch.cuda.empty_cache()
        return parameters
