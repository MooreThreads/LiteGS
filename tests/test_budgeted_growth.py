from pathlib import Path
import sys
import unittest

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if torch.cuda.is_available():
    from litegs.arguments import DensifyParams, OptimizationParams, PipelineParams
    from litegs.training.tailor.budgeted_growth import BudgetedGrowthController, _weighted_sample, make_growth_optimizer
    from litegs.training.optimizer import get_optimizer
    from litegs.utils.statistic_helper import StatisticsHelperInst


def make_parameters(count, chunk_size=0):
    rows = torch.arange(count, device="cuda", dtype=torch.float32)
    xyz = torch.stack((rows, -rows, rows + 1))
    scale = (1 + rows % 2).log().repeat(3, 1)
    rot = torch.zeros(4, count, device="cuda")
    rot[0] = 1
    tensors = [xyz, scale, rot, rows.repeat(1, 3, 1), rows.repeat(3, 3, 1), rows.new_zeros((1, count))]
    if chunk_size:
        tensors = [t.unflatten(-1, (-1, chunk_size)) for t in tensors]
    return [torch.nn.Parameter(t) for t in tensors]


def growth_fixture(count, chunk_size=0):
    params = make_parameters(count, chunk_size)
    pipeline = PipelineParams.get_class_default_obj()
    pipeline.cluster_size = chunk_size
    opt, _ = make_growth_optimizer(params, 1000, OptimizationParams.get_class_default_obj(), pipeline)
    for p in params:
        moment = torch.arange(1, p.numel() + 1, device=p.device, dtype=p.dtype).view_as(p)
        opt.state[p] = dict(step=torch.tensor(7.0), exp_avg=moment, exp_avg_sq=moment.square())
    # Unit fragment counts and zero means give parent weights proportional to 1..N.
    rows = torch.arange(1, count + 1, device="cuda", dtype=torch.float32)
    StatisticsHelperInst.reset(count // (chunk_size or count), chunk_size or count, lambda epoch: True)
    counts = torch.ones_like(rows, dtype=torch.int32)
    StatisticsHelperInst.update_mean_std("fragment_err", torch.zeros_like(rows), 2 * rows, counts)
    return opt, params


@unittest.skipUnless(torch.cuda.is_available(), "requires a LiteGS GPU installation")
class BudgetedGrowthTest(unittest.TestCase):
    def test_epoch_clocks(self):
        controller = BudgetedGrowthController(1, 16, 64, 117, clustered=True)
        epochs = range(117)
        self.assertEqual(controller.densify_params.densify_until, 89)
        self.assertEqual(list(filter(controller.is_densify_actived, epochs)), list(range(4, 89, 4)))
        self.assertEqual(list(filter(controller.is_soft_prune_epoch, epochs)), [20, 40, 60, 80])
        self.assertEqual(list(filter(controller.is_opacity_epoch, epochs)), list(range(8, 89, 8)))
        self.assertEqual(list(filter(controller.is_reorder_epoch, epochs)), list(range(1, 117, 4)))
        with self.assertRaises(ValueError):
            BudgetedGrowthController(1, 16, 64, 5, clustered=True)

    def test_soft_prune_retains_children_and_matching_adam_rows(self):
        opt, params = growth_fixture(16, 4)
        moments = [{key: opt.state[p][key].flatten(-2).clone() for key in ("exp_avg", "exp_avg_sq")}
                   for p in params]
        controller = BudgetedGrowthController(1000, 14, 90, 150, clustered=True)
        rows = torch.arange(16, device="cuda")
        scores = (rows * 5 % 16).float().view(4, 4)
        # Nine rows win by score. Only the first four of the seven losers can be removed.
        retained = rows[[2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15]]
        torch.manual_seed(4114)
        selected = torch.multinomial((rows + 1).float() * 0.25, 12, replacement=False)
        children = torch.cat((selected[selected % 2 == 1], selected[selected % 2 == 0]))
        torch.manual_seed(4114)
        result = controller.step(opt, 15, scores)
        ids = result[3][0, 0].flatten().long()
        self.assertTrue(torch.equal(ids, torch.cat((retained, children))))
        for old, new, previous in zip(params, result, moments):
            torch.testing.assert_close(new.flatten(-2)[..., :12], old.flatten(-2)[..., retained])
            self.assertNotIn(old, opt.state)
            state = opt.state[new]
            self.assertEqual(state["step"].item(), 7)
            for key, moment in previous.items():
                actual = state[key].flatten(-2)
                torch.testing.assert_close(actual[..., :12], moment[..., retained])
                self.assertEqual(actual[..., 12:].count_nonzero().item(), 0)

    def test_growth_with_only_clones_or_only_splits(self):
        for size in (1.0, 2.0):
            with self.subTest(size=size):
                opt, params = growth_fixture(8)
                with torch.no_grad():
                    params[1].fill_(size).log_()
                controller = BudgetedGrowthController(1000, 8, 480, 150, clustered=False)
                xyz, scale, _, sh_0, _, _ = controller.step(opt, 5)
                parents = sh_0[0, 0, 8:].long()
                self.assertEqual(parents.sort().values.tolist(), list(range(8)))
                expected_scale = size if size == 1 else size / 1.6
                torch.testing.assert_close(scale[:, 8:].exp(), torch.full_like(scale[:, 8:], expected_scale))
                if size == 1:
                    torch.testing.assert_close(xyz[:, 8:], params[0][:, parents])

    def test_subchunk_budget_and_invalid_scores(self):
        opt, params = growth_fixture(8, 4)
        controller = BudgetedGrowthController(1000, 8, 4, 150, clustered=True)
        for scores in (None, torch.zeros(7, device="cuda")):
            with self.assertRaisesRegex(ValueError, "pre-growth"):
                controller.step(opt, 15, scores)
            self.assertTrue(all(p in opt.state for p in params))
        result = controller.step(opt, 5)
        for old, new in zip(params, result):
            torch.testing.assert_close(new, old)

    def test_zero_weights_skip_growth_and_soft_pruning(self):
        controller = BudgetedGrowthController(1000, 16, 90, 150, clustered=True)
        for epoch, opacity in ((5, 0.5), (15, 0.5), (20, 0.25)):
            with self.subTest(epoch=epoch):
                opt, params = growth_fixture(16, 4)
                StatisticsHelperInst.mean_and_std["fragment_err"].square_sum.zero_()
                result = controller.step(opt, epoch, params[-1].new_zeros(16))
                self.assertTrue(all(old is new for old, new in zip(params, result)))
                torch.testing.assert_close(result[-1].sigmoid(), torch.full_like(result[-1], opacity))
                self.assertEqual(len(opt.state), 0 if epoch == 20 else len(params))
                self.assertIsNone(StatisticsHelperInst.get_var("fragment_err"))

    def test_opacity_clock_and_end_of_growth(self):
        opt, params = growth_fixture(8, 4)
        with torch.no_grad():
            params[-1][..., 0] = -10
        expected = (0.5 * params[-1].sigmoid()).clamp_min(1 / 128)
        controller = BudgetedGrowthController(1000, 8, 64, 130, clustered=True)
        opacity = controller.step(opt, 9)[-1]
        torch.testing.assert_close(opacity.sigmoid(), expected)
        self.assertEqual(len(opt.state), 0)
        for epoch in (100, 105, 108):
            result = controller.step(opt, epoch)
            self.assertTrue(all(before is after for before, after in zip(params, result)))
            torch.testing.assert_close(result[-1].sigmoid(), expected)

    def test_learning_rates_and_stock_defaults(self):
        settings = OptimizationParams.get_class_default_obj()
        settings.iterations = 600
        pipeline = PipelineParams.get_class_default_obj()
        params = make_parameters(8, 4)
        growth, schedule = make_growth_optimizer(params, 1, settings, pipeline)
        stock, stock_schedule = get_optimizer(*params, 1, settings, pipeline)

        def rates(opt):
            return {group["name"]: group["lr"] for group in opt.param_groups}

        self.assertEqual(schedule.max_epochs, 600)
        self.assertEqual(stock_schedule.max_epochs, 30000)
        self.assertEqual(rates(growth), {**rates(stock), "sh_rest": settings.feature_lr / 20})
        self.assertEqual(rates(stock)["sh_rest"], settings.feature_lr / 10)
        self.assertEqual(DensifyParams.percent_dense, 0.01)

    def test_sampling_above_multinomial_limit(self):
        weights = torch.zeros(2**24 + 1, device="cuda")
        self.assertEqual(_weighted_sample(weights, 8).numel(), 0)
        weights[-8:] = 1
        selected = _weighted_sample(weights, 8)
        self.assertEqual(selected.sort().values.tolist(), list(range(weights.numel() - 8, weights.numel())))


if __name__ == "__main__":
    unittest.main()
