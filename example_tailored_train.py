"""Train a coverage-sized model or retune a saved teacher."""

from argparse import ArgumentParser, ArgumentTypeError

from litegs import arguments, config, training
from litegs.training.tailor.coverage_checkpoint import checkpoint_defaults


def checkpoint_epoch(value):
    if value == "teacher":
        return value
    try:
        return int(value)
    except ValueError:
        raise ArgumentTypeError("expected an integer epoch or 'teacher'") from None


def main(argv=None):
    parser = ArgumentParser(description=__doc__, epilog=(
        "Retune a teacher: python example_tailored_train.py --start_checkpoint RUN/teacher.pth -m COMPACT --lambda-scale 4"))
    lp, op, pp, dp = config.get_default_arg()
    arguments.ModelParams.add_cmdline_arg(lp, parser)
    arguments.OptimizationParams.add_cmdline_arg(op, parser)
    arguments.PipelineParams.add_cmdline_arg(pp, parser)
    parser.add_argument("--seed", type=int, default=dp.seed)
    parser.add_argument("--lambda-scale", "--tailor_threshold_scale", dest="tailor_threshold_scale", metavar="FACTOR", type=float,
                        default=dp.tailor_threshold_scale, help="Multiply the selection threshold lambda (1 = default, 4 = compact).")
    parser.add_argument("--checkpoint_epochs", metavar="EPOCH", type=checkpoint_epoch, nargs="+", default=[],
                        help="Save after these epochs. Include 'teacher' to write a reusable scored teacher.pth before selection.")
    parser.add_argument("--start_checkpoint", help="Resume a numeric checkpoint or retune a teacher. Saved scene and training settings are reused.")
    parser.add_argument("--save_epochs", nargs="+", type=int, default=[])
    parser.add_argument("--test_epochs", nargs="+", type=int, default=[])
    args = parser.parse_args(argv)
    if args.start_checkpoint:
        try:
            parser.set_defaults(**checkpoint_defaults(args.start_checkpoint, vars(args)))
        except ValueError as error:
            parser.error(str(error))
        args = parser.parse_args(argv)

    dp.tailor, dp.seed, dp.tailor_threshold_scale = True, args.seed, args.tailor_threshold_scale
    try:
        training.start(arguments.ModelParams.extract(args), arguments.OptimizationParams.extract(args),
                       arguments.PipelineParams.extract(args), dp, test_epochs=args.test_epochs, save_ply=args.save_epochs,
                       save_checkpoint=args.checkpoint_epochs, start_checkpoint=args.start_checkpoint)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
