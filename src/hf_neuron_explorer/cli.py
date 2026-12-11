import argparse
from pathlib import Path


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(prog="hfne")
    commands = parser.add_subparsers(dest="command", required=True)
    sweep = commands.add_parser(
        "sweep", help="Run or resume a layer experiment and rank completed units"
    )
    sweep.add_argument("--model", required=True)
    sweep.add_argument("--revision")
    sweep.add_argument("--layer", type=int, required=True)
    sweep.add_argument(
        "--neurons",
        default="all",
        help="all, random:N (reference seeded subset), or comma-separated IDs and inclusive ranges",
    )
    sweep.add_argument("--controls", type=positive, default=256)
    sweep.add_argument(
        "--control-rng",
        choices=["lyra", "gne"],
        default="lyra",
        help="Match the reference experiment's seeded Gaussian directions",
    )
    sweep.add_argument("--seed", type=int, default=0)
    sweep.add_argument(
        "--design",
        type=Path,
        help="JSON prompt strings and fixed [prompt ID, relative dose] conditions; defaults to main_rel",
    )
    sweep.add_argument("--max-tokens", type=positive, default=256)
    sweep.add_argument("--top-k", type=positive, default=5)
    sweep.add_argument("--batch-size", type=positive, default=64)
    calib = sweep.add_mutually_exclusive_group()
    calib.add_argument(
        "--median", type=float, help="Known residual-norm median for this layer"
    )
    calib.add_argument(
        "--corpus", type=Path, help="Calibration texts, one context per line"
    )
    sweep.add_argument("--out", required=True, type=Path)
    score = commands.add_parser(
        "rank", help="Recompute scores from complete saved rollouts"
    )
    score.add_argument("db", type=Path)
    ui = commands.add_parser(
        "serve", help="Open a local explorer for a saved experiment"
    )
    ui.add_argument("db", type=Path)
    ui.add_argument(
        "--also",
        action="append",
        type=Path,
        default=[],
        help="Additional layer sweep from the same checkpoint (repeatable)",
    )
    ui.add_argument(
        "--lyra-atlas",
        "--atlas",
        type=Path,
        help="Published Qwen3.5 atlas or a checkpoint-matched directory assembled by hfne-atlas",
    )
    ui.add_argument(
        "--corpus-index",
        type=Path,
        help="FineFineWeb activation index for this checkpoint",
    )
    ui.add_argument(
        "--depth-dir",
        type=Path,
        help="Read additional completed L*.db layer sweeps, preferring explicitly selected runs",
    )
    ui.add_argument("--port", type=positive, default=8791)
    ui.add_argument(
        "--study",
        action="append",
        default=[],
        metavar="NAME=DB",
        help="Alternative experiment under /studies/NAME/; reports progress until ranked (repeatable)",
    )
    ui.add_argument(
        "--survey",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Named multi-layer study of L*.db files under /studies/NAME/ (repeatable)",
    )
    ui.add_argument(
        "--geometry-dir",
        type=Path,
        help="Checkpoint-matched connection or write-layout cache to use alongside a lens atlas",
    )
    ui.add_argument(
        "--transport-dir",
        type=Path,
        help="Qwen3.5-4B R/J++ release directory for live FP32 transport lenses",
    )
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn

        from .studies import study_arg, survey_app

        uvicorn.run(
            survey_app(
                args.db,
                args.also,
                args.lyra_atlas,
                args.corpus_index,
                args.port,
                args.depth_dir,
                args.transport_dir,
                args.geometry_dir,
                variants=[study_arg(v) for v in args.study],
                surveys=[study_arg(v) for v in args.survey],
            ),
            host="127.0.0.1",
            port=args.port,
        )
    elif args.command == "rank":
        from .rank import rank
        from .store import Store

        store = Store(args.db)
        try:
            rank(store)
            for row in store.ranked()[:20]:
                print(
                    f"{row['neuron']:6}  {row['mass']:8.3f}  {row['null_pct']:6.1%}  "
                    + ", ".join(w for w, _, _ in row["words"][:5])
                )
        finally:
            store.close()
    else:
        from .sweep import run

        run(args)


if __name__ == "__main__":
    main()
