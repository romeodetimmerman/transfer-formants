"""
single command-line entry point: `transfer-formants <command> [options]`
"""

import argparse
import sys

from . import __version__
from .config import load_config

############
# commands #
############


def _cmd_info(args, config):
    """
    print the resolved configuration and check that the corpora are in place
    """
    print(f"transfer-formants {__version__}")
    print(f"config: {args.config}")
    print(f"seed:   {config.seed}")
    ok = True
    for name, path in (("vtr_root", config.data.vtr_root), ("timit_root", config.data.timit_root)):
        status = "found" if path.is_dir() else "MISSING"
        ok &= path.is_dir()
        print(f"{name:<11} {status:<8} {path}")
    return 0 if ok else 1


def _cmd_splits(args, config):
    """
    build speaker-disjoint train / val / test lists, check them, write them
    """
    from .data.splits import check_splits, describe_splits, make_splits, write_splits

    splits = make_splits(
        config.data.vtr_root,
        n_val_female=config.splits.val_female,
        n_val_male=config.splits.val_male,
        seed=config.seed,
    )
    check_splits(splits, config.data.vtr_root, config.data.timit_root)
    print("\n".join(describe_splits(splits)))
    try:
        written = write_splits(splits, config.splits.dir, force=args.force)
    except FileExistsError as e:
        print(f"error: {e}")
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


def _cmd_features(args, config):
    """
    check frame alignment for every utterance, then cache hubert hidden states
    """
    from .data.alignment import align
    from .data.splits import read_split
    from .features import cache_features, resolve_device

    utt_ids = [u for name in args.split for u in read_split(config.splits.dir, name)]

    # alignment raises on any utterance whose vtr track and audio disagree;
    # running it up front means a bad file fails before the slow extraction
    for utt_id in utt_ids:
        align(utt_id, config.data.vtr_root, config.data.timit_root)
    print(f"alignment ok for {len(utt_ids)} utterances ({', '.join(args.split)})")

    cache_features(
        utt_ids,
        config.data.vtr_root,
        config.data.timit_root,
        config.features.dir,
        config.model.hubert,
        resolve_device(config.device),
    )
    return 0


def _cmd_train(args, config):
    """
    train a head on cached features; selects the best epoch on val
    """
    from .evaluation.metrics import format_table, load_references
    from .training.trainer import train

    try:
        run_dir = train(config, head=args.head, layer=args.layer, name=args.name, force=args.force)
    except FileExistsError as e:
        print(f"error: {e}")
        return 1
    _print_metrics(run_dir, "val", format_table, load_references(config.references), None)
    return 0


def _cmd_evaluate(args, config):
    """
    score a trained run on val or test
    """
    from .evaluation.metrics import format_table, load_references
    from .training.trainer import evaluate_run

    run_dir = config.runs_dir / args.run if not args.run.startswith(("/", ".")) else args.run
    if args.split == "test":
        print("note: test is for the final evaluation only; use val for model selection\n")
    evaluate_run(run_dir, config, args.split)
    refs = load_references(config.references)
    _print_metrics(run_dir, args.split, format_table, refs, args.compare)
    return 0


def _print_metrics(run_dir, split, format_table, refs, compare):
    import json
    from pathlib import Path

    results = json.loads((Path(run_dir) / f"metrics_{split}.json").read_text())
    title = f"{Path(run_dir).name} on {split} — MAE (Hz)"
    print("\n" + format_table(results, title, reference=refs.get(compare) if compare else None))


##########
# parser #
##########


def build_parser():
    parser = argparse.ArgumentParser(
        prog="transfer-formants",
        description="formant tracking (F1/F2/F3) from HuBERT representations on VTR",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config yaml")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("info", help="show the resolved config and check data paths")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("splits", help="write speaker-disjoint train/val/test split files")
    p.add_argument("--force", action="store_true", help="overwrite existing split files")
    p.set_defaults(func=_cmd_splits)

    p = sub.add_parser("features", help="cache frozen HuBERT hidden states for the splits")
    p.add_argument(
        "--split", nargs="+", choices=["train", "val", "test"], default=["train", "val", "test"]
    )
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser("train", help="train a head on cached HuBERT features (selected on val)")
    p.add_argument("--head", choices=["mlp", "cnn"], help="overrides train.head")
    p.add_argument("--layer", help="hidden state 0-12 or 'all'; overrides train.layer")
    p.add_argument("--name", help="run folder name (default: <head>-L<layer>)")
    p.add_argument("--force", action="store_true", help="overwrite an existing run")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("evaluate", help="score a trained run on val or test")
    p.add_argument("run", help="run name under runs_dir, or a path")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument(
        "--compare", help="add a published system from the references file, e.g. shrem2022"
    )
    p.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    return args.func(args, config)


if __name__ == "__main__":
    sys.exit(main())
