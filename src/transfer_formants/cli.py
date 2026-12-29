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
        seed=config.splits.seed,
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
        run_dir = train(
            config, head=args.head, layer=args.layer, name=args.name, force=args.force,
            seed=args.seed,
        )  # fmt: skip
    except FileExistsError as e:
        print(f"error: {e}")
        return 1
    _print_metrics(run_dir, "val", format_table, load_references(config.references), None)
    return 0


def _cmd_finetune(args, config):
    """
    lora fine-tuning of hubert with the same layer mixing and head as `train`
    """
    from .evaluation.metrics import format_table, load_references
    from .training.finetune import finetune

    try:
        run_dir = finetune(config, head=args.head, name=args.name, force=args.force, seed=args.seed)
    except FileExistsError as e:
        print(f"error: {e}")
        return 1
    _print_metrics(run_dir, "val", format_table, load_references(config.references), None)
    return 0


def _cmd_evaluate(args, config):
    """
    score a trained run on val or test
    """
    from pathlib import Path

    import torch

    from .evaluation.metrics import format_table, load_references

    run_dir = config.runs_dir / args.run if not args.run.startswith(("/", ".")) else args.run
    if args.split == "test":
        print("note: test is for the final evaluation only; use val for model selection\n")
    kind = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False).get(
        "kind", "frozen"
    )
    if kind == "finetune":
        from .training.finetune import evaluate_finetuned

        evaluate_finetuned(run_dir, config, args.split)
    else:
        from .training.trainer import evaluate_run

        evaluate_run(run_dir, config, args.split)
    refs = load_references(config.references)
    _print_metrics(run_dir, args.split, format_table, refs, args.compare)
    return 0


def _cmd_vds(args, config):
    """
    vowels / diphthongs / semivowels protocol of gowda et al. (2021) and
    kadiri et al. (2025); seed means; writes <runs_dir>/vds_<split>.csv
    """
    import csv

    from .data.splits import read_split
    from .evaluation.bootstrap import find_runs
    from .evaluation.predictions import load_predictions
    from .evaluation.vds import FORMANTS, GROUPS, frames, mean_over_seeds, score

    if args.split == "test":
        print("note: test is for the final evaluation only\n")
    ref = frames(read_split(config.splits.dir, args.split), config)

    rows = []
    head = f"{'configuration':<16}" + "".join(f"{c[:5]}/{w[:4]:<10}" for c, w in GROUPS)
    print(f"{args.split}: FEE (= MAE, Hz) F1/F2/F3, seed means")
    print(head)
    for name in args.names:
        runs = find_runs(config.runs_dir, name, args.split)
        res = mean_over_seeds(
            [score(load_predictions(r / f"predictions_{args.split}.npz"), ref) for r in runs]
        )
        cells = ["/".join(f"{x:.0f}" for x in res[g]["FEE"]) for g in GROUPS]
        print(f"{name:<16}" + "".join(f"{c:<16}" for c in cells))
        for (category, who), r in res.items():
            for metric in ("FEE", "FDR"):
                rows.append({
                    "configuration": name, "seeds": len(runs), "category": category,
                    "speakers": who, "metric": metric, "frames": r["n"],
                    **{f: round(v, 2) for f, v in zip(FORMANTS, r[metric], strict=True)},
                })  # fmt: skip

    out = config.runs_dir / f"vds_{args.split}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out} (FEE and FDR per category and speaker sex)")
    return 0


def _cmd_summarize(args, config):
    """
    seed mean ± sd and speaker-bootstrap intervals per configuration, plus paired differences; writes <runs_dir>/summary_<split>.csv
    """
    import csv

    from .data.splits import read_split
    from .evaluation.bootstrap import (
        find_runs,
        format_difference,
        format_summary,
        paired_difference,
        reference,
        resample_weights,
        speaker_sums,
        summarize_seeds,
        summary_rows,
    )
    from .evaluation.predictions import load_predictions

    if args.split == "test":
        print("note: test is for the final evaluation only\n")
    names = list(dict.fromkeys(args.names + [n for pair in (args.diff or []) for n in pair]))
    ref = reference(read_split(config.splits.dir, args.split), config)
    weights = resample_weights(len(ref.speakers), args.resamples)

    summaries = {}
    for name in names:
        runs = find_runs(config.runs_dir, name, args.split)
        sums = [
            speaker_sums(load_predictions(r / f"predictions_{args.split}.npz"), ref) for r in runs
        ]
        summaries[name] = summarize_seeds(sums, weights)

    title = (
        f"{args.split}: overall MAE (Hz), mean ±sd over seeds "
        f"[95% speaker bootstrap, {len(ref.speakers)} speakers, {args.resamples} resamples]"
    )
    print(format_summary(summaries, title))

    differences = {}
    for a, b in args.diff or []:
        differences[(a, b)] = paired_difference(summaries[a], summaries[b])
        print(format_difference(a, b, differences[(a, b)]))

    out = config.runs_dir / f"summary_{args.split}.csv"
    rows = summary_rows(summaries, differences)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out} (per class and formant)")
    return 0


def _print_metrics(run_dir, split, format_table, refs, compare):
    import json
    from pathlib import Path

    results = json.loads((Path(run_dir) / f"metrics_{split}.json").read_text())
    title = f"{Path(run_dir).name} on {split} — MAE (Hz)"
    print("\n" + format_table(results, title, reference=refs.get(compare) if compare else None))


def _cmd_praat(args, config):
    """
    praat burg baseline on one split; predictions and per-class mae are saved in <runs_dir>/praat/ like a model run
    """
    from .baselines.praat import run_praat
    from .data.splits import read_split
    from .evaluation.metrics import (
        format_table,
        load_references,
        save_results,
        score_predictions,
    )
    from .evaluation.predictions import save_predictions

    if args.split == "test":
        print("note: test is for the final evaluation only\n")
    predictions = run_praat(read_split(config.splits.dir, args.split), config)
    results = score_predictions(predictions, config.data.vtr_root, config.data.timit_root)
    out = config.runs_dir / "praat"
    save_predictions(predictions, out / f"predictions_{args.split}.npz")
    save_results(results, out / f"metrics_{args.split}.json")

    reference = load_references(config.references).get("praat")
    title = f"praat (ceiling by speaker sex) on {args.split} — MAE (Hz); ref = published Praat"
    print(format_table(results, title, reference=reference))
    print(f"\nwrote {out}")
    return 0


def _cmd_probe(args, config):
    """
    ridge probe on every frozen layer, penalty chosen by speaker-grouped cv on train
    """
    from .analysis.probe import run_probe

    if args.split == "test":
        print("note: test is for the final evaluation only\n")
    rows = run_probe(config, split=args.split)
    best = min(rows, key=lambda r: r["mean"])
    print(f"\nbest layer {best['layer']} (mean MAE {best['mean']:.1f} Hz); "
          f"wrote {config.runs_dir / 'probe'}")  # fmt: skip
    return 0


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
    p.add_argument("--seed", type=int, help="training seed; overrides seed in the config")
    p.add_argument("--name", help="run name before the seed suffix (default: <head>-<layer>)")
    p.add_argument("--force", action="store_true", help="overwrite an existing run")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("finetune", help="fine-tune HuBERT with LoRA (selected on val)")
    p.add_argument("--head", choices=["mlp", "cnn"], help="overrides train.head")
    p.add_argument("--seed", type=int, help="training seed; overrides seed in the config")
    p.add_argument("--name", help="run name before the seed suffix (default: lora-<head>)")
    p.add_argument("--force", action="store_true", help="overwrite an existing run")
    p.set_defaults(func=_cmd_finetune)

    p = sub.add_parser(
        "vds", help="vowel / diphthong / semivowel evaluation of Kadiri et al. (2025)"
    )
    p.add_argument("names", nargs="+", help="run names, without the -s<seed> suffix")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.set_defaults(func=_cmd_vds)

    p = sub.add_parser("summarize", help="seed spread + speaker-bootstrap intervals for runs")
    p.add_argument("names", nargs="*", default=[], help="run names, without the -s<seed> suffix")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument(
        "--diff", nargs=2, action="append", metavar=("A", "B"),
        help="paired difference A - B (repeatable)",
    )  # fmt: skip
    p.add_argument("--resamples", type=int, default=10000)
    p.set_defaults(func=_cmd_summarize)

    p = sub.add_parser("praat", help="run and score the Praat (Burg LPC) baseline on a split")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.set_defaults(func=_cmd_praat)

    p = sub.add_parser("probe", help="linear (ridge) probe of every frozen HuBERT layer")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.set_defaults(func=_cmd_probe)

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
