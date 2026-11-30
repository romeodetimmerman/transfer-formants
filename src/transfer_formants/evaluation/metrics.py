"""
formant tracking error per broad phone class, as in shrem et al. (2022) table 1

every model produces per-utterance predictions on the hubert frame grid
score_predictions() pairs them with the aligned vtr targets and phone labels and reports mean absolute error in hz

only frames whose phone is in one of the six classes count: silence, stop closures and unlabelled frames are excluded because their vtr values are interpolated, not measured
"""

import csv
import json

import numpy as np

from ..data.alignment import align
from ..data.phones import PHONE_CLASSES, phone_class

CLASS_ORDER = ["vowels", "semivowels", "nasals", "fricatives", "affricates", "stops"]
FORMANTS = ["F1", "F2", "F3"]

assert set(CLASS_ORDER) == set(PHONE_CLASSES)


def score_predictions(predictions, vtr_root, timit_root):
    """
    per-class mae for a set of utterances

    predictions: {utt_id: array (T, 3)} on the hubert frame grid
    nan marks a frame where a tracker gave no value (classical trackers can do this) and is left out of that formant's mean, with the coverage reported

    returns {class: {"F1": mae, "F2": mae, "F3": mae, "n": frames, "coverage": [fraction of frames with a value per formant]}} plus "overall" over all speech frames
    """
    preds, targets, classes = [], [], []
    for utt_id, pred in predictions.items():
        frames = align(utt_id, vtr_root, timit_root)
        if pred.shape != frames.formants.shape:
            raise ValueError(
                f"{utt_id}: prediction shape {pred.shape}, targets {frames.formants.shape}"
            )
        preds.append(np.asarray(pred, dtype=np.float64))
        targets.append(frames.formants.astype(np.float64))
        classes.append(np.array([phone_class(p) for p in frames.phones], dtype=object))

    preds, targets = np.concatenate(preds), np.concatenate(targets)
    classes = np.concatenate(classes)
    abs_err = np.abs(preds - targets)  # nan where the tracker gave no value

    results = {}
    for name in CLASS_ORDER + ["overall"]:
        mask = classes != None if name == "overall" else classes == name  # noqa: E711
        err = abs_err[mask]
        valid = ~np.isnan(err)
        results[name] = {
            **{
                f: float(err[valid[:, j], j].mean()) if valid[:, j].any() else float("nan")
                for j, f in enumerate(FORMANTS)
            },
            "n": int(mask.sum()),
            "coverage": [float(c) for c in valid.mean(axis=0)] if mask.any() else [0.0] * 3,
        }
    return results


def load_references(path):
    """
    published results from a csv with columns system,class,F1,F2,F3: {system: {class: (F1, F2, F3)}}
    """
    with open(path) as f:
        rows = csv.DictReader(line for line in f if line.strip() and not line.startswith("#"))
        refs = {}
        for r in rows:
            if r["class"] not in CLASS_ORDER:
                raise ValueError(f"{path}: unknown phone class {r['class']!r}")
            refs.setdefault(r["system"], {})[r["class"]] = tuple(float(r[f]) for f in FORMANTS)
    return refs


def format_table(results, title, reference=None):
    """
    plain-text table; with reference ({class: (F1, F2, F3)}, one system from load_references)
    adds the published numbers next to ours
    """
    ref = reference
    head = f"{'class':<12}" + "".join(f"{f:>8}" for f in FORMANTS)
    if ref:
        head += "  |" + "".join(f"{f + ' ref':>9}" for f in FORMANTS)
    head += f"{'frames':>9}{'coverage':>10}"

    lines = [title, head, "-" * len(head)]
    for name in CLASS_ORDER + ["overall"]:
        r = results[name]
        if name == "overall":
            lines.append("-" * len(head))
        row = f"{name:<12}" + "".join(f"{r[f]:>8.1f}" for f in FORMANTS)
        if ref:
            row += "  |" + ("".join(f"{v:>9.0f}" for v in ref[name]) if name in ref else " " * 27)
        row += f"{r['n']:>9}{min(r['coverage']):>9.1%}"
        lines.append(row)
    return "\n".join(lines)


def save_results(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
