"""
uncertainty of the evaluation numbers

two sources are reported separately
  - training randomness: the same configuration trained with several seeds (mean and standard deviation over seeds)
  - evaluation sampling: the val / test speakers are a small sample (24 each)
    a speaker-level bootstrap resamples speakers with replacement and recomputes the frame-weighted mae, with several seeds
    each resample averages the per-seed mae, so the interval describes the seed-averaged result
    comparisons use a paired bootstrap (both systems scored on the same resampled speakers), giving 95% percentile intervals for the differences
"""

from dataclasses import dataclass

import numpy as np

from ..data.alignment import align
from ..data.corpus import speaker
from ..data.phones import phone_class
from .metrics import CLASS_ORDER

GROUPS = CLASS_ORDER + ["overall"]
COLUMNS = ["F1", "F2", "F3", "mean"]


@dataclass
class Reference:
    """aligned targets and phone classes for one split, plus speaker index per utterance"""

    targets: dict  # utt_id -> (T, 3)
    classes: dict  # utt_id -> (T,) class name or None
    speaker_of: dict  # utt_id -> speaker index
    speakers: list


def reference(utt_ids, config):
    speakers = sorted({speaker(u) for u in utt_ids})
    index = {s: i for i, s in enumerate(speakers)}
    targets, classes = {}, {}
    for u in utt_ids:
        frames = align(u, config.data.vtr_root, config.data.timit_root)
        targets[u] = frames.formants.astype(np.float64)
        classes[u] = np.array([phone_class(p) for p in frames.phones], dtype=object)
    return Reference(targets, classes, {u: index[speaker(u)] for u in utt_ids}, speakers)


def speaker_sums(predictions, ref):
    """
    per-speaker absolute-error sums and frame counts: two arrays (S, G, 3), G = six classes + overall
    nan predictions count as missing for that formant
    """
    if set(predictions) != set(ref.targets):
        raise ValueError("predictions do not cover exactly the utterances of this split")
    S, G = len(ref.speakers), len(GROUPS)
    sums, counts = np.zeros((S, G, 3)), np.zeros((S, G, 3))
    for u, pred in predictions.items():
        err = np.abs(np.asarray(pred, dtype=np.float64) - ref.targets[u])
        valid = ~np.isnan(err)
        cls = ref.classes[u]
        s = ref.speaker_of[u]
        for g, name in enumerate(GROUPS):
            m = cls != None if name == "overall" else cls == name  # noqa: E711
            sums[s, g] += np.where(valid[m], err[m], 0.0).sum(0)
            counts[s, g] += valid[m].sum(0)
    return sums, counts


def resample_weights(n_speakers, n_resamples, seed=0):
    """
    (B, S): how often each speaker is drawn in each bootstrap resample
    """
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_speakers, np.full(n_speakers, 1 / n_speakers), size=n_resamples)


def _mae(sums, counts, weights=None):
    """
    (G, 4) without weights, (B, G, 4) with: F1, F2, F3 and their mean
    """
    if weights is None:
        m = sums.sum(0) / counts.sum(0)
    else:
        S = sums.shape[0]
        m = (weights @ sums.reshape(S, -1)) / (weights @ counts.reshape(S, -1))
        m = m.reshape(len(weights), *sums.shape[1:])
    return np.concatenate([m, m.mean(-1, keepdims=True)], axis=-1)


def summarize_seeds(runs, weights):
    """
    runs: list of (sums, counts), one per seed of one configuration

    returns dict with arrays (G, 4): "mean" (seed-averaged mae), "sd" (over seeds; nan for one seed), "low" / "high" (bootstrap 95% interval), plus "boot" (B, G, 4) for paired comparisons
    """
    point = np.stack([_mae(s, c) for s, c in runs])  # (R, G, 4)
    boot = np.stack([_mae(s, c, weights) for s, c in runs]).mean(0)  # (B, G, 4)
    return {
        "mean": point.mean(0),
        "sd": point.std(0, ddof=1) if len(runs) > 1 else np.full(point.shape[1:], np.nan),
        "low": np.percentile(boot, 2.5, axis=0),
        "high": np.percentile(boot, 97.5, axis=0),
        "boot": boot,
        "n_seeds": len(runs),
    }


def paired_difference(a, b):
    """
    a - b for two summaries made with the same resample weights: (G, 4) arrays "diff", "low", "high", and "p_below_zero" (share of resamples where a < b)
    """
    d = a["boot"] - b["boot"]
    return {
        "diff": a["mean"] - b["mean"],
        "low": np.percentile(d, 2.5, axis=0),
        "high": np.percentile(d, 97.5, axis=0),
        "p_below_zero": (d < 0).mean(0),
    }


#############
# reporting #
#############


def find_runs(runs_dir, name, split):
    """
    a configuration's runs: <name>-s<seed> folders with predictions for the split, or <name> itself if it is a single run folder
    """
    single = runs_dir / name / f"predictions_{split}.npz"
    if single.exists():
        return [runs_dir / name]
    found = sorted(
        p for p in runs_dir.glob(f"{name}-s*") if (p / f"predictions_{split}.npz").exists()
    )
    if not found:
        raise FileNotFoundError(f"no runs named {name} or {name}-s<seed> with {split} predictions")
    return found


def _cell(mean, sd, low, high):
    spread = "" if np.isnan(sd) else f"±{sd:.1f}"
    return f"{mean:.1f}{spread} [{low:.1f}, {high:.1f}]"


def format_summary(summaries, title):
    """
    one row per configuration: overall mae per formant, mean ± sd over seeds, bootstrap 95% interval in brackets
    """
    g = GROUPS.index("overall")
    width = 26
    head = f"{'configuration':<16}{'seeds':>6}  " + "".join(f"{c:<{width}}" for c in COLUMNS)
    lines = [title, head, "-" * len(head)]
    for name, s in summaries.items():
        cells = [_cell(s["mean"][g, j], s["sd"][g, j], s["low"][g, j], s["high"][g, j])
                 for j in range(4)]  # fmt: skip
        lines.append(f"{name:<16}{s['n_seeds']:>6}  " + "".join(f"{c:<{width}}" for c in cells))
    return "\n".join(lines)


def format_difference(name_a, name_b, d):
    g = GROUPS.index("overall")
    cells = [
        f"{d['diff'][g, j]:+.1f} [{d['low'][g, j]:+.1f}, {d['high'][g, j]:+.1f}]" for j in range(4)
    ]
    share = d["p_below_zero"][g, 3]
    return (
        f"{name_a} - {name_b}: "
        + "   ".join(f"{c} {v}" for c, v in zip(COLUMNS, cells, strict=True))
        + f"   (mean lower in {share:.0%} of resamples)"
    )


def summary_rows(summaries, differences):
    rows = []
    for name, s in summaries.items():
        for gi, group in enumerate(GROUPS):
            for j, col in enumerate(COLUMNS):
                rows.append({
                    "configuration": name, "seeds": s["n_seeds"], "class": group,
                    "formant": col, "mae": round(float(s["mean"][gi, j]), 2),
                    "sd_seeds": round(float(s["sd"][gi, j]), 2),
                    "ci_low": round(float(s["low"][gi, j]), 2),
                    "ci_high": round(float(s["high"][gi, j]), 2),
                })  # fmt: skip
    for (a, b), d in differences.items():
        for gi, group in enumerate(GROUPS):
            for j, col in enumerate(COLUMNS):
                rows.append({
                    "configuration": f"{a} - {b}", "seeds": "", "class": group,
                    "formant": col, "mae": round(float(d["diff"][gi, j]), 2), "sd_seeds": "",
                    "ci_low": round(float(d["low"][gi, j]), 2),
                    "ci_high": round(float(d["high"][gi, j]), 2),
                })  # fmt: skip
    return rows
