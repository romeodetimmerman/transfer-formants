"""
second evaluation protocol: vowels, diphthongs and semivowels (v/d/s)

mirrors gowda et al. (2021) and kadiri et al. (2025), who evaluate on the
vtr test set with their own phone categories (their table 1): vowels and
diphthongs are separate, semivowels include /h/, and results are reported per
category, pooled (v+d+s), and pooled per speaker sex. their formant estimation
error (fee) is the mean absolute error over the frames of a category; their
formant detection rate (fdr) is the share of frames whose error is below both
30% of the reference and 300 hz.

as in the main protocol, predictions are scored on the hubert frame grid
(kadiri et al. score at 10 ms; on our predictions this changes errors by
about 1 hz)
"""

import numpy as np

from ..data.alignment import align
from ..data.corpus import sex

CATEGORIES = {
    "vowels": {
        "iy", "ih", "eh", "ae", "aa", "ah", "uh", "uw", "ux", "er", "ax", "ix", "axr", "ax-h",
    },
    "diphthongs": {"ey", "aw", "ay", "ao", "oy", "ow"},
    "semivowels": {"y", "r", "l", "w", "hh", "hv", "el"},
}  # fmt: skip
CATEGORIES["pooled"] = set().union(*CATEGORIES.values())

GROUPS = [(c, "all") for c in CATEGORIES] + [("pooled", "male"), ("pooled", "female")]
FORMANTS = ["F1", "F2", "F3"]
FDR_RELATIVE, FDR_ABSOLUTE = 0.30, 300.0


def frames(utt_ids, config):
    """
    aligned targets, phone labels and speaker sex per utterance
    """
    out = {}
    for u in utt_ids:
        f = align(u, config.data.vtr_root, config.data.timit_root)
        out[u] = (f.formants.astype(np.float64), f.phones, sex(u))
    return out


def score(predictions, ref):
    """
    {(category, sex): {"FEE": [F1, F2, F3], "FDR": [F1, F2, F3], "n": frames}}
    """
    results = {}
    for category, who in GROUPS:
        phones = CATEGORIES[category]
        errs, tgts = [], []
        for u, (target, labels, s) in ref.items():
            if who != "all" and s != who[0]:
                continue
            m = np.array([p in phones for p in labels])
            errs.append(np.abs(np.asarray(predictions[u], dtype=np.float64)[m] - target[m]))
            tgts.append(target[m])
        e, t = np.concatenate(errs), np.concatenate(tgts)
        detected = (e / t < FDR_RELATIVE) & (e < FDR_ABSOLUTE)
        results[(category, who)] = {
            "FEE": e.mean(0).tolist(),
            "FDR": (100 * detected.mean(0)).tolist(),
            "n": len(e),
        }
    return results


def mean_over_seeds(per_seed):
    """
    average a list of score() results (one per seed)
    """
    out = {}
    for key in per_seed[0]:
        out[key] = {
            m: np.mean([r[key][m] for r in per_seed], axis=0).tolist() for m in ("FEE", "FDR")
        }
        out[key]["n"] = per_seed[0][key]["n"]
    return out
