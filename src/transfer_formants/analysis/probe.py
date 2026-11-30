"""
linear probe: how linearly decodable are F1-F3 from each frozen hubert layer?

for every layer, a ridge regression maps z-scored features of one 20 ms frame to F1-F3
the ridge penalty is chosen by k-fold cross-validation within the training set, with folds made of whole speakers
the model is then refitted on all training speech frames and scored on the evaluation split with the shared metrics
"""

import csv

import numpy as np
import torch

from ..data.corpus import speaker
from ..data.splits import read_split
from ..evaluation.metrics import FORMANTS, save_results, score_predictions
from ..evaluation.predictions import save_predictions
from ..features import load_features
from ..training.data import load_utterances

ALPHAS = [10.0**k for k in range(-1, 6)]  # 0.1 ... 1e5


def _speaker_folds(utterances, n_folds, seed):
    """
    fold index per utterance, assigning whole speakers to folds at random
    """
    speakers = sorted({speaker(u.utt_id) for u in utterances})
    rng = np.random.default_rng(seed)
    rng.shuffle(speakers)
    fold_of = {s: i % n_folds for i, s in enumerate(speakers)}
    return np.array([fold_of[speaker(u.utt_id)] for u in utterances])


def _fit(gram, cross, n, x_sum, y_sum, alpha):
    """
    ridge with an unpenalised intercept from sufficient statistics:
    gram = X'X, cross = X'Y, x_sum / y_sum = column sums over n frames
    """
    mu_x, mu_y = x_sum / n, y_sum / n
    gram_c = gram - n * np.outer(mu_x, mu_x)
    cross_c = cross - n * np.outer(mu_x, mu_y)
    w = np.linalg.solve(gram_c + alpha * np.eye(len(gram_c)), cross_c)
    return w, mu_y - mu_x @ w


def probe_layer(train_x, train_y, groups, n_folds, alphas=ALPHAS):
    """
    choose alpha by grouped cv, refit on everything

    train_x: (N, D) z-scored features, train_y: (N, 3), groups: (N,) fold ids
    returns (weights, bias, best alpha, {alpha: cv mean mae})
    """
    stats = {}
    for f in range(n_folds):
        m = groups == f
        stats[f] = (train_x[m].T @ train_x[m], train_x[m].T @ train_y[m], int(m.sum()),
                    train_x[m].sum(0), train_y[m].sum(0))  # fmt: skip
    full = (train_x.T @ train_x, train_x.T @ train_y, len(train_x),
            train_x.sum(0), train_y.sum(0))  # fmt: skip

    cv = {}
    for alpha in alphas:
        err, frames = 0.0, 0
        for f in range(n_folds):
            held = groups == f
            fit_stats = [a - b for a, b in zip(full, stats[f], strict=True)]
            w, b = _fit(*fit_stats, alpha)
            err += np.abs(train_x[held] @ w + b - train_y[held]).mean(1).sum()
            frames += int(held.sum())
        cv[alpha] = err / frames

    best = min(cv, key=cv.get)
    w, b = _fit(*full, best)
    return w, b, best, cv


def run_probe(config, split="val"):
    """
    probe every hidden state; writes <runs_dir>/probe/{summary_<split>.csv, layer_XX/...} and returns the summary rows
    """
    train_ids = read_split(config.splits.dir, "train")
    eval_ids = read_split(config.splits.dir, split)
    n_states = load_features(config.features.dir, config.model.hubert, train_ids[0]).shape[0]
    layers = list(range(n_states))

    train_set = load_utterances(train_ids, config, layers, "speech")
    eval_set = load_utterances(eval_ids, config, layers, "speech")
    n_folds = config.probe.folds
    folds = _speaker_folds(train_set, n_folds, config.probe.seed)
    groups = np.concatenate(
        [np.full(int(u.speech.sum()), folds[i]) for i, u in enumerate(train_set)]
    )
    train_y = torch.cat([u.targets[u.speech] for u in train_set]).double().numpy()
    print(f"probe: {len(train_y)} train speech frames, {n_folds} speaker folds, split {split}")

    out = config.runs_dir / "probe"
    rows = []
    for layer in layers:
        x = torch.cat([u.features[layer][u.speech] for u in train_set]).double().numpy()
        mean, std = x.mean(0), x.std(0) + 1e-6
        w, b, alpha, _ = probe_layer((x - mean) / std, train_y, groups, n_folds)

        predictions = {
            u.utt_id: (((u.features[layer].double().numpy() - mean) / std) @ w + b).astype(
                np.float32
            )
            for u in eval_set
        }
        results = score_predictions(predictions, config.data.vtr_root, config.data.timit_root)
        layer_dir = out / f"layer_{layer:02d}"
        save_predictions(predictions, layer_dir / f"predictions_{split}.npz")
        save_results(results, layer_dir / f"metrics_{split}.json")

        o = results["overall"]
        rows.append({
            "layer": layer,
            "alpha": alpha,
            **{f: round(o[f], 2) for f in FORMANTS},
            "mean": round(float(np.mean([o[f] for f in FORMANTS])), 2),
        })  # fmt: skip
        r = rows[-1]
        print(f"layer {layer:2d}  alpha {alpha:>7.0e}  F1 {r['F1']:6.1f}  F2 {r['F2']:6.1f}  "
              f"F3 {r['F3']:6.1f}  mean {r['mean']:6.1f}", flush=True)  # fmt: skip

    with open(out / f"summary_{split}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
