"""
training and evaluating heads on frozen hubert features

a run lives in <runs_dir>/<name>/:
    model.pt              weights + everything needed to rebuild the model
    config.json           the full resolved config used for training
    log.csv               per-epoch train loss and val mae
    predictions_<split>.npz, metrics_<split>.json

model selection (best epoch, early stopping, lr schedule) uses val only
"""

import copy
import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from ..config import TrainConfig
from ..data.splits import read_split
from ..evaluation.metrics import save_results, score_predictions
from ..evaluation.predictions import save_predictions
from ..features import load_features, resolve_device
from ..models.heads import build_model
from .data import batches, feature_stats, load_utterances, target_stats

_LR_FACTOR, _LR_PATIENCE, _GRAD_CLIP = 0.5, 3, 1.0


def resolve_layers(layer, n_states):
    """
    "all" -> every hidden state (learned weighted sum), int -> that one layer
    """
    if layer == "all":
        return list(range(n_states))
    layer = int(layer)
    if not 0 <= layer < n_states:
        raise ValueError(f"layer must be in 0..{n_states - 1} or 'all', got {layer}")
    return [layer]


def default_run_name(tc):
    return f"{tc.head}-{'all' if tc.layer == 'all' else f'L{int(tc.layer)}'}"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    return str(obj) if isinstance(obj, Path) else obj


@torch.no_grad()
def predict(model, utterances, device, batch_size):
    """
    {utt_id: (T, 3) hz numpy array}
    """
    model.eval()
    out = {}
    for feats, _, _, _, lengths, ids in batches(utterances, batch_size):
        mask = torch.arange(feats.shape[2])[None] < lengths[:, None]
        pred = model(feats.to(device), mask.to(device)).cpu()
        for b, utt_id in enumerate(ids):
            out[utt_id] = pred[b, : lengths[b]].numpy()
    return out


@torch.no_grad()
def _val_mae(model, utterances, device, batch_size):
    """
    frame-weighted mae per formant on speech frames: tensor (3,)
    """
    model.eval()
    err, n = torch.zeros(3), 0
    for feats, targets, speech, _, lengths, _ in batches(utterances, batch_size):
        mask = torch.arange(feats.shape[2])[None] < lengths[:, None]
        pred = model(feats.to(device), mask.to(device)).cpu()
        err += (pred - targets).abs()[speech].sum(0)
        n += int(speech.sum())
    return err / n


def train(config, head=None, layer=None, name=None, force=False, seed=None):
    """
    train one head; returns the run directory <runs_dir>/<name>-s<seed>
    """
    if seed is not None:
        config = replace(config, seed=seed)
    if layer is not None and layer != "all":
        layer = int(layer)
    overrides = {k: v for k, v in (("head", head), ("layer", layer)) if v is not None}
    tc = replace(config.train, **overrides)
    run_dir = config.runs_dir / f"{name or default_run_name(tc)}-s{config.seed}"
    if (run_dir / "model.pt").exists() and not force:
        raise FileExistsError(f"{run_dir} already has a trained model; pass --force or --name")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    train_ids = read_split(config.splits.dir, "train")
    val_ids = read_split(config.splits.dir, "val")
    n_states = load_features(config.features.dir, config.model.hubert, train_ids[0]).shape[0]
    layers = resolve_layers(tc.layer, n_states)

    print(f"run {run_dir.name}: {tc.head} head on layer(s) {tc.layer}, device {device}")
    train_set = load_utterances(train_ids, config, layers, tc.loss_frames)
    val_set = load_utterances(val_ids, config, layers, tc.loss_frames)
    f_mean, f_std = feature_stats(train_set)
    t_mean, t_std = target_stats(train_set)

    model = build_model(tc.head, len(layers), f_mean, f_std, t_mean, t_std, tc).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{len(train_set)} train / {len(val_set)} val utterances, {n_params:,} parameters")

    # the layer-mixing logits get their own, higher learning rate and no weight
    # decay (decay would pull them back towards a uniform mix)
    mix = [p for n, p in model.named_parameters() if n == "input.layer_logits"]
    rest = [p for n, p in model.named_parameters() if n != "input.layer_logits"]
    groups = [{"params": rest, "lr": tc.lr, "weight_decay": tc.weight_decay}]
    if mix:
        groups.append({"params": mix, "lr": tc.layer_lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=_LR_FACTOR, patience=_LR_PATIENCE
    )
    gen = torch.Generator().manual_seed(config.seed)

    best = (float("inf"), 0, None)  # (val score, epoch, state)
    log = []
    for epoch in range(1, tc.max_epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, frames = 0.0, 0
        for feats, targets, _, loss_mask, lengths, _ in batches(
            train_set, tc.batch_size, shuffle=True, generator=gen
        ):
            mask = torch.arange(feats.shape[2])[None] < lengths[:, None]
            pred = model(feats.to(device), mask.to(device))
            loss_mask = loss_mask.to(device)
            loss = (pred - targets.to(device)).abs()[loss_mask].mean()  # l1 in hz
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), _GRAD_CLIP)
            optimizer.step()
            n = int(loss_mask.sum())
            loss_sum += loss.item() * n
            frames += n

        val = _val_mae(model, val_set, device, tc.batch_size)
        score = float(val.mean())
        scheduler.step(score)
        log.append({
            "epoch": epoch,
            "train_l1": round(loss_sum / frames, 2),
            "val_F1": round(float(val[0]), 2),
            "val_F2": round(float(val[1]), 2),
            "val_F3": round(float(val[2]), 2),
            "val_mean": round(score, 2),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 1),
        })  # fmt: skip
        flag = ""
        if score < best[0]:
            best = (score, epoch, copy.deepcopy(model.state_dict()))
            flag = " *"
        print(
            f"epoch {epoch:3d}  train L1 {loss_sum / frames:6.1f}  "
            f"val F1/F2/F3 {val[0]:5.1f} {val[1]:5.1f} {val[2]:5.1f}  "
            f"mean {score:5.1f}{flag}"
        )
        if epoch - best[1] >= tc.patience:
            print(f"early stop: no val improvement for {tc.patience} epochs")
            break

    model.load_state_dict(best[2])
    print(f"best epoch {best[1]} (val mean MAE {best[0]:.1f} Hz)")

    torch.save(
        {
            "kind": "frozen",
            "state_dict": model.state_dict(),
            "head": tc.head,
            "layers": layers,
            "train": asdict(tc),
            "hubert": config.model.hubert,
            "best_epoch": best[1],
        },
        run_dir / "model.pt",
    )
    (run_dir / "config.json").write_text(json.dumps(_jsonable(asdict(config)), indent=2) + "\n")
    with open(run_dir / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    if (w := model.input.layer_weights()) is not None:
        print("layer weights:", " ".join(f"{x:.2f}" for x in w.tolist()))

    evaluate_run(run_dir, config, "val", model=model, utterances=val_set, device=device)
    return run_dir


def load_run(run_dir, device):
    """
    rebuild a trained model from <run_dir>/model.pt
    """
    ckpt = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cfg = TrainConfig(**ckpt["train"])
    model = build_model(
        ckpt["head"], len(ckpt["layers"]),
        sd["input.mean"], sd["input.std"], sd["target_mean"], sd["target_std"], cfg,
    )  # fmt: skip
    model.load_state_dict(sd)
    return model.to(device), ckpt


def evaluate_run(run_dir, config, split, model=None, utterances=None, device=None):
    """
    predict a split with a trained run, save predictions + per-class metrics;
    returns the metrics dict
    """
    device = device or resolve_device(config.device)
    if model is None:
        model, ckpt = load_run(run_dir, device)
        layers, batch_size = ckpt["layers"], ckpt["train"]["batch_size"]
        utterances = load_utterances(read_split(config.splits.dir, split), config, layers, "speech")
    else:
        batch_size = config.train.batch_size

    predictions = predict(model, utterances, device, batch_size)
    results = score_predictions(predictions, config.data.vtr_root, config.data.timit_root)
    save_predictions(predictions, Path(run_dir) / f"predictions_{split}.npz")
    save_results(results, Path(run_dir) / f"metrics_{split}.json")
    return results
