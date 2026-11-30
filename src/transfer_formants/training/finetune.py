"""
lora fine-tuning of hubert for formant tracking

the backbone gets low-rank adapters (lora) on its attention projections, its own weights and the convolutional front end stay frozen
on top sits exactly the module used in the frozen condition, so the two conditions differ only in whether the backbone is adapted
"""

import copy
import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..config import TrainConfig
from ..data.alignment import align
from ..data.audio import SAMPLE_RATE, load_audio
from ..data.corpus import utterance_files
from ..data.phones import phone_class
from ..data.splits import read_split
from ..evaluation.metrics import save_results, score_predictions
from ..evaluation.predictions import save_predictions
from ..features import load_features, resolve_device
from ..models.heads import build_model
from .data import cached_feature_stats, target_stats

_LR_FACTOR, _LR_PATIENCE, _GRAD_CLIP = 0.5, 2, 1.0
_MIX = "formant.input.layer_logits"


@dataclass
class AudioUtterance:
    utt_id: str
    input_values: torch.Tensor  # (n_samples,) normalised waveform
    targets: torch.Tensor  # (T, 3) hz
    speech: torch.Tensor  # (T,) bool
    loss: torch.Tensor  # (T,) bool


def load_audio_utterances(utt_ids, config, loss_frames, preprocess):
    if loss_frames not in ("speech", "all"):
        raise ValueError(f"loss_frames must be 'speech' or 'all', got {loss_frames!r}")
    items = []
    for utt_id in utt_ids:
        wav = load_audio(
            utterance_files(utt_id, config.data.vtr_root, config.data.timit_root)["wav"]
        )
        frames = align(utt_id, config.data.vtr_root, config.data.timit_root)
        speech = np.array([phone_class(p) is not None for p in frames.phones])
        labelled = frames.phones != ""
        iv = preprocess(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values[0]
        items.append(
            AudioUtterance(
                utt_id=utt_id,
                input_values=iv,
                targets=torch.from_numpy(frames.formants),
                speech=torch.from_numpy(speech),
                loss=torch.from_numpy(speech if loss_frames == "speech" else labelled),
            )
        )
    return items


class LoRAHubert(nn.Module):
    """
    hubert with lora adapters; returns all hidden states as (B, L, T, D)
    """

    def __init__(self, model_name, fc):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import HubertModel

        base = HubertModel.from_pretrained(model_name, layerdrop=0.0, apply_spec_augment=False)
        base.feature_extractor._freeze_parameters()
        lora = LoraConfig(
            r=fc.lora_r,
            lora_alpha=fc.lora_alpha,
            lora_dropout=fc.lora_dropout,
            target_modules=list(fc.target_modules),
            bias="none",
        )
        self.hubert = get_peft_model(base, lora)

    def forward(self, input_values):
        out = self.hubert(input_values=input_values, output_hidden_states=True)
        return torch.stack(out.hidden_states, dim=1)


class FinetuneModel(nn.Module):
    def __init__(self, backbone, formant):
        super().__init__()
        self.backbone = backbone
        self.formant = formant  # FormantModel: layer mixing + head

    def forward(self, input_values):
        """
        one utterance: input_values (1, n_samples) -> (T, 3) in hz
        """
        hidden = self.backbone(input_values)
        mask = torch.ones(hidden.shape[0], hidden.shape[2], dtype=torch.bool, device=hidden.device)
        return self.formant(hidden, mask)[0]


def _checkpoint_state(model):
    """
    only what was trained: lora adapters plus the mixing/head module (with its normalisation buffers)
    the frozen backbone is reloaded from_pretrained
    """
    lora = {n: p.detach().cpu() for n, p in model.backbone.named_parameters() if "lora_" in n}
    formant = {n: v.detach().cpu() for n, v in model.formant.state_dict().items()}
    return {"lora": lora, "formant": formant}


def _build(config, tc, fc, f_mean, f_std, t_mean, t_std, n_layers):
    formant = build_model(tc.head, n_layers, f_mean, f_std, t_mean, t_std, tc)
    return FinetuneModel(LoRAHubert(config.model.hubert, fc), formant)


@torch.no_grad()
def predict(model, utterances, device):
    model.eval()
    out = {}
    for u in utterances:
        pred = model(u.input_values[None].to(device)).cpu()
        if pred.shape != u.targets.shape:
            raise RuntimeError(
                f"{u.utt_id}: predictions {tuple(pred.shape)}, targets {tuple(u.targets.shape)}"
            )
        out[u.utt_id] = pred.numpy()
    return out


def _val_mae(predictions, utterances):
    err, n = torch.zeros(3), 0
    for u in utterances:
        e = (torch.from_numpy(predictions[u.utt_id]) - u.targets).abs()[u.speech]
        err += e.sum(0)
        n += int(u.speech.sum())
    return err / n


def finetune(config, head=None, name=None, force=False, seed=None):
    """
    fine-tune hubert with lora and a learned layer mix
    returns the run directory <runs_dir>/<name>-s<seed>
    """
    from transformers import AutoFeatureExtractor

    if seed is not None:
        config = replace(config, seed=seed)
    tc = replace(config.train, layer="all", **({"head": head} if head else {}))
    fc = config.finetune
    run_dir = config.runs_dir / f"{name or f'lora-{tc.head}'}-s{config.seed}"
    if (run_dir / "model.pt").exists() and not force:
        raise FileExistsError(f"{run_dir} already has a trained model; pass --force or --name")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    train_ids = read_split(config.splits.dir, "train")
    val_ids = read_split(config.splits.dir, "val")
    n_layers = load_features(config.features.dir, config.model.hubert, train_ids[0]).shape[0]

    print(f"run {run_dir.name}: LoRA fine-tuning, {tc.head} head, all {n_layers} layers, {device}")
    preprocess = AutoFeatureExtractor.from_pretrained(config.model.hubert)
    train_set = load_audio_utterances(train_ids, config, tc.loss_frames, preprocess)
    val_set = load_audio_utterances(val_ids, config, tc.loss_frames, preprocess)
    f_mean, f_std = cached_feature_stats(train_ids, config, list(range(n_layers)))
    t_mean, t_std = target_stats(train_set)

    model = _build(config, tc, fc, f_mean, f_std, t_mean, t_std, n_layers).to(device)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    adapters = [p for n, p in named if "lora_" in n]
    mix = [p for n, p in named if n == _MIX]
    head_params = [p for n, p in named if "lora_" not in n and n != _MIX]
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {sum(p.numel() for p in adapters):,} adapter + "
          f"{sum(p.numel() for p in head_params + mix):,} head/mixing parameters "
          f"(of {n_total:,})")  # fmt: skip

    optimizer = torch.optim.AdamW([
        {"params": adapters, "lr": fc.adapter_lr, "weight_decay": tc.weight_decay},
        {"params": head_params, "lr": tc.lr, "weight_decay": tc.weight_decay},
        {"params": mix, "lr": tc.layer_lr, "weight_decay": 0.0},
    ])  # fmt: skip
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=_LR_FACTOR, patience=_LR_PATIENCE
    )
    gen = torch.Generator().manual_seed(config.seed)

    best = (float("inf"), 0, None)
    log = []
    for epoch in range(1, fc.max_epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(train_set), generator=gen).tolist()
        loss_sum, frames = 0.0, 0
        optimizer.zero_grad()
        for i, idx in enumerate(order):
            u = train_set[idx]
            pred = model(u.input_values[None].to(device))
            mask = u.loss.to(device)
            loss = (pred - u.targets.to(device)).abs()[mask].mean()
            (loss / fc.grad_accum).backward()
            if (i + 1) % fc.grad_accum == 0 or i + 1 == len(order):
                torch.nn.utils.clip_grad_norm_([p for _, p in named], _GRAD_CLIP)
                optimizer.step()
                optimizer.zero_grad()
            n = int(mask.sum())
            loss_sum += loss.item() * n
            frames += n

        val = _val_mae(predict(model, val_set, device), val_set)
        score = float(val.mean())
        scheduler.step(score)
        log.append({
            "epoch": epoch,
            "train_l1": round(loss_sum / frames, 2),
            "val_F1": round(float(val[0]), 2),
            "val_F2": round(float(val[1]), 2),
            "val_F3": round(float(val[2]), 2),
            "val_mean": round(score, 2),
            "seconds": round(time.time() - t0, 1),
        })  # fmt: skip
        flag = ""
        if score < best[0]:
            best = (score, epoch, copy.deepcopy(_checkpoint_state(model)))
            flag = " *"
        print(
            f"epoch {epoch:3d}  train L1 {loss_sum / frames:6.1f}  "
            f"val F1/F2/F3 {val[0]:5.1f} {val[1]:5.1f} {val[2]:5.1f}  "
            f"mean {score:5.1f}  ({time.time() - t0:.0f}s){flag}",
            flush=True,
        )
        if epoch - best[1] >= fc.patience:
            print(f"early stop: no val improvement for {fc.patience} epochs")
            break

    print(f"best epoch {best[1]} (val mean MAE {best[0]:.1f} Hz)")
    torch.save(
        {
            "kind": "finetune",
            **best[2],
            "head": tc.head,
            "n_layers": n_layers,
            "train": asdict(tc),
            "finetune": asdict(fc),
            "hubert": config.model.hubert,
            "best_epoch": best[1],
        },
        run_dir / "model.pt",
    )
    (run_dir / "config.json").write_text(
        json.dumps(json.loads(json.dumps(asdict(config), default=str)), indent=2) + "\n"
    )
    with open(run_dir / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)

    model, _ = load_finetuned(run_dir, config, device)
    if (w := model.formant.input.layer_weights()) is not None:
        print("layer weights:", " ".join(f"{x:.2f}" for x in w.tolist()))
    evaluate_finetuned(run_dir, config, "val", model=model, utterances=val_set, device=device)
    return run_dir


def load_finetuned(run_dir, config, device):
    """
    rebuild a fine-tuned model: backbone from_pretrained + saved adapters + head
    """
    from ..config import FinetuneConfig

    ckpt = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
    tc = TrainConfig(**ckpt["train"])
    fc = FinetuneConfig(
        **{**ckpt["finetune"], "target_modules": tuple(ckpt["finetune"]["target_modules"])}
    )
    sd = ckpt["formant"]
    model = _build(
        config, tc, fc, sd["input.mean"], sd["input.std"], sd["target_mean"], sd["target_std"],
        ckpt["n_layers"],
    )  # fmt: skip
    model.formant.load_state_dict(sd)
    missing, unexpected = model.backbone.load_state_dict(ckpt["lora"], strict=False)
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing or unexpected:
        raise RuntimeError(
            f"adapter mismatch: missing {lora_missing[:3]}, unexpected {unexpected[:3]}"
        )
    return model.to(device), ckpt


def evaluate_finetuned(run_dir, config, split, model=None, utterances=None, device=None):
    from transformers import AutoFeatureExtractor

    device = device or resolve_device(config.device)
    if model is None:
        model, _ = load_finetuned(run_dir, config, device)
    if utterances is None:
        preprocess = AutoFeatureExtractor.from_pretrained(config.model.hubert)
        utterances = load_audio_utterances(
            read_split(config.splits.dir, split), config, "speech", preprocess
        )
    predictions = predict(model, utterances, device)
    results = score_predictions(predictions, config.data.vtr_root, config.data.timit_root)
    save_predictions(predictions, Path(run_dir) / f"predictions_{split}.npz")
    save_results(results, Path(run_dir) / f"metrics_{split}.json")
    return results
