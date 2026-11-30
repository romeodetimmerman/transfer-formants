"""
in-memory datasets of cached hubert features with aligned targets

each utterance contributes its hidden states for the chosen layers, the vtr formant targets on the hubert grid and two frame masks:
`speech` (phone in one of the six classes, the frames that are scored) and `loss` (the frames the training loss uses: speech only, or every labelled frame)
"""

from dataclasses import dataclass

import numpy as np
import torch

from ..data.alignment import align
from ..data.phones import phone_class
from ..features import load_features


@dataclass
class Utterance:
    utt_id: str
    features: torch.Tensor  # (L, T, 768) float16
    targets: torch.Tensor  # (T, 3) hz
    speech: torch.Tensor  # (T,) bool
    loss: torch.Tensor  # (T,) bool


def load_utterances(utt_ids, config, layers, loss_frames):
    """
    load features for `layers` and aligned targets
    loss_frames is "speech" (six phone classes only) or "all" (every frame with a phone label, including silence and closures, whose vtr values are interpolated)
    """
    if loss_frames not in ("speech", "all"):
        raise ValueError(f"loss_frames must be 'speech' or 'all', got {loss_frames!r}")

    items = []
    for utt_id in utt_ids:
        hidden = load_features(config.features.dir, config.model.hubert, utt_id)[layers]
        frames = align(utt_id, config.data.vtr_root, config.data.timit_root)
        if hidden.shape[1] != len(frames.formants):
            raise RuntimeError(
                f"{utt_id}: {hidden.shape[1]} feature frames, {len(frames.formants)} targets"
            )
        speech = np.array([phone_class(p) is not None for p in frames.phones])
        labelled = frames.phones != ""
        items.append(
            Utterance(
                utt_id=utt_id,
                features=hidden,
                targets=torch.from_numpy(frames.formants),
                speech=torch.from_numpy(speech),
                loss=torch.from_numpy(speech if loss_frames == "speech" else labelled),
            )
        )
    return items


def feature_stats(utterances):
    """
    per-layer, per-dimension mean and std over all training frames: (L, 768) each
    """
    s = s2 = None
    n = 0
    for u in utterances:
        x = u.features.double()  # (L, T, D)
        s = x.sum(1) if s is None else s + x.sum(1)
        s2 = (x**2).sum(1) if s2 is None else s2 + (x**2).sum(1)
        n += x.shape[1]
    mean = s / n
    std = (s2 / n - mean**2).clamp(min=0).sqrt().clamp(min=1e-5)
    return mean.float(), std.float()


def cached_feature_stats(utt_ids, config, layers):
    """
    like feature_stats, but streamed from the feature cache one utterance at a time (fine-tuning does not keep cached features in memory)
    """
    s = s2 = None
    n = 0
    for utt_id in utt_ids:
        x = load_features(config.features.dir, config.model.hubert, utt_id)[layers].double()
        s = x.sum(1) if s is None else s + x.sum(1)
        s2 = (x**2).sum(1) if s2 is None else s2 + (x**2).sum(1)
        n += x.shape[1]
    mean = s / n
    std = (s2 / n - mean**2).clamp(min=0).sqrt().clamp(min=1e-5)
    return mean.float(), std.float()


def target_stats(utterances):
    """
    mean and std of F1-F3 over the training loss frames: (3,) each
    """
    t = torch.cat([u.targets[u.loss] for u in utterances]).double()
    return t.mean(0).float(), t.std(0).float()


def batches(utterances, batch_size, shuffle=False, generator=None):
    """
    yield padded batches: features (B, L, T, D) float32, targets (B, T, 3), speech / loss masks (B, T) (false on padding), lengths (B,), utt ids
    """
    order = (
        torch.randperm(len(utterances), generator=generator).tolist()
        if shuffle
        else list(range(len(utterances)))
    )
    for i in range(0, len(order), batch_size):
        chunk = [utterances[j] for j in order[i : i + batch_size]]
        lengths = torch.tensor([u.targets.shape[0] for u in chunk])
        L, _, D = chunk[0].features.shape
        T = int(lengths.max())
        feats = torch.zeros(len(chunk), L, T, D)
        targets = torch.zeros(len(chunk), T, 3)
        speech = torch.zeros(len(chunk), T, dtype=torch.bool)
        loss = torch.zeros(len(chunk), T, dtype=torch.bool)
        for b, u in enumerate(chunk):
            n = u.targets.shape[0]
            feats[b, :, :n] = u.features.float()
            targets[b, :n] = u.targets
            speech[b, :n] = u.speech
            loss[b, :n] = u.loss
        yield feats, targets, speech, loss, lengths, [u.utt_id for u in chunk]
