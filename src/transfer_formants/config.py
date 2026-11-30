"""
typed project configuration
"""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DataConfig:
    vtr_root: Path
    timit_root: Path


@dataclass(frozen=True)
class SplitsConfig:
    dir: Path
    val_female: int  # validation speakers drawn from the vtr training set, per sex
    val_male: int
    seed: int = 0  # which speakers go to val; fixed, independent of the training seed


@dataclass(frozen=True)
class ProbeConfig:
    folds: int = 5  # speaker folds for choosing the ridge penalty
    seed: int = 0  # assignment of speakers to folds


@dataclass(frozen=True)
class ModelConfig:
    hubert: str  # hugging face model id


@dataclass(frozen=True)
class FeaturesConfig:
    dir: Path  # cached hidden states go in <dir>/<model name>/


@dataclass(frozen=True)
class TrainConfig:
    head: str = "mlp"  # mlp | cnn
    layer: int | str = "all"  # learned weighted sum of all hidden states, or one layer 0-12
    hidden_dim: int = 256
    dropout: float = 0.1
    cnn_layers: int = 4  # dilated conv blocks (cnn head)
    kernel_size: int = 3
    batch_size: int = 16  # utterances
    lr: float = 1e-3
    layer_lr: float = 1e-1  # learning rate of the layer-mixing weights (layer: all)
    weight_decay: float = 0.01
    max_epochs: int = 100
    patience: int = 10  # early stopping on val mae
    loss_frames: str = "speech"  # speech | all


@dataclass(frozen=True)
class FinetuneConfig:
    """
    lora fine-tuning of the backbone; the head, layer mixing and their learning
    rates come from TrainConfig so both conditions share the same input module
    """

    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    target_modules: tuple = ("q_proj", "v_proj")  # attention projections that get adapters
    adapter_lr: float = 1e-4
    grad_accum: int = 8  # utterances per optimiser step (one utterance per forward pass)
    max_epochs: int = 30
    patience: int = 5  # early stopping on val mae


@dataclass(frozen=True)
class PraatConfig:
    """
    praat burg baseline; formant ceiling chosen by speaker sex
    """

    ceiling_female: float = 5500.0  # hz
    ceiling_male: float = 5000.0  # hz
    max_formants: float = 5.0
    window: float = 0.025  # seconds
    pre_emphasis: float = 50.0  # hz


@dataclass(frozen=True)
class Config:
    data: DataConfig
    splits: SplitsConfig
    model: ModelConfig
    features: FeaturesConfig
    train: TrainConfig
    finetune: FinetuneConfig
    probe: ProbeConfig
    praat: PraatConfig
    runs_dir: Path = Path("runs")  # predictions and metrics, one folder per model
    references: Path = Path("references/vtr_tracking_mae.csv")  # published results
    seed: int = 0  # training randomness: initialisation, batch order, dropout
    device: str = "auto"  # auto | cpu | cuda | mps


def _build(cls, raw, section):
    """
    instantiate a dataclass from a dict, rejecting unknown keys
    """
    if not isinstance(raw, dict):
        raise ValueError(f"config section '{section}' must be a mapping")
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown key(s) in '{section}': {sorted(unknown)}")
    return cls(**raw)


def load_config(path, root=None):
    """
    read a yaml config and return a Config
    relative data paths are resolved against `root`
    """
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    root = Path(root) if root is not None else Path.cwd()

    def resolve(section, keys):
        section = dict(section)
        for key in keys:
            if key in section:
                p = Path(section[key])
                section[key] = p if p.is_absolute() else root / p
        return section

    data = _build(DataConfig, resolve(raw.pop("data", {}), ("vtr_root", "timit_root")), "data")
    splits = _build(SplitsConfig, resolve(raw.pop("splits", {}), ("dir",)), "splits")
    model = _build(ModelConfig, raw.pop("model", {}), "model")
    features = _build(FeaturesConfig, resolve(raw.pop("features", {}), ("dir",)), "features")

    raw = resolve(raw, ("runs_dir", "references"))

    sections = {
        "data": data,
        "splits": splits,
        "model": model,
        "features": features,
        "train": _build(TrainConfig, raw.pop("train", {}), "train"),
        "finetune": _build(FinetuneConfig, raw.pop("finetune", {}), "finetune"),
        "probe": _build(ProbeConfig, raw.pop("probe", {}), "probe"),
        "praat": _build(PraatConfig, raw.pop("praat", {}), "praat"),
    }
    return _build(Config, {**sections, **raw}, "top level")
