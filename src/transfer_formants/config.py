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


@dataclass(frozen=True)
class ModelConfig:
    hubert: str  # hugging face model id


@dataclass(frozen=True)
class FeaturesConfig:
    dir: Path  # cached hidden states go in <dir>/<model name>/


@dataclass(frozen=True)
class TrainConfig:
    head: str = "mlp"  # mlp | cnn
    layer: int | str = 0  # hidden state 0-12, or "all" for a learned weighted sum
    hidden_dim: int = 256
    dropout: float = 0.1
    cnn_layers: int = 4  # dilated conv blocks (cnn head)
    kernel_size: int = 3
    batch_size: int = 16  # utterances
    lr: float = 1e-3
    weight_decay: float = 0.01
    max_epochs: int = 100
    patience: int = 10  # early stopping on val mae
    loss_frames: str = "speech"  # speech | all


@dataclass(frozen=True)
class Config:
    data: DataConfig
    splits: SplitsConfig
    model: ModelConfig
    features: FeaturesConfig
    train: TrainConfig
    runs_dir: Path = Path("runs")  # predictions and metrics, one folder per model
    references: Path = Path("references/vtr_tracking_mae.csv")  # published results
    seed: int = 0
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
    }
    return _build(Config, {**sections, **raw}, "top level")
