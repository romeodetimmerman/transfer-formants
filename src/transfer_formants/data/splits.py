"""
speaker-disjoint train / val / test splits

test is the official vtr test set (the timit core test set: 24 speakers, 8 utterances each) and is only used for the final evaluation
val is extracted from the vtr training set by whole speakers, so no voice is seen in both train and val
"""

import random
from collections import Counter
from pathlib import Path

from .corpus import dialect_region, list_utterances, sex, speaker, utterance_files

SPLIT_NAMES = ("train", "val", "test")


def make_splits(vtr_root, n_val_female, n_val_male, seed):
    """
    return {"train": [...], "val": [...], "test": [...]} of utterance ids

    val speakers are drawn at random per sex, with a fixed seed
    """
    train_pool = list_utterances(vtr_root, "Train")
    test = list_utterances(vtr_root, "Test")

    speakers = sorted({speaker(u) for u in train_pool})
    by_sex = {s: [spk for spk in speakers if spk[0] == s] for s in ("f", "m")}
    wanted = {"f": n_val_female, "m": n_val_male}

    rng = random.Random(seed)
    val_speakers = set()
    for s, n in wanted.items():
        if n > len(by_sex[s]):
            raise ValueError(f"asked for {n} val speakers of sex {s}, only {len(by_sex[s])}")
        val_speakers.update(rng.sample(by_sex[s], n))

    return {
        "train": [u for u in train_pool if speaker(u) not in val_speakers],
        "val": [u for u in train_pool if speaker(u) in val_speakers],
        "test": test,
    }


def check_splits(splits, vtr_root, timit_root):
    """
    warn if the splits leak speakers, drop or duplicate utterances, or point at files that do not exist
    """
    spk = {name: {speaker(u) for u in ids} for name, ids in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = spk[a] & spk[b]
        if shared:
            raise RuntimeError(f"speakers in both {a} and {b}: {sorted(shared)}")

    if sorted(splits["train"] + splits["val"]) != list_utterances(vtr_root, "Train"):
        raise RuntimeError("train + val is not exactly the vtr training set")
    if sorted(splits["test"]) != list_utterances(vtr_root, "Test"):
        raise RuntimeError("test is not exactly the vtr test set")

    missing = [
        str(path)
        for ids in splits.values()
        for u in ids
        for path in utterance_files(u, vtr_root, timit_root).values()
        if not path.exists()
    ]
    if missing:
        raise RuntimeError(f"{len(missing)} missing corpus files, e.g. {missing[:3]}")


def write_splits(splits, out_dir, force=False):
    """
    write <out_dir>/{train,val,test}.txt, one utterance id per line
    refuses to overwrite existing files unless force=True
    """
    out_dir = Path(out_dir)
    targets = [out_dir / f"{name}.txt" for name in SPLIT_NAMES]
    existing = [t for t in targets if t.exists()]
    if existing and not force:
        raise FileExistsError(
            f"split files already exist ({', '.join(t.name for t in existing)}); "
            "pass --force to regenerate"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, path in zip(SPLIT_NAMES, targets, strict=True):
        path.write_text("\n".join(splits[name]) + "\n")
    return targets


def read_split(splits_dir, name):
    """
    utterance ids of one split
    """
    if name not in SPLIT_NAMES:
        raise ValueError(f"unknown split {name!r}, expected one of {SPLIT_NAMES}")
    path = Path(splits_dir) / f"{name}.txt"
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def describe_splits(splits):
    """
    one summary line per split: utterances, speakers by sex, speakers per dialect region
    """
    lines = []
    for name in SPLIT_NAMES:
        ids = splits[name]
        speakers = {speaker(u): u for u in ids}  # one representative utterance each
        by_sex = Counter(sex(u) for u in speakers.values())
        by_region = Counter(dialect_region(u) for u in speakers.values())
        regions = " ".join(f"{r}:{by_region[r]}" for r in sorted(by_region))
        lines.append(
            f"{name:<5} {len(ids):>4} utts  {len(speakers):>3} speakers "
            f"({by_sex['f']:>2} f / {by_sex['m']:>2} m)   speakers per region: {regions}"
        )
    return lines
