"""
utterance ids and file locations in the vtr and timit corpora

an utterance id is the vtr path without extension, e.g. Train/dr1/fcjf0/si1027
vtr stores annotations under that path in lowercase
timit stores the audio under the same path in uppercase
"""

from pathlib import Path, PurePosixPath


def list_utterances(vtr_root, part):
    """
    sorted utterance ids for one vtr part ("Train" or "Test")

    the per-speaker *_corrections folders hold correction notes, not annotations, and are skipped
    """
    part_dir = Path(vtr_root) / part
    if not part_dir.is_dir():
        raise FileNotFoundError(f"no vtr part at {part_dir}")
    ids = [
        fb.relative_to(vtr_root).with_suffix("").as_posix()
        for fb in part_dir.rglob("*.fb")
        if not any(p.endswith("_corrections") for p in fb.parts)
    ]
    return sorted(ids)


def speaker(utt_id):
    """
    speaker id, e.g. fcjf0
    """
    return PurePosixPath(utt_id).parts[2]


def sex(utt_id):
    """
    'f' or 'm', from the first letter of the timit speaker id
    """
    s = speaker(utt_id)[0]
    if s not in ("f", "m"):
        raise ValueError(f"cannot read speaker sex from {utt_id!r}")
    return s


def dialect_region(utt_id):
    """
    dialect region, e.g. dr1
    """
    return PurePosixPath(utt_id).parts[1]


def utterance_files(utt_id, vtr_root, timit_root):
    """
    paths of the vtr formant track (.fb), phone labels (.phn) and timit audio (.WAV)
    """
    vtr_base = Path(vtr_root) / utt_id
    timit_rel = Path(*(p.upper() for p in PurePosixPath(utt_id).parts))
    return {
        "fb": vtr_base.with_suffix(".fb"),
        "phn": vtr_base.with_suffix(".phn"),
        "wav": (Path(timit_root) / timit_rel).with_suffix(".WAV"),
    }
