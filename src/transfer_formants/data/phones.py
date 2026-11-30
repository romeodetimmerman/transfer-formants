"""
timit phone classes, grouped as in shrem et al. (2022) table 1

silence (h#, pau, epi) and stop closures carry no formant structure
vtr still has interpolated values there, so these frames are excluded from evaluation
"""

PHONE_CLASSES = {
    "vowels": {
        "iy", "ih", "eh", "ey", "ae", "ay", "aw", "aa", "ah", "ao", "oy", "ow", "uh",
        "uw", "ux", "er", "ax", "ix", "axr", "ax-h",
    },
    "semivowels": {"l", "r", "w", "y", "el"},
    "nasals": {"m", "n", "ng", "en", "em", "eng", "nx"},
    "fricatives": {"f", "v", "th", "dh", "s", "z", "sh", "zh", "hh", "hv"},
    "affricates": {"ch", "jh"},
    "stops": {"b", "d", "g", "p", "t", "k", "dx", "q"},
}  # fmt: skip

SILENCE = {"h#", "pau", "epi", "bcl", "dcl", "gcl", "pcl", "tcl", "kcl"}

PHONE_TO_CLASS = {phone: cls for cls, phones in PHONE_CLASSES.items() for phone in phones}

_known = set(PHONE_TO_CLASS) | SILENCE
assert len(_known) == len(PHONE_TO_CLASS) + len(SILENCE), "a phone is listed twice"


def phone_class(label):
    """
    broad class of a phone label, or None for silence, closures, unlabelled
    frames ("") and anything unknown
    """
    return PHONE_TO_CLASS.get(label)
