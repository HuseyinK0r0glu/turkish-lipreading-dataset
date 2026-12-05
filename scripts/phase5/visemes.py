"""Turkish grapheme -> viseme map and confusion-pair categories (plan §3.4).

Turkish spelling is close to phonemic, so letters map straight to visemes (mouth
shapes that look alike). The map is FROZEN here, before any result is looked at, and two
variants are reported next to it as a sensitivity check:

  main     9 classes: bilabial {p b m}, labiodental {f v}, alveolar {t d n s z l r},
           postalveolar {c ç ş j}, velar/glottal {k g ğ h}, glide {y}, open unrounded
           vowels {a e}, close unrounded {ı i}, rounded {o ö u ü}
  coarse   6 classes: lip-closing consonants {p b m}, lip-teeth {f v}, every other
           consonant (tongue/throat, mostly invisible), unrounded vowels {a e ı i},
           rounded vowels {o ö u ü}, and {y} with the other consonants
  fine     12 classes: main, with alveolar split into stops/nasals {t d n}, sibilants
           {s z} and liquids {l r}, and rounded vowels into open {o ö} / close {u ü}

`ğ` (soft g) lengthens the vowel before it and has no mouth shape of its own; it stays
in the velar/glottal class rather than being dropped, so that a string never loses a
position. Circumflex vowels map as their plain vowel. Anything else (apostrophes, digits,
foreign letters) is dropped.

Pair categories for a confused pair (a, b):
  morph      surface labeling only: both surface classes fall under the same lemma
  identical  identical viseme strings
  ed1        viseme strings at edit distance 1
  other      everything else
"""
from functools import lru_cache

_MAIN = {
    "B": "pbm", "F": "fv", "T": "tdnszlr", "C": "cçşj", "K": "kgğh", "Y": "y",
    "A": "aeâ", "I": "ıiî", "O": "oöuüû",
}
_COARSE = {
    "B": "pbm", "F": "fv", "T": "tdnszlrcçşjkgğhy", "A": "aeâıiî", "O": "oöuüû",
}
_FINE = {
    "B": "pbm", "F": "fv", "T": "tdn", "S": "sz", "L": "lr", "C": "cçşj", "K": "kgğh",
    "Y": "y", "A": "aeâ", "I": "ıiî", "O": "oö", "U": "uüû",
}
MAPS = {}
for _name, _m in (("main", _MAIN), ("coarse", _COARSE), ("fine", _FINE)):
    MAPS[_name] = {ch: cls for cls, chars in _m.items() for ch in chars}

CATEGORIES = ("morph", "identical", "ed1", "other")


def lower_tr(text: str) -> str:
    return str(text).replace("İ", "i").replace("I", "ı").lower()


@lru_cache(maxsize=200_000)
def viseme_string(word: str, variant: str = "main") -> str:
    m = MAPS[variant]
    return "".join(m[c] for c in lower_tr(word) if c in m)


def edit_distance(a: str, b: str, cap: int = 3) -> int:
    """Levenshtein distance, stopped early once every path exceeds `cap`."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def category(a: str, b: str, labeling: str, lemma_of=None, variant: str = "main") -> str:
    """Category of the confused pair (a, b); `lemma_of` maps a surface class to its lemma
    (surface labeling only)."""
    if labeling == "surface" and lemma_of is not None:
        la, lb = lemma_of.get(a), lemma_of.get(b)
        if la and la == lb:
            return "morph"
    va, vb = viseme_string(a, variant), viseme_string(b, variant)
    if va == vb:
        return "identical"
    if edit_distance(va, vb, cap=1) == 1:
        return "ed1"
    return "other"


def neighbourhood_density(classes, variant: str = "main") -> dict:
    """class -> number of OTHER classes whose viseme string is within edit distance 1:
    how many look-alikes a class has in the vocabulary (plan §3.7)."""
    vs = {c: viseme_string(c, variant) for c in classes}
    by_len = {}
    for c, v in vs.items():
        by_len.setdefault(len(v), []).append(c)
    out = {}
    for c, v in vs.items():
        n = 0
        for L in (len(v) - 1, len(v), len(v) + 1):
            for d in by_len.get(L, ()):
                if d != c and edit_distance(v, vs[d], cap=1) <= 1:
                    n += 1
        out[c] = n
    return out
