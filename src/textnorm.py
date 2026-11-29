"""Text normalisation shared by training, decoding and scoring.

Raw transcripts keep tags such as [NAME] or [laugh]; the model sees only lowercase
Sundanese letters (a-z), apostrophe, hyphen and spaces. Accented vowels (é/è/ê) are
folded to `e` by default because spontaneous transcripts and K04 use `é` inconsistently.
Digits (0-9999) are spelled out in Sundanese as a fallback.
"""
import re
import unicodedata

TAG_RE = re.compile(r"\[[^\]]*\]|<[^>]*>")
ALLOWED_FOLDED = set("abcdefghijklmnopqrstuvwxyz'- ")
ALLOWED_ACCENTED = ALLOWED_FOLDED | {"é"}
ONES = ["nol", "hiji", "dua", "tilu", "opat", "lima", "genep", "tujuh", "dalapan", "salapan"]


def number_words(n):
    """0-9999 in Sundanese: 11 sawelas, 21 dua puluh hiji, 100 saratus, 1000 sarebu."""
    if n < 10:
        return ONES[n]
    if n == 10:
        return "sapuluh"
    if n == 11:
        return "sawelas"
    if n < 20:
        return f"{ONES[n - 10]} welas"
    if n < 100:
        t, o = divmod(n, 10)
        return f"{ONES[t]} puluh" + (f" {ONES[o]}" if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return ("saratus" if h == 1 else f"{ONES[h]} ratus") + (f" {number_words(r)}" if r else "")
    k, r = divmod(n, 1000)
    return ("sarebu" if k == 1 else f"{number_words(k)} rebu") + (f" {number_words(r)}" if r else "")


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def normalize(text, fold_accents=True):
    t = TAG_RE.sub(" ", text).lower().replace("’", "'").replace("`", "'")
    if fold_accents:
        t = strip_accents(t)
    t = re.sub(r"\d+", lambda m: " " + number_words(int(m.group())) + " " if len(m.group()) < 5 else " ", t)
    allowed = ALLOWED_FOLDED if fold_accents else ALLOWED_ACCENTED
    t = "".join(c if c in allowed else " " for c in t)
    t = re.sub(r"(?<![a-zé])[-']+|[-']+(?![a-zé])", " ", t)
    return re.sub(r"\s+", " ", t).strip()
