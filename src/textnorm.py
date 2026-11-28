"""Text normalisation shared by training, decoding and scoring.

Raw transcripts keep tags such as [NAME] or [laugh]; the model sees only lowercase
Sundanese letters, apostrophe, hyphen and spaces. Digits are spelled out in Sundanese
as a fallback; during manual correction, numbers should already be written as words.
"""
import re

TAG_RE = re.compile(r"\[[^\]]*\]|<[^>]*>")
ALLOWED = set("abcdefghijklmnopqrstuvwxyzé'- ")
ONES = ["nol", "hiji", "dua", "tilu", "opat", "lima", "genep", "tujuh", "dalapan", "salapan"]


def number_words(n):
    """0-9999 in Sundanese: 11 sawelas, 21 dua puluh hiji, 100 saratus, 1000 sarébu."""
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
    return ("sarébu" if k == 1 else f"{number_words(k)} rébu") + (f" {number_words(r)}" if r else "")


def normalize(text):
    t = TAG_RE.sub(" ", text).lower().replace("’", "'").replace("é", "é")
    t = re.sub(r"\d+", lambda m: " " + number_words(int(m.group())) + " " if len(m.group()) < 5 else " ", t)
    t = "".join(c if c in ALLOWED else " " for c in t)
    t = re.sub(r"(?<![a-zé])[-']+|[-']+(?![a-zé])", " ", t)   # stray hyphens/apostrophes
    return re.sub(r"\s+", " ", t).strip()
