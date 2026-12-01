"""Clean informal Indonesian app reviews.

Steps: lowercase, drop URLs / e-mails / phone numbers (possible personal data), drop
emoji and symbols, shorten letters repeated 3+ times ("mantappp" -> "mantap"), map slang
to formal words, and keep reviews with at least MIN_WORDS words.

Slang lexicon: Salsabila et al. (2018), "Colloquial Indonesian Lexicon"
(github.com/nasalsabila/kamus-alay). It has no license and its examples are tweets, so it
is downloaded at run time into data/raw/ (gitignored) and only the slang -> formal pairs
are used.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import pandas as pd

LEXICON_URL = "https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/colloquial-indonesian-lexicon.csv"
LEXICON_PATH = Path("data/raw/colloquial-indonesian-lexicon.csv")
MIN_WORDS = 4
# Review-domain terms the lexicon lacks or maps wrongly (it maps "co" to "cowok"; in
# shopping reviews "co" means checkout).
EXTRA_SLANG = {"apk": "aplikasi", "apl": "aplikasi", "aplkasi": "aplikasi", "tf": "transfer",
               "trf": "transfer", "verif": "verifikasi", "co": "checkout"}

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_PHONE = re.compile(r"(\+62|62|0)8[\d\s-]{7,13}\d")
_NOT_TEXT = re.compile(r"[^a-z0-9.,!?\s]")  # emoji, symbols, other scripts
_REPEAT = re.compile(r"([a-z])\1{2,}")
_TOKEN = re.compile(r"[a-z0-9]+|[.,!?]")


def load_slang() -> dict[str, str]:
    if not LEXICON_PATH.exists():
        LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LEXICON_URL, LEXICON_PATH)
    lex = pd.read_csv(LEXICON_PATH, usecols=["slang", "formal"]).dropna().drop_duplicates("slang")
    return {**dict(zip(lex["slang"].str.lower(), lex["formal"].str.lower())), **EXTRA_SLANG}


def clean(text: str, slang: dict[str, str]) -> str:
    t = text.lower()
    t = _PHONE.sub(" ", _EMAIL.sub(" ", _URL.sub(" ", t)))
    t = _REPEAT.sub(r"\1", _NOT_TEXT.sub(" ", t))
    words = [slang.get(w, w) for w in _TOKEN.findall(t)]
    return re.sub(r"\s+([.,!?])", r"\1", " ".join(words)).strip()


def n_words(text: str) -> int:
    return len(re.findall(r"[a-z0-9]+", text))


def preprocess(df: pd.DataFrame, slang: dict[str, str] | None = None) -> pd.DataFrame:
    """Add `text` (cleaned) and drop reviews shorter than MIN_WORDS words."""
    slang = load_slang() if slang is None else slang
    out = df.assign(text=df["content"].fillna("").map(lambda t: clean(t, slang)))
    return out[out["text"].map(n_words) >= MIN_WORDS].reset_index(drop=True)


if __name__ == "__main__":
    s = {"gak": "enggak", "bgt": "banget", **EXTRA_SLANG}
    assert clean("Apk nya GAK bisa dibuka bgt!!! 😡😡", s) == "aplikasi nya enggak bisa dibuka banget!!!"
    assert clean("mantappp tf lancar", s) == "mantap transfer lancar"
    assert clean("gak bisa co", {"co": "cowok", **s}) == "enggak bisa checkout"  # override beats lexicon
    assert clean("hubungi 0812-3456-7890 atau a@b.com https://x.co ya", s) == "hubungi atau ya"
    assert clean("saat ini oke", s) == "saat ini oke"  # double letters kept
    df = preprocess(pd.DataFrame({"content": ["bagus", "aplikasi sering error saat login", None]}), s)
    assert df["text"].tolist() == ["aplikasi sering error saat login"]
    print("preprocess self-check passed")
