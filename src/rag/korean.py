"""Korean-aware tokenization for the FTS5/BM25 side of the hybrid index.

Why this exists: FTS5's `unicode61` tokenizer splits Korean on whitespace, so
an *eojeol* ("저수통에") becomes one token and never matches the bare noun
("저수통"). Korean is agglutinative, so naturally-phrased questions carry
particles (조사) and endings (어미) that make exact-match BM25 miss entirely --
"챔버의 용량은" scored zero hits against a document literally containing
"챔버 용량". Losing BM25 is not cosmetic here: it is the half of the hybrid
that pins down exact error codes and spec values.

Fix: run both documents and queries through Kiwi, keep only content morphemes,
and index that normalized token stream in a separate FTS column. The original
text is still what gets shown to the user and to the LLM.
"""

from __future__ import annotations

import re
import threading

from kiwipiepy import Kiwi

# Morpheme tags worth indexing: nouns, numbers, foreign/Latin words, verb and
# adjective stems, and root morphemes. Everything else (particles, endings,
# punctuation, determiners) is grammatical scaffolding that only adds noise.
_CONTENT_TAGS = (
    "NNG",  # common noun
    "NNP",  # proper noun
    "NNB",  # bound noun (리터, 도, 분 ...)
    "NR",   # numeral
    "SL",   # Latin alphabet (Err, Liter, LCD ...)
    "SN",   # digits (25, 121, 132 ...)
    "SH",   # CJK ideograph
    "VV",   # verb stem
    "VA",   # adjective stem
    "XR",   # root
    "XSN",  # noun-derived suffix
)

# Domain vocabulary. Kiwi otherwise over-segments these compounds (저수통 ->
# 저수 + 통), which scatters a single searchable concept across two generic
# tokens. Registering them keeps each device term atomic on both sides.
_USER_WORDS = [
    "저수통", "멸균기", "고압증기멸균기", "멸균물", "피멸균물", "멸균실",
    "배출밸브", "에어필터", "가스켓", "도어커버", "도어손잡이", "컨트롤커버",
    "컨트롤패널", "압력게이지", "동작알림", "사이클모드", "전원스위치",
    "측면커버", "고정발", "차단기", "진공펌프", "열전사프린터", "트레이",
    "증류수", "정제수", "식염수", "붕규산", "무명천", "다공질", "다공성",
    "봉합사", "유텐실", "드레싱", "소독관", "고무장갑", "고무카데터",
    "배농관", "튜빙루이", "주사침", "유리용기", "전기배선도", "품질보증서",
    "안전수칙", "주의사항", "보위딕", "멸균온도", "멸균시간", "건조시간",
    "멸균코스", "멸균조건", "누전차단기", "챔버", "히터",
]

_kiwi: Kiwi | None = None
_kiwi_lock = threading.Lock()

# "Err 25", "Err25", "err  25" all denote the same fault code; the manual's
# own table uses the spaced form. Collapse to a single token so BM25 treats an
# error-code query as one high-signal term instead of {err, 25}.
#
# No trailing \b, matching rag.search._ERR_QUERY_RE: a question types the code
# with a particle attached ("Err 25는"), Hangul is a word character, and so the
# boundary \b needs is not there. With it, exactly the queries this collapse
# exists for fell back to the low-signal {err, 25} pair.
#
# Changing this changes tokenization, which desynchronizes the FTS index from
# the query side unless both are regenerated -- so it was checked first: over
# all 108 manual.db chunks the token stream is byte-identical either way (the
# manual's own text always writes the code with a space or a pipe after it).
# Only the query side moves. Re-verify that equality before touching this.
_ERR_RE = re.compile(r"(?<![A-Za-z0-9])err\s*[-_]?\s*(\d{1,3})", re.IGNORECASE)

# The particles a question attaches directly to a noun or an identifier.
# Public because rag.search needs the same list to cut an identifier out of a
# query, and Korean morphology belongs in this module rather than being spelled
# out in two places.
PARTICLE_SUFFIX = r"(?:은|는|이|가|을|를|의|로|으로|와|과|도|만|에서|에|부터|까지)?"

# The code's particle is removed along with the code. Cutting the code out on
# its own strands the particle as a standalone syllable, which Kiwi then has to
# read as a word in its own right -- "Err 25는 어떤" left a bare "는" and came
# back with the verb stem "늘", pure noise in the BM25 half. The manual's own
# text never attaches a particle to a code, so the indexed side loses nothing.
_ERR_PARTICLE_RE = re.compile(
    r"(?<![A-Za-z0-9])err\s*[-_]?\s*\d{1,3}" + PARTICLE_SUFFIX, re.IGNORECASE,
)


def _get_kiwi() -> Kiwi:
    global _kiwi
    if _kiwi is None:
        with _kiwi_lock:
            if _kiwi is None:
                # load_multi_dict=False drops Kiwi's multi-word dictionary,
                # which costs 179 MB resident (510 MB -> 331 MB) -- more than
                # the headroom the 2 GB Raspberry Pi 4 target has left once
                # both llama-server instances are up. It is safe to drop here
                # because it changes nothing we index: tokenizing all 108
                # manual.db chunks and all 74 golden-set questions with and
                # without it produced identical token streams on every one.
                # Re-verify that equality before re-enabling or upgrading Kiwi;
                # a silent tokenization change desynchronizes the FTS index
                # from the query side and disables the BM25 half of the hybrid.
                kiwi = Kiwi(load_multi_dict=False)
                for word in _USER_WORDS:
                    kiwi.add_user_word(word, "NNG", 0.0)
                _kiwi = kiwi
    return _kiwi


def tokenize(text: str) -> list[str]:
    """Normalize Korean text to a list of lowercase content-morpheme tokens."""
    if not text:
        return []

    # Pull error codes out before Kiwi sees them: it would re-split "err25"
    # into SL "err" + SN "25", which is exactly the low-signal pair we are
    # trying to avoid. They are emitted as whole tokens alongside the
    # morphemes instead.
    codes = [f"err{int(m.group(1))}" for m in _ERR_RE.finditer(text)]
    text = _ERR_PARTICLE_RE.sub(" ", text)

    tokens: list[str] = []
    for token in _get_kiwi().tokenize(text):
        if token.tag in _CONTENT_TAGS:
            form = token.form.strip().lower()
            if form:
                tokens.append(form)
    return codes + tokens


def to_search_text(text: str) -> str:
    """Render text as the whitespace-delimited token stream stored in FTS5."""
    return " ".join(tokenize(text))
