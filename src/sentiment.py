"""
sentiment.py - Reproducible, rule-based sentiment labelling for employee e-mails.

Why rule-based?  The task asks for Positive / Negative / Neutral labels on an
*unlabelled* corpus.  No pre-trained model or API is assumed to be available, so
the default labeller is a transparent, weighted-lexicon scorer with
negation / intensifier handling that is tuned for business e-mail.  It is fully
deterministic (same input -> same label) and every decision can be inspected via
`score_message()`.

An optional LLM back-end (see `llm_labeler.py`) can replace it if an API key is
configured in `.env`.

Pipeline for one message
------------------------
1. `clean_body()`  : strip quoted-printable noise, quoted replies, forwarded
                     headers, URLs, e-mail addresses, "[IMAGE]" tags.
2. tokenise        : lower-case words, sentence boundaries kept for negation.
3. lexicon lookup  : each sentiment word has a weight (0.5 - 3.0).
4. modifiers       : negation within 3 tokens flips the sign (x0.8),
                     intensifiers x1.5, diminishers x0.5.
5. aggregate       : net = sum(pos) - sum(neg); each distinct word counted at
                     most twice (stops boiler-plate from dominating).
6. label           : net >= +POS_THRESHOLD -> Positive
                     net <= -NEG_THRESHOLD -> Negative, else Neutral.
"""
from __future__ import annotations

import re
from collections import Counter

# --------------------------------------------------------------------------
# Thresholds (documented in README / report)
# --------------------------------------------------------------------------
POS_THRESHOLD = 2.0
NEG_THRESHOLD = 1.5
SUBJECT_WEIGHT = 0.5      # subject lines count half as much as body text
MAX_REPEAT = 2            # a distinct word counts at most this many times

# --------------------------------------------------------------------------
# Lexicons
# --------------------------------------------------------------------------
POSITIVE = {
    # gratitude / appreciation
    "thanks": 1.0, "thank": 1.0, "thankful": 2.0, "appreciate": 2.0, "appreciated": 2.0,
    "appreciation": 2.0, "grateful": 2.0, "kudos": 3.0, "congratulations": 3.0,
    "congrats": 3.0, "congratulate": 3.0, "congratulated": 3.0,
    # strong praise
    "excellent": 3.0, "awesome": 3.0, "fantastic": 3.0, "wonderful": 3.0, "terrific": 3.0,
    "outstanding": 3.0, "superb": 3.0, "amazing": 3.0, "brilliant": 3.0, "incredible": 2.5,
    "perfect": 2.5, "impressive": 2.5, "impressed": 2.5, "fabulous": 3.0, "phenomenal": 3.0,
    "great": 2.0, "good": 1.5, "nice": 1.5, "cool": 1.5, "sweet": 1.5, "best": 2.0,
    "better": 0.5, "beautiful": 2.0, "lovely": 2.0, "valuable": 1.5, "helpful": 2.0,
    "strong": 1.0, "healthy": 1.0,
    # emotion
    "love": 2.5, "loved": 2.5, "loves": 2.5, "enjoy": 2.0, "enjoyed": 2.0, "enjoying": 2.0,
    "happy": 2.5, "glad": 2.0, "pleased": 2.0, "pleasure": 2.0, "delighted": 2.5,
    "thrilled": 2.5, "excited": 2.5, "exciting": 2.0, "proud": 2.5, "enthusiastic": 2.5,
    "fun": 2.0, "funny": 2.0, "hilarious": 2.0, "smile": 1.5, "lucky": 2.0, "fortunate": 2.0,
    "confident": 1.5, "positive": 1.5, "hope": 0.5, "hopefully": 0.5, "cheer": 1.5, "cheers": 1.0,
    "luck": 1.0, "welcome": 0.5,
    # achievement / outcomes
    "success": 2.0, "successful": 2.0, "successfully": 2.0, "win": 1.5, "won": 1.5,
    "winning": 1.5, "victory": 2.0, "promotion": 2.5, "promoted": 2.5, "bonus": 2.0,
    "celebrate": 2.5, "celebration": 2.5, "accomplished": 2.0, "accomplishment": 2.0,
    "achievement": 2.0, "achieved": 1.5, "improve": 1.0, "improved": 1.5,
    "improvement": 1.0, "benefit": 1.0, "opportunity": 0.5, "approved": 1.0,
    "agree": 1.0, "agreed": 1.0, "commend": 2.0, "recognition": 1.0, "rocks": 1.5,
}

NEGATIVE = {
    # strong negative emotion / insults
    "hate": 3.0, "hated": 3.0, "terrible": 3.0, "awful": 3.0, "horrible": 3.0,
    "worst": 3.0, "nightmare": 3.0, "disaster": 3.0, "pathetic": 3.0, "disgusting": 3.0,
    "furious": 3.0, "outraged": 3.0, "angry": 2.5, "mad": 2.0, "upset": 2.5,
    "unhappy": 2.5, "sad": 2.0, "frustrated": 2.5, "frustrating": 2.5, "frustration": 2.5,
    "annoyed": 2.5, "annoying": 2.5, "disappointed": 2.5, "disappointing": 2.5,
    "disappointment": 2.5, "stupid": 2.5, "idiot": 3.0, "ridiculous": 2.5, "absurd": 2.0,
    "unacceptable": 2.5, "pissed": 3.0, "sucks": 2.5, "suck": 2.0, "crap": 2.5, "damn": 2.0,
    "shit": 3.0, "shits": 3.0, "shitty": 3.0, "crappy": 2.5, "asshole": 3.0, "bullshit": 3.0, "fuck": 3.0, "fucking": 3.0, "bitch": 3.0, "jerk": 2.5,
    "screwed": 2.5, "rude": 2.0, "lazy": 2.0, "useless": 2.0, "unfair": 2.0,
    # problems / failures
    "unfortunately": 2.0, "problem": 1.5, "problems": 1.5, "issue": 0.5, "issues": 0.5,
    "concern": 1.0, "concerns": 1.0, "concerned": 1.0, "trouble": 1.5, "wrong": 1.5,
    "error": 1.5, "errors": 1.5, "mistake": 1.5, "mistakes": 1.5, "fail": 2.0,
    "failed": 2.0, "failure": 2.0, "failing": 2.0, "broken": 1.5, "mess": 1.5,
    "bad": 2.0, "poor": 1.5, "poorly": 1.5, "inaccurate": 1.5, "incorrect": 1.5,
    "complain": 2.0, "complaint": 2.0, "complaints": 2.0, "complaining": 2.0,
    "dispute": 1.5, "violation": 1.5, "illegal": 1.5, "fraud": 2.5, "lawsuit": 1.5,
    "threat": 1.5, "threatened": 2.0, "blame": 2.0, "blamed": 2.0, "ignore": 1.5,
    "ignored": 1.5, "refuse": 1.5, "refused": 1.5, "reject": 1.5, "rejected": 1.5,
    "denied": 1.5, "overdue": 1.5, "delay": 1.0, "delayed": 1.0, "delays": 1.0,
    "cancel": 1.0, "cancelled": 1.0, "canceled": 1.0, "unable": 1.0, "difficult": 1.0,
    "confusing": 1.0, "confused": 1.0, "unclear": 1.0, "waste": 1.5, "wasted": 1.5,
    "outage": 1.5, "boring": 1.5, "tough": 1.0,
    # feelings / HR events
    "sorry": 1.5, "regret": 1.5, "regrets": 1.5, "apologize": 1.0, "apologies": 1.0,
    "apology": 1.0, "worried": 1.5, "worry": 1.5, "worrying": 1.5, "afraid": 1.0,
    "fear": 1.5, "pain": 1.5, "stress": 1.5, "stressed": 2.0, "stressful": 2.0,
    "exhausted": 1.5, "tired": 1.0, "sick": 1.0, "fired": 2.0, "layoff": 2.0,
    "layoffs": 2.0, "resign": 1.5, "resigned": 1.5, "resignation": 1.5, "quit": 1.5,
    "lose": 1.5, "lost": 1.5, "losing": 1.5, "loss": 1.0, "losses": 1.0,
    "fight": 1.0, "argue": 1.0, "argument": 1.0, "bother": 1.0, "crisis": 2.0,
    "emergency": 1.0, "negative": 1.5, "hurt": 1.5, "hell": 1.5, "ass": 2.0,
}

# a few multi-word expressions that behave differently from their parts
PHRASES = {
    ("look", "forward"): 1.5, ("looking", "forward"): 1.5, ("good", "luck"): 1.0,
    ("well", "done"): 3.0, ("thank", "you"): 1.0, ("best", "regards"): 0.0, ("happy", "hour"): 0.0, ("m", "love"): 0.0, ("any", "problems"): 0.0, ("any", "problem"): 0.0, ("any", "issues"): 0.0, ("any", "concerns"): 0.0, ("any", "difficulty"): 0.0, ("any", "trouble"): 0.0, ("kind", "regards"): 0.0, ("best", "wishes"): 0.5, ("no", "worries"): 1.0,
    ("too", "bad"): -2.0, ("fed", "up"): -2.5, ("let", "down"): -2.0,
    ("not", "happy"): -2.5, ("step", "down"): -1.0, ("pain", "in"): -1.0,
}

NEGATORS = {"not", "no", "never", "without", "hardly", "neither", "nor", "cannot",
            "dont", "doesnt", "didnt", "isnt", "wasnt", "arent", "werent", "wont",
            "wouldnt", "cant", "couldnt", "shouldnt", "havent", "hasnt", "hadnt", "aint"}
INTENSIFIERS = {"very", "really", "extremely", "so", "truly", "absolutely", "totally",
                "highly", "incredibly", "especially", "completely", "super", "quite"}
DIMINISHERS = {"slightly", "somewhat", "kinda", "barely", "bit", "little", "marginally"}

NEGATION_FLIP = -0.8
INTENSIFIER_MULT = 1.5
DIMINISHER_MULT = 0.5

# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
_CUT_MARKERS = re.compile(
    r"(-{2,}\s*original message\s*-{2,}|-{2,}\s*forwarded by|-{3,}\s*forwarded message|"
    r"^\s*from:\s.+$|^\s*to:\s.+$|^\s*sent:\s.+$|^\s*cc:\s.+$|"
    r"^\s*on .{5,60} wrote:\s*$|do you yahoo|^_{10,}|attachments are virus free)",
    re.I | re.M,
)
_QP_MAP = {"=92": "'", "=93": '"', "=94": '"', "=01": " ", "=20": " ", "=09": " "}
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_REPLY_HDR = re.compile(r"^.{0,80}\bon \d{1,2}/\d{1,2}/\d{2,4}\b.*$", re.I | re.M)
# "Phillip M Love 01/30/2001 02:12 PM"  (Lotus-Notes style reply header)
_NOTES_NAME_HDR = re.compile(r"(?:[A-Z][\w.'@-]*\s+){1,4}\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*[AP]M")
_SIGNOFF = re.compile(r"^\s*(best|regards|cheers)\s*[,.!-]*\s*$", re.I | re.M)   # stand-alone sign-off line
_NOTES_HDR = re.compile(r"^.{0,60}\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(:\d{2})?\s*[ap]m.*$", re.I | re.M)


def clean_body(text: str) -> str:
    """Return the *authored* part of an e-mail body as lower-case plain text."""
    if not isinstance(text, str):
        return ""
    t = text.replace("\r", "")
    t = re.sub(r"=\n", "", t)                        # soft line breaks
    for k, v in _QP_MAP.items():
        t = t.replace(k, v)
    t = re.sub(r"=[0-9A-Fa-f]{2}", " ", t)           # other quoted-printable bytes
    m = _CUT_MARKERS.search(t)                       # drop forwarded / quoted tail
    if m and m.start() > 0:
        t = t[: m.start()]
    t = "\n".join(ln for ln in t.split("\n") if not ln.lstrip().startswith(">"))
    t = _REPLY_HDR.sub(" ", t)
    t = _NOTES_HDR.sub(" ", t)
    t = _NOTES_NAME_HDR.sub(" ", t)
    t = _SIGNOFF.sub(" ", t)                       # "x@y.com on 02/21/2001 11:22 AM"
    t = re.sub(r"please respond to.*", " ", t, flags=re.I)
    t = _URL.sub(" ", t)
    t = _EMAIL.sub(" ", t)
    t = re.sub(r"\[image\]", " ", t, flags=re.I)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip().lower()


_SENT_SPLIT = re.compile(r"[.!?;:\n]+")
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _tokens(sentence: str) -> list[str]:
    toks = []
    for w in _TOKEN.findall(sentence):
        w = w.replace("'", "")        # don't -> dont, can't -> cant
        toks.append(w)
    return toks


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _score_text(text: str, weight: float, hits: Counter, detail: list) -> tuple[float, float]:
    pos = neg = 0.0
    for sent in _SENT_SPLIT.split(text):
        toks = _tokens(sent)
        skip: set[int] = set()
        for i, tok in enumerate(toks):
            if i in skip:
                continue
            # multi-word phrases
            if i + 1 < len(toks) and (tok, toks[i + 1]) in PHRASES:
                v = PHRASES[(tok, toks[i + 1])] * weight
                if v == 0:                       # neutralising phrase (sign-off)
                    skip.add(i + 1)
                    continue
                skip.add(i + 1)
                pos, neg = (pos + v, neg) if v > 0 else (pos, neg - v)
                detail.append((f"{tok} {toks[i+1]}", round(v, 2)))
                continue
            base = POSITIVE.get(tok, 0.0) - NEGATIVE.get(tok, 0.0)
            if base == 0:
                continue
            if hits[tok] >= MAX_REPEAT:
                continue
            hits[tok] += 1
            window = toks[max(0, i - 3): i]
            if any(w in NEGATORS for w in window):
                base *= NEGATION_FLIP
            if i > 0 and toks[i - 1] in INTENSIFIERS:
                base *= INTENSIFIER_MULT
            elif i > 0 and toks[i - 1] in DIMINISHERS:
                base *= DIMINISHER_MULT
            base *= weight
            detail.append((tok, round(base, 2)))
            if base > 0:
                pos += base
            else:
                neg -= base
    return pos, neg


def score_message(subject: str, body: str) -> dict:
    """Return sentiment details for one message (useful for audit/debugging)."""
    hits: Counter = Counter()
    detail: list = []
    body_c = clean_body(body)
    subj_c = clean_body(subject) if isinstance(subject, str) else ""
    pb, nb = _score_text(body_c, 1.0, hits, detail)
    ps, ns = _score_text(subj_c, SUBJECT_WEIGHT, hits, detail)
    pos, neg = pb + ps, nb + ns
    # a little emphasis from exclamation marks, only amplifies existing polarity
    excl = min(body_c.count("!"), 3) * 0.2 if isinstance(body, str) else 0
    net = pos - neg
    if net > 0:
        net += excl
    elif net < 0:
        net -= excl
    if net >= POS_THRESHOLD:
        label = "Positive"
    elif net <= -NEG_THRESHOLD:
        label = "Negative"
    else:
        label = "Neutral"
    return {"pos": round(pos, 2), "neg": round(neg, 2), "net": round(net, 2),
            "label": label, "evidence": detail}


def label_dataframe(df, subject_col="Subject", body_col="body"):
    """Add sentiment_score / sentiment_label / sentiment_evidence columns."""
    res = [score_message(s, b) for s, b in zip(df[subject_col], df[body_col])]
    out = df.copy()
    out["sentiment_score"] = [r["net"] for r in res]
    out["sentiment_label"] = [r["label"] for r in res]
    out["sentiment_evidence"] = ["; ".join(f"{w}:{v}" for w, v in r["evidence"]) for r in res]
    return out
