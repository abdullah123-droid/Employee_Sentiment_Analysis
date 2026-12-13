"""
llm_labeler.py - OPTIONAL LLM back-end for Task 1 (not used for the submitted results).

The submitted labels come from the deterministic lexicon labeller in `sentiment.py`
because the environment the project was built in had no internet / API access.
This module lets you re-label the data with an LLM when you do have a key:

    cp .env.example .env            # then fill in ANTHROPIC_API_KEY
    python src/llm_labeler.py       # writes outputs/test_labeled_llm.csv

NOTE: written against the public Anthropic Messages API but **not executed** in the
build environment - treat it as a starting point and test on a few rows first.
To use the result in the notebook, replace the `sentiment_label` column of
`labelled` with the LLM labels and re-run Tasks 3-6 unchanged.
"""
from __future__ import annotations
import json, os, sys, time, urllib.request
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sentiment import clean_body          # reuse the same cleaning step

PROMPT = ("You label the sentiment of one workplace e-mail written by an employee. "
          "Answer with exactly one word: Positive, Negative or Neutral. "
          "Positive = clearly positive tone (praise, thanks beyond routine politeness, good news). "
          "Negative = complaint, anger, frustration, bad news or insults. "
          "Neutral = informational / logistical / routine.\n\nSubject: {subject}\n\nBody:\n{body}")


def load_env(path=".env"):
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def label_one(subject: str, body: str, model: str, key: str) -> str:
    payload = {"model": model, "max_tokens": 5, "temperature": 0,
               "messages": [{"role": "user", "content": PROMPT.format(subject=subject, body=clean_body(body)[:1500])}]}
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=json.dumps(payload).encode(),
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = json.loads(r.read())["content"][0]["text"].strip().lower()
    return next((l for l in ("Positive", "Negative", "Neutral") if text.startswith(l.lower())), "Neutral")


def main():
    load_env()
    key = os.environ["ANTHROPIC_API_KEY"]
    model = os.environ.get("LLM_MODEL", "claude-haiku-4-5")
    df = pd.read_csv("data/test.csv", parse_dates=["date"])
    labels = []
    for i, r in df.iterrows():
        for attempt in range(3):
            try:
                labels.append(label_one(r["Subject"], r["body"], model, key)); break
            except Exception as e:                      # simple retry/back-off
                time.sleep(2 ** attempt)
        else:
            labels.append("Neutral")
        if i % 100 == 0:
            print(i, "/", len(df))
    df["sentiment_label"] = labels
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/test_labeled_llm.csv", index=False)


if __name__ == "__main__":
    main()
