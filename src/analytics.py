"""
analytics.py - scoring, ranking, flight-risk and feature helpers (Tasks 3-6).
All functions are pure (DataFrame in -> DataFrame out) so they are easy to test.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

SCORE_MAP = {"Positive": 1, "Negative": -1, "Neutral": 0}


# ---------------------------------------------------------------- Task 3
def add_message_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["msg_score"] = out["sentiment_label"].map(SCORE_MAP)
    out["month"] = out["date"].dt.to_period("M")      # calendar month -> resets every month
    return out


def monthly_scores(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (employee, calendar month); score = sum of +1/-1/0 message scores.
    Every employee x month combination is kept (0 messages -> score 0)."""
    g = df.groupby(["from", "month"])
    res = g.agg(
        monthly_score=("msg_score", "sum"),
        n_messages=("msg_score", "size"),
        n_positive=("sentiment_label", lambda s: (s == "Positive").sum()),
        n_negative=("sentiment_label", lambda s: (s == "Negative").sum()),
        n_neutral=("sentiment_label", lambda s: (s == "Neutral").sum()),
    ).reset_index()
    full = pd.MultiIndex.from_product(
        [sorted(df["from"].unique()), pd.period_range(df["month"].min(), df["month"].max(), freq="M")],
        names=["from", "month"])
    res = res.set_index(["from", "month"]).reindex(full, fill_value=0).reset_index()
    return res


# ---------------------------------------------------------------- Task 4
def rank_month(scores_m: pd.DataFrame, n: int = 3):
    """Top-n positive / negative employees for ONE month.
    Positive list: score DESC, then name A-Z.  Negative list: score ASC (most negative
    first), then name A-Z.  Ties are therefore resolved alphabetically."""
    pos = scores_m.sort_values(["monthly_score", "from"], ascending=[False, True]).head(n)
    neg = scores_m.sort_values(["monthly_score", "from"], ascending=[True, True]).head(n)
    return pos, neg


def rankings_all_months(ms: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    rows = []
    for month, g in ms.groupby("month"):
        pos, neg = rank_month(g, n)
        for r, (_, x) in enumerate(pos.iterrows(), 1):
            rows.append((str(month), "Top Positive", r, x["from"], x["monthly_score"]))
        for r, (_, x) in enumerate(neg.iterrows(), 1):
            rows.append((str(month), "Top Negative", r, x["from"], x["monthly_score"]))
    return pd.DataFrame(rows, columns=["month", "list", "rank", "employee", "monthly_score"])


# ---------------------------------------------------------------- Task 5
def flight_risk(df: pd.DataFrame, window_days: int = 30, threshold: int = 4):
    """Employees with >= `threshold` Negative e-mails inside ANY rolling window of
    `window_days` calendar days (window = [d, d + window_days - 1], months ignored).

    Method: for each employee take sorted dates of negative mails n_0..n_k; the window
    starting at n_i contains >= threshold mails iff n_{i+threshold-1} - n_i <= window_days-1.
    Returns (summary per flagged employee, list of triggering windows)."""
    neg = df[df["sentiment_label"] == "Negative"].sort_values(["from", "date"])
    summ, wins = [], []
    for emp, g in neg.groupby("from"):
        dates = g["date"].reset_index(drop=True)
        best = 0
        for i in range(len(dates)):
            end = dates[i] + pd.Timedelta(days=window_days - 1)
            cnt = int((dates[i:] <= end).sum())
            best = max(best, cnt)
            if cnt >= threshold:
                wins.append((emp, dates[i].date(), end.date(), cnt))
    flagged = sorted({w[0] for w in wins})
    for emp in flagged:
        w = [x for x in wins if x[0] == emp]
        summ.append({"employee": emp, "first_flagged_window_start": min(x[1] for x in w),
                     "max_negatives_in_30d": max(x[3] for x in w), "n_triggering_windows": len(w)})
    wins_df = pd.DataFrame(wins, columns=["employee", "window_start", "window_end", "negatives_in_window"])
    return pd.DataFrame(summ), wins_df


def flight_risk_bruteforce(df: pd.DataFrame, window_days: int = 30, threshold: int = 4):
    """Independent cross-check using pandas rolling('30D') on a daily negative-count series."""
    flagged = set()
    for emp, g in df.groupby("from"):
        s = (g["sentiment_label"] == "Negative").astype(int).groupby(g["date"]).sum().sort_index()
        r = s.rolling(f"{window_days}D").sum()    # window (t-30d, t]  == 30 calendar days incl. t
        if (r >= threshold).any():
            flagged.add(emp)
    return sorted(flagged)


def max_negatives_30d(df: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    rows = []
    for emp, g in df.groupby("from"):
        s = (g["sentiment_label"] == "Negative").astype(int).groupby(g["date"]).sum().sort_index()
        full = s.reindex(pd.date_range(s.index.min(), s.index.max()), fill_value=0)
        rows.append((emp, int(full.rolling(window_days).sum().max()), int(s.sum())))
    return pd.DataFrame(rows, columns=["employee", "max_negatives_in_any_30d", "total_negatives"])


# ---------------------------------------------------------------- Task 6
def _words(t: str) -> int:
    return len(re.findall(r"\w+", t)) if isinstance(t, str) else 0


def build_model_table(df: pd.DataFrame, ms: pd.DataFrame) -> pd.DataFrame:
    """Employee-month feature table for the regression."""
    d = df.copy()
    d["body_len"] = d["body"].str.len()
    d["word_count"] = d["body"].map(_words)
    d["subject_len"] = d["Subject"].str.len()
    d["has_question"] = d["body"].str.contains(r"\?", regex=True).astype(int)
    d["n_exclaim"] = d["body"].str.count("!")
    d["is_reply_or_fwd"] = d["Subject"].str.match(r"^\s*(re|fw|fwd)\s*:", case=False).astype(int)
    d["day_of_month"] = d["date"].dt.day
    agg = d.groupby(["from", "month"]).agg(
        avg_msg_length=("body_len", "mean"),
        avg_word_count=("word_count", "mean"),
        avg_subject_length=("subject_len", "mean"),
        question_share=("has_question", "mean"),
        exclaim_per_msg=("n_exclaim", "mean"),
        reply_fwd_share=("is_reply_or_fwd", "mean"),
    ).reset_index()
    t = ms.merge(agg, on=["from", "month"], how="left")
    t = t.sort_values(["from", "month"])
    t["prev_month_score"] = t.groupby("from")["monthly_score"].shift(1)
    t["month_index"] = t["month"].map(lambda p: p.year * 12 + p.month) - (t["month"].map(lambda p: p.year * 12 + p.month).min())
    return t


def ols_summary(X: np.ndarray, y: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Classical OLS coefficient table (std. error, t, two-sided p) - statsmodels is not required."""
    from scipy import stats
    Xc = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    resid = y - Xc @ beta
    dof = len(y) - Xc.shape[1]
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.inv(Xc.T @ Xc)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), dof))
    return pd.DataFrame({"feature": ["intercept"] + names, "coef": beta, "std_err": se, "t": t, "p_value": p})
