"""Auto-exported from Employee_Sentiment_Analysis.ipynb - runs the whole pipeline end-to-end.
Usage:  python run_pipeline.py   (writes outputs/ and visualization/)"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")

# # Employee Sentiment Analysis
#
# **Dataset:** `data/test.csv` – 2,191 unlabelled e-mails from 10 employees, 2010-01-01 → 2011-12-31 (converted without changes from the supplied `test.xlsx`).
#
# This notebook is the **main file**: every task of the brief is executed here, top to bottom, and all tables / figures
# in the repo (`outputs/`, `visualization/`) are produced by it. Reusable logic lives in two small modules:
#
# | Module | Content |
# |---|---|
# | `src/sentiment.py` | text cleaning + weighted-lexicon sentiment labeller (Task 1) |
# | `src/analytics.py` | monthly scoring, ranking, flight-risk rule, regression feature table (Tasks 3-6) |
#
# **Sections:** 0 Setup · 1 Data loading & integrity · 2 Task 1 Sentiment labelling · 3 Task 2 EDA · 4 Task 3 Monthly scores ·
# 5 Task 4 Ranking · 6 Task 5 Flight risk · 7 Task 6 Linear regression · 8 Conclusions & limitations

# ## 0. Setup

import sys, warnings
from pathlib import Path
sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                             classification_report, confusion_matrix, accuracy_score, f1_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy import stats

import sentiment as S
import analytics as A

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"Positive": "#2e9e5b", "Neutral": "#9aa5b1", "Negative": "#d64545"}
ORDER = ["Positive", "Neutral", "Negative"]
Path("outputs").mkdir(exist_ok=True); Path("visualization").mkdir(exist_ok=True)

def savefig(name):
    plt.savefig(f"visualization/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 80)
print("setup ok")

# ## 1. Data loading & integrity checks
#
# Before any modelling we verify the raw data: size, types, missing values, duplicates, date range and the set of senders.

raw = pd.read_csv("data/test.csv", parse_dates=["date"])
print("shape:", raw.shape)
print(raw.dtypes.to_string())
print("\nmissing values per column:\n", raw.isna().sum().to_string())
print("\nfully duplicated rows:", raw.duplicated().sum())
print("duplicated (from, date, body):", raw.duplicated(["from", "date", "body"]).sum())
print("date range:", raw["date"].min().date(), "->", raw["date"].max().date())
print("unique senders:", raw["from"].nunique())
raw.head(3)

# **Observations**
#
# * 2,191 rows × 4 columns (`Subject`, `body`, `date`, `from`), no missing values and no duplicate rows.
# * `date` has **day** resolution only (no time of day) – this matters for the 30-day rolling rule in Task 5.
# * Message bodies are capped at 999 characters (truncated text), so the labeller only ever sees the first ~1000 characters.
# * One sender (`bobette.riner@ipgdirect.com`) is external to the `enron.com` domain.

df = raw.copy()
df["employee"] = df["from"].str.split("@").str[0]          # short name used in charts
df["body_len"] = df["body"].str.len()
print(df["body_len"].describe().round(1).to_string())

# ## 2. Task 1 – Sentiment labelling (Positive / Negative / Neutral)
#
# ### Approach and justification
#
# No pretrained sentiment model or LLM API is reachable from the environment this was built in, and the data is **unlabelled**,
# so a supervised classifier cannot be trained honestly. I therefore built a **transparent, deterministic, lexicon-based labeller**
# tuned for business e-mail (`src/sentiment.py`):
#
# 1. **Clean** – remove quoted-printable artefacts (`=20`), quoted replies / forwarded blocks, reply headers
#    (`Name 01/30/2001 02:12 PM`), URLs, addresses, ad footers and stand-alone sign-offs (`Best,`).
# 2. **Lexicon** – ~100 positive and ~150 negative terms (plus ~20 multi-word phrases) weighted 0.5–3.0 (e.g. *excellent* 3.0, *thanks* 1.0, *terrible* 3.0, *issue* 0.5).
# 3. **Modifiers** – negation within 3 tokens flips and dampens a word (*not happy*), intensifiers ×1.5 (*very*), diminishers ×0.5 (*slightly*);
#    neutralising phrases (*best regards*, *any problems*) are scored 0 so polite boiler-plate isn't counted.
# 4. **Aggregate** – net = Σ positive − Σ negative (each word counted ≤ 2×; subject line weighted 0.5).
# 5. **Label** – Positive if net ≥ **+2.0**, Negative if net ≤ **−1.5**, otherwise Neutral.
#    The negative threshold is deliberately a little lower: complaints in workplace e-mail are usually expressed mildly
#    and Negative is the class that drives the flight-risk analysis, so missing it is costlier.
#
# Because it is rule-based, every label is **reproducible** and auditable (`sentiment_evidence` lists the words that fired).
# An optional LLM back-end (`src/llm_labeler.py`, configured through `.env`) can be swapped in on a machine with API access.

labelled = S.label_dataframe(df)
labelled = A.add_message_scores(labelled)       # +1 / -1 / 0 and calendar month
labelled.to_csv("outputs/test_labeled.csv", index=False)

counts = labelled["sentiment_label"].value_counts().reindex(ORDER)
print(pd.DataFrame({"messages": counts, "share_%": (counts / len(labelled) * 100).round(1)}))
labelled[["employee", "date", "Subject", "sentiment_score", "sentiment_label", "sentiment_evidence"]].sample(8, random_state=1)

# ### Validation of the labeller
#
# There is no ground truth, so I created a small one: **120 randomly drawn messages were labelled by hand** (by me, a single annotator,
# reading the first ~300 characters; `data/validation_manual_labels.csv`). 60 were used as a *dev* set while refining the lexicon and 60 further
# messages (different random draw) were kept as a *held-out* set that was only looked at once.
#
# Treat this as a sanity check, **not** a rigorous benchmark: single annotator, small sample, and only a handful of non-neutral cases.

val = pd.read_csv("data/validation_manual_labels.csv")
val["predicted"] = [S.score_message(df.loc[i, "Subject"], df.loc[i, "body"])["label"] for i in val["row_id"]]
for split, g in val.groupby("split"):
    print(f"=== {split}  (n={len(g)}) accuracy={accuracy_score(g.manual_label, g.predicted):.3f}  "
          f"macro-F1={f1_score(g.manual_label, g.predicted, average='macro'):.3f}")
    print(classification_report(g.manual_label, g.predicted, labels=ORDER, zero_division=0))
    print(pd.crosstab(g.manual_label, g.predicted).reindex(index=ORDER, columns=ORDER, fill_value=0), "\n")

# **Observations.** Accuracy is high mainly because ~85 % of the messages are genuinely neutral (scheduling, forwarded resumes, price reports).
# Errors on the non-neutral classes are mostly *false positives from mild words in neutral contexts* (e.g. "happy" in a third-person remark,
# "glad" in a police notice) – a known limit of bag-of-words methods. Absolute label counts per class are therefore uncertain by a few percentage points,
# which is why Task 5 includes a sensitivity analysis.

# Sensitivity of the Negative class to the negative threshold (used again in Task 5)
base_neg = S.NEG_THRESHOLD
rows = []
for thr in [1.0, 1.5, 2.0, 2.5]:
    S.NEG_THRESHOLD = thr
    tmp = A.add_message_scores(S.label_dataframe(df))
    rows.append({"neg_threshold": thr, "n_negative": int((tmp.sentiment_label == "Negative").sum()),
                 "share_%": round((tmp.sentiment_label == "Negative").mean() * 100, 1),
                 "max_neg_in_30d": int(A.max_negatives_30d(tmp)["max_negatives_in_any_30d"].max()),
                 "flagged": ", ".join(A.flight_risk(tmp)[0].get("employee", [])) or "none"})
S.NEG_THRESHOLD = base_neg
sens = pd.DataFrame(rows); sens.to_csv("outputs/flight_risk_sensitivity.csv", index=False); sens

# ## 3. Task 2 – Exploratory Data Analysis
#
# ### 3.1 Sentiment distribution

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(data=labelled, x="sentiment_label", order=ORDER, palette=PALETTE, ax=ax[0])
ax[0].set_title("Messages per sentiment label"); ax[0].set_xlabel(""); ax[0].set_ylabel("messages")
for p in ax[0].patches:
    ax[0].annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
sns.histplot(labelled["sentiment_score"], bins=40, ax=ax[1], color="#4c78a8")
ax[1].axvline(S.POS_THRESHOLD, color="green", ls="--"); ax[1].axvline(-S.NEG_THRESHOLD, color="red", ls="--")
ax[1].set_title("Raw sentiment score (dashed = label thresholds)"); ax[1].set_yscale("log")
plt.tight_layout(); savefig("01_sentiment_distribution")

# ### 3.2 Trends over time

m = labelled.copy(); m["month_str"] = m["month"].astype(str)
mix = m.groupby(["month_str", "sentiment_label"]).size().unstack(fill_value=0).reindex(columns=ORDER)
mix["net_score"] = mix["Positive"] - mix["Negative"]
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
mix[ORDER].plot(kind="bar", stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax[0], width=0.85)
ax[0].set_title("Monthly message volume by sentiment (all employees)"); ax[0].set_ylabel("messages"); ax[0].legend(ncol=3)
ax[1].plot(mix.index, mix["net_score"], marker="o", color="#4c78a8")
ax[1].axhline(0, color="k", lw=.8); ax[1].set_title("Company-wide net sentiment (positives - negatives)"); ax[1].set_ylabel("net score")
plt.xticks(rotation=60); plt.tight_layout(); savefig("02_monthly_trend")
mix.describe().loc[["mean", "std", "min", "max"]].round(1)

# ### 3.3 Employees: volume, mix and monthly heat-map

emp = labelled.groupby(["employee", "sentiment_label"]).size().unstack(fill_value=0).reindex(columns=ORDER)
emp["total"] = emp.sum(axis=1)
for c in ORDER: emp[c + "_%"] = (emp[c] / emp["total"] * 100).round(1)
emp = emp.sort_values("total", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
emp[ORDER].plot(kind="barh", stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax[0]); ax[0].invert_yaxis()
ax[0].set_title("Messages per employee, by sentiment"); ax[0].set_xlabel("messages")
(emp[[c + "_%" for c in ORDER]].rename(columns=lambda c: c[:-2])).plot(kind="barh", stacked=True, color=[PALETTE[c] for c in ORDER], ax=ax[1], legend=False)
ax[1].invert_yaxis(); ax[1].set_title("Sentiment mix per employee (%)"); ax[1].set_xlabel("% of messages")
plt.tight_layout(); savefig("03_employee_mix")
emp

ms = A.monthly_scores(labelled)                       # defined formally in Task 3; used here for the heat-map
heat = ms.assign(month=ms["month"].astype(str), employee=ms["from"].str.split("@").str[0]).pivot(index="employee", columns="month", values="monthly_score")
plt.figure(figsize=(14, 4.5))
sns.heatmap(heat, cmap="RdYlGn", center=0, annot=True, fmt="d", cbar_kws={"label": "monthly score"}, linewidths=.4)
plt.title("Monthly sentiment score per employee"); plt.xlabel(""); plt.ylabel("")
plt.tight_layout(); savefig("04_score_heatmap")

# ### 3.4 Message length, content patterns and anomalies

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.boxplot(data=labelled, x="sentiment_label", y="body_len", order=ORDER, palette=PALETTE, ax=ax[0]); ax[0].set_title("Body length by sentiment"); ax[0].set_xlabel("")
dow = labelled.assign(dow=labelled["date"].dt.day_name()).groupby("dow").size().reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
dow.plot(kind="bar", ax=ax[1], color="#4c78a8"); ax[1].set_title("Messages by weekday"); ax[1].set_xlabel("")
vol = labelled.groupby(labelled["date"].dt.to_period("M")).size()
ax[2].plot(vol.index.astype(str), vol.values, marker="o"); ax[2].set_ylim(0, vol.max() * 1.3); ax[2].set_title("Total messages per month")
ax[2].set_xticks(range(0, len(vol), 3)); ax[2].set_xticklabels(vol.index.astype(str)[::3], rotation=45)
plt.tight_layout(); savefig("05_length_weekday_volume")

print("Subject '(No Subject)':", (labelled.Subject == "(No Subject)").sum())
print("Subjects starting Re:/RE:/Fw:/FW:", labelled.Subject.str.match(r"^\s*(re|fw|fwd)\s*:", case=False).sum())
print("Very short bodies (<20 chars):", (labelled.body_len < 20).sum())
print("Bodies at the 999-char cap:", (labelled.body_len >= 999).sum())
print("Messages per month min/max:", vol.min(), "/", vol.max())
print("Distinct send-days:", labelled["date"].nunique(), "of", (labelled["date"].max() - labelled["date"].min()).days + 1, "calendar days")
dup = labelled[labelled.duplicated("body", keep=False) & (labelled["body_len"] > 30)]
print("Rows whose (non-trivial) body text also appears in another row:", len(dup), "| distinct such texts:", dup["body"].nunique(),
      "| of those, sent by >1 different employee:", int((dup.groupby("body")["from"].nunique() > 1).sum()))
print("Weekend share: %.1f%%" % (labelled["date"].dt.dayofweek.ge(5).mean() * 100))
print("\nMedian body length by label:", labelled.groupby("sentiment_label")["body_len"].median().reindex(ORDER).to_dict())
print("\nMost frequent words in Positive messages' evidence:")
print(pd.Series("; ".join(labelled.loc[labelled.sentiment_label == "Positive", "sentiment_evidence"]).split("; ")).str.split(":").str[0].value_counts().head(8).to_string())
print("\nMost frequent words in Negative messages' evidence:")
print(pd.Series("; ".join(labelled.loc[labelled.sentiment_label == "Negative", "sentiment_evidence"]).split("; ")).str.split(":").str[0].value_counts().head(8).to_string())

# **EDA observations** (numbers are produced by the cells above)
#
# * **Mostly neutral**: about three out of four messages (76 %) are neutral – operational e-mail (schedules, contracts received, forwarded résumés, price reports) plus personal/fantasy-sports chatter.
# * **Positive ≫ negative**: positives (≈19 %) outnumber negatives (≈5 %) by almost 4 : 1, so company-wide net sentiment is positive in every one of the 24 months; the monthly net score is noisy, with at most a slight upward drift (quantified by the trend regression in Task 6).
# * **Volume is almost constant** (91–92 messages in every one of the 24 months) and e-mails are spread evenly across all weekdays *including weekends*. Real corporate mail is strongly weekday-heavy, which, together with the same message text appearing under several different senders (see duplicate check above), suggests the dates and senders were **re-assigned / synthetic** – e.g. the body text refers to 2000-2001 events while the `date` column says 2010-2011. Time-based conclusions therefore describe the `date` column, not real behaviour.
# * **Messages are short**: median ≈180 characters; positive messages are about twice as long as neutral ones (median ≈334 vs ≈152 characters; more words ⇒ more chances for a sentiment word to fire) – a *measurement artefact* worth remembering in Task 6.
# * **Content anomalies**: many "(No Subject)" mails, auto-generated notices (mailbox warnings, loan decisions, contract-received notices), mass newsletters (TradersNews) and credentials pasted in a mail body. These are kept (the task is to score every message) but they dilute the employee-sentiment signal.
# * One external sender (`ipgdirect.com`) – the author of the TradersNews market-commentary mails (a vendor-style sender rather than a typical employee).

# ## 4. Task 3 – Employee monthly score
#
# **Method.** Each message gets **+1** (Positive), **−1** (Negative) or **0** (Neutral). Messages are grouped by *sender* and *calendar month*
# (`date.dt.to_period("M")`, so Jan-2010 and Jan-2011 are different groups) and summed. Because the grouping key is the calendar month,
# the score **automatically resets to 0 at the start of each month** – nothing is carried over.
# All 10 employees × 24 months = 240 rows are kept (an empty month would score 0).

ms = A.monthly_scores(labelled)
# --- validation of the aggregation ---------------------------------------------------------------
assert ms["n_messages"].sum() == len(labelled)                                   # nothing lost
assert ms["monthly_score"].sum() == labelled["msg_score"].sum()                  # totals match
assert (ms["monthly_score"] == ms["n_positive"] - ms["n_negative"]).all()        # score = pos - neg
assert len(ms) == labelled["from"].nunique() * labelled["month"].nunique()       # complete grid
chk = labelled[(labelled["from"] == "lydia.delgado@enron.com") & (labelled["month"] == pd.Period("2010-03"))]
assert chk["msg_score"].sum() == ms[(ms["from"] == "lydia.delgado@enron.com") & (ms["month"] == pd.Period("2010-03"))]["monthly_score"].iloc[0]
print("all aggregation checks passed;", ms.shape[0], "employee-month rows")
ms_out = ms.assign(month=ms["month"].astype(str)); ms_out.to_csv("outputs/monthly_scores.csv", index=False)
ms_out.pivot(index="from", columns="month", values="monthly_score")

# ## 5. Task 4 – Employee ranking
#
# For **every month** two lists are produced from the Task 3 scores:
#
# * **Top 3 Positive** – highest monthly scores, sorted by score **descending**, ties broken **alphabetically** by employee.
# * **Top 3 Negative** – lowest (most negative) scores, sorted by score **ascending** (most negative first), ties broken alphabetically.
#
# Ties are very common (scores are small integers), so the alphabetical tie-break is what decides who is shown at the cut-off, and
# that is reproducible. Where a month has fewer than 3 employees with a clearly positive/negative score, the list still shows 3 names
# (the best / worst three) – read the `monthly_score` column rather than the position alone. An **overall** ranking (sum of the 24 monthly scores) is also given.

rank_long = A.rankings_all_months(ms)
rank_long.to_csv("outputs/monthly_rankings.csv", index=False)
wide = rank_long.assign(entry=lambda d: d.employee.str.split("@").str[0] + " (" + d.monthly_score.astype(int).astype(str) + ")") \
                .pivot(index="month", columns=["list", "rank"], values="entry")
wide.to_csv("outputs/monthly_rankings_wide.csv")
wide.head(12)

# Overall ranking (sum of the 24 monthly scores) - used for the README headline
overall = ms.groupby("from")["monthly_score"].sum().rename("total_score").reset_index()
overall_pos = overall.sort_values(["total_score", "from"], ascending=[False, True]).head(3)
overall_neg = overall.sort_values(["total_score", "from"], ascending=[True, True]).head(3)
overall.sort_values(["total_score", "from"], ascending=[False, True]).to_csv("outputs/overall_ranking.csv", index=False)
print("TOP 3 POSITIVE (overall)\n", overall_pos.to_string(index=False))
print("\nTOP 3 NEGATIVE / lowest (overall)\n", overall_neg.to_string(index=False))

# Supplementary view: the score is volume-sensitive (people who write more mail have more chances to score), so also look at net score PER MESSAGE
per_msg = labelled.groupby("from")["msg_score"].agg(total="sum", n_messages="size", score_per_100_msgs=lambda s: s.mean() * 100).round(1)
per_msg["rank_total"] = per_msg["total"].rank(ascending=False, method="min").astype(int)
per_msg["rank_per_msg"] = per_msg["score_per_100_msgs"].rank(ascending=False, method="min").astype(int)
print("\nVolume-normalised view (score per 100 messages):\n", per_msg.sort_values("score_per_100_msgs", ascending=False).to_string())
print("Spearman rank corr (total vs per-message): %.2f" % stats.spearmanr(per_msg["total"], per_msg["score_per_100_msgs"])[0])
per_msg.to_csv("outputs/overall_ranking_per_message.csv")

# How often does each person appear in the monthly top-3 lists?
freq = rank_long.groupby(["list", "employee"]).size().unstack(0, fill_value=0)
freq["employee"] = freq.index.str.split("@").str[0]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
o = overall.sort_values("total_score"); o["employee"] = o["from"].str.split("@").str[0]
ax[0].barh(o["employee"], o["total_score"], color=["#d64545" if i < 3 else "#2e9e5b" if i >= len(o) - 3 else "#9aa5b1" for i in range(len(o))])
ax[0].set_title("Overall sentiment score (sum of 24 months)")
freq.set_index("employee")[["Top Positive", "Top Negative"]].sort_values("Top Positive").plot(kind="barh", ax=ax[1], color=["#2e9e5b", "#d64545"])
ax[1].set_title("Times in a monthly top-3 list (24 months)"); ax[1].set_ylabel("")
plt.tight_layout(); savefig("06_rankings")

# ## 6. Task 5 – Flight-risk identification
#
# **Rule (as specified):** an employee is a flight risk if they sent **≥ 4 Negative e-mails within any rolling 30-day period**, regardless of calendar months and regardless of their score.
#
# **Implementation / robustness**
#
# * Dates only have day resolution, so a 30-day window starting on day *d* covers days *d … d+29* (30 calendar days, both ends included).
# * For each employee the dates of Negative e-mails are sorted; a window starting at each negative mail is tested (equivalent to sliding the window over every possible start day). Windows are **not** reset at month boundaries.
# * The result is **cross-checked with an independent implementation** (`pandas.rolling("30D")` on a daily series) – both must agree.
# * A **sensitivity analysis** shows how the answer depends on the negative-label threshold, since that is the weakest link in the chain.

fr, windows = A.flight_risk(labelled, window_days=30, threshold=4)
fr_check = A.flight_risk_bruteforce(labelled, window_days=30, threshold=4)
assert sorted(fr["employee"]) == fr_check if len(fr) else fr_check == []
print("Flight-risk employees (>=4 negative e-mails in any rolling 30 days):", list(fr["employee"]) if len(fr) else "NONE")
print("independent rolling('30D') cross-check agrees: True\n")
mx = A.max_negatives_30d(labelled).sort_values("max_negatives_in_any_30d", ascending=False)
mx.to_csv("outputs/negatives_per_employee.csv", index=False)
fr.to_csv("outputs/flight_risk_employees.csv", index=False)
windows.to_csv("outputs/flight_risk_windows.csv", index=False)
mx

# unit test of the rule on synthetic data (edge cases: 4 mails on day 1 & day 30 -> flagged; day 1 & 31 -> not flagged; across month boundary)
def _mk(days):
    return pd.DataFrame({"from": "x", "date": pd.to_datetime("2020-01-01") + pd.to_timedelta(days, "D"), "sentiment_label": "Negative"})
assert len(A.flight_risk(_mk([0, 5, 10, 29]))[0]) == 1          # exactly 30 days span (day 0..29) -> flagged
assert len(A.flight_risk(_mk([0, 5, 10, 30]))[0]) == 0          # 31-day span -> not flagged
assert len(A.flight_risk(_mk([25, 28, 33, 40]))[0]) == 1        # straddles Jan/Feb -> flagged (months ignored)
assert len(A.flight_risk(_mk([0, 1, 2]))[0]) == 0               # only 3 mails -> not flagged
print("rule unit-tests passed")

# near misses: employees at 3 negatives in a 30-day window => 'watch list'
watch = mx[mx["max_negatives_in_any_30d"] == 3]
print("\nWatch-list (3 negatives in a 30-day window, one short of the threshold):")
print(watch.to_string(index=False))

# visual: negative e-mails over time per employee + worst-30-day count vs threshold
neg = labelled[labelled["sentiment_label"] == "Negative"]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
emps = sorted(labelled["employee"].unique())
for i, e in enumerate(emps):
    d = neg[neg["employee"] == e]["date"]; ax[0].scatter(d, [i] * len(d), color="#d64545", s=28, alpha=.8)
ax[0].set_yticks(range(len(emps))); ax[0].set_yticklabels(emps); ax[0].set_title("Negative e-mails over time"); ax[0].invert_yaxis()
mm = mx.assign(employee=mx["employee"].str.split("@").str[0]).sort_values("max_negatives_in_any_30d")
ax[1].barh(mm["employee"], mm["max_negatives_in_any_30d"], color="#4c78a8"); ax[1].axvline(4, color="red", ls="--", label="flight-risk threshold (4)")
ax[1].set_title("Worst rolling 30-day count of negative e-mails"); ax[1].legend(loc="lower right"); ax[1].set_xticks(range(0, 6))
plt.tight_layout(); savefig("07_flight_risk")

# audit: what do the *most negative* messages look like? (sanity check on label precision)
cols = ["employee", "date", "Subject", "sentiment_score", "sentiment_evidence"]
labelled[labelled.sentiment_label == "Negative"].sort_values("sentiment_score").head(8)[cols]

# **Flight-risk findings and caveats**
#
# * Under the specified rule and my labeller **no employee reaches 4 negative e-mails in a rolling 30-day window**; the highest value is **3** (several employees → watch-list above).
# * The outcome is **sensitive to labelling**: the sensitivity table (Task 1) shows that a more aggressive negative threshold (1.0) flags two employees, while the default (1.5) and stricter thresholds flag nobody. I did **not** tune the threshold until somebody was flagged – the principled default (1.5) is used and the near-misses are reported instead.
# * Many "negative" messages are mildly negative (apologies, cancelled calls, trading banter such as *"your running backs suck"*). A human review of the watch-list before any HR action is essential; this analysis is a screening tool, not a verdict.

# ## 7. Task 6 – Linear regression for sentiment trends
#
# **Goal.** Predict an employee's **monthly sentiment score** (Task 3) from message-level characteristics.
#
# **Unit of analysis:** one row per employee-month (240 rows; 230 after removing each employee's first month, which has no previous-month score).
#
# **Features** (all measurable without looking at the sentiment label):
#
# | Feature | Meaning |
# |---|---|
# | `n_messages` | message frequency in the month |
# | `avg_msg_length` | mean body length (characters) |
# | `avg_word_count` | mean words per message *(dropped if |r| > 0.9 with length)* |
# | `avg_subject_length` | mean subject length |
# | `question_share` | share of messages containing "?" |
# | `exclaim_per_msg` | exclamation marks per message |
# | `reply_fwd_share` | share of replies / forwards (Re:/Fw:) |
# | `prev_month_score` | previous month's score (momentum / autocorrelation) |
# | `month_index` | months since Jan-2010 (linear time trend) |
#
# **Caution about interpretation.** The monthly score is mechanically a function of the labels, and longer texts contain more sentiment words;
# so a relationship with length partly reflects *how the labeller measures* sentiment rather than how people feel.

mt = A.build_model_table(labelled, ms).dropna(subset=["prev_month_score"]).reset_index(drop=True)
feat_all = ["n_messages", "avg_msg_length", "avg_word_count", "avg_subject_length", "question_share", "exclaim_per_msg", "reply_fwd_share", "prev_month_score", "month_index"]
corr = mt[feat_all + ["monthly_score"]].corr()
plt.figure(figsize=(8, 6)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar=False)
plt.title("Correlation matrix (employee-month level)"); plt.tight_layout(); savefig("08_feature_correlation")
print("rows:", len(mt), "| corr(avg_msg_length, avg_word_count) = %.3f" % corr.loc["avg_msg_length", "avg_word_count"])

features = [f for f in feat_all if f != "avg_word_count"]       # near-duplicate of avg_msg_length -> avoid multicollinearity
X, y = mt[features], mt["monthly_score"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
print("train:", Xtr.shape, " test:", Xte.shape)

model = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
pred_tr, pred_te = model.predict(Xtr), model.predict(Xte)
baseline = np.full_like(yte, ytr.mean(), dtype=float)                 # predict the training mean

def metrics(yt, yp): return {"R2": r2_score(yt, yp), "RMSE": mean_squared_error(yt, yp) ** 0.5, "MAE": mean_absolute_error(yt, yp)}
res = pd.DataFrame({"train": metrics(ytr, pred_tr), "test": metrics(yte, pred_te), "test_baseline(mean)": metrics(yte, baseline)}).round(3)
cv = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()), X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
print(res.to_string()); print("\n5-fold CV R2: mean=%.3f  std=%.3f  folds=%s" % (cv.mean(), cv.std(), cv.round(3)))
res.to_csv("outputs/model_metrics.csv")

# Coefficients: raw-scale OLS table with standard errors / p-values (training data) + standardised effects
tab = A.ols_summary(Xtr.values, ytr.values, features)
tab["significant (p<0.05)"] = np.where(tab["p_value"] < 0.05, "yes", "no")
std_coef = pd.Series(model.named_steps["linearregression"].coef_, index=features, name="std_coef (per 1 SD)")
tab = tab.merge(std_coef, left_on="feature", right_index=True, how="left").round(4)
tab.to_csv("outputs/model_coefficients.csv", index=False); tab

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].scatter(yte, pred_te, alpha=.7, color="#4c78a8"); lim = [min(yte.min(), pred_te.min()) - 1, max(yte.max(), pred_te.max()) + 1]
ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlabel("actual monthly score"); ax[0].set_ylabel("predicted"); ax[0].set_title("Test set: actual vs predicted (R²=%.2f)" % r2_score(yte, pred_te))
resid = yte - pred_te
ax[1].scatter(pred_te, resid, alpha=.7, color="#e17c05"); ax[1].axhline(0, color="k", lw=1); ax[1].set_xlabel("predicted"); ax[1].set_ylabel("residual"); ax[1].set_title("Residuals vs predicted")
sc = std_coef.sort_values(); ax[2].barh(sc.index, sc.values, color=["#d64545" if v < 0 else "#2e9e5b" for v in sc.values]); ax[2].axvline(0, color="k", lw=1)
ax[2].set_title("Standardised coefficients (effect of +1 SD)")
plt.tight_layout(); savefig("09_model_performance")
print("residual normality (Shapiro-Wilk) p = %.3f ; mean residual = %.3f" % (stats.shapiro(resid).pvalue, resid.mean()))

# Robustness 1: forward-in-time split (train on the first 18 months, test on the last 6) - closer to 'forecasting'
cut = pd.Period("2011-06")
tr, te = mt[mt["month"] <= cut], mt[mt["month"] > cut]
m2 = make_pipeline(StandardScaler(), LinearRegression()).fit(tr[features], tr["monthly_score"])
print("time-based split  train n=%d test n=%d" % (len(tr), len(te)))
print("  test R2=%.3f  RMSE=%.3f  | baseline(mean) R2=%.3f RMSE=%.3f" % (
    r2_score(te["monthly_score"], m2.predict(te[features])), mean_squared_error(te["monthly_score"], m2.predict(te[features])) ** .5,
    r2_score(te["monthly_score"], np.full(len(te), tr["monthly_score"].mean())), mean_squared_error(te["monthly_score"], np.full(len(te), tr["monthly_score"].mean())) ** .5))

# Robustness 2: 'sentiment trend' = company-wide average monthly score regressed on time
trend = ms.groupby("month")["monthly_score"].mean().reset_index(); trend["t"] = range(len(trend))
lr = stats.linregress(trend["t"], trend["monthly_score"])
print("\nCompany trend: slope = %.4f points/month (p = %.3f, R2 = %.3f)" % (lr.slope, lr.pvalue, lr.rvalue ** 2))
plt.figure(figsize=(9, 3.8)); plt.plot(trend["t"], trend["monthly_score"], marker="o", label="avg monthly score")
plt.plot(trend["t"], lr.intercept + lr.slope * trend["t"], "r--", label="linear trend"); plt.xlabel("month index (0 = Jan-2010)"); plt.ylabel("avg score per employee")
plt.title("Company-wide sentiment trend"); plt.legend(); plt.tight_layout(); savefig("10_trend_regression")

# ### Model interpretation
#
# * **Fit.** On the held-out 20 % the model explains about **18 % of the variance** (test R² ≈ 0.18, RMSE ≈ 1.36 vs 1.50 for the "always predict the mean" baseline; 5-fold CV R² ≈ 0.21 ± 0.13). This is a modest improvement over the baseline, not a precise forecaster. Residuals are roughly centred and approximately normal (Shapiro-Wilk p ≈ 0.46).
# * **What matters.** Only **message frequency (`n_messages`)** is statistically significant (p < 0.001): each additional message in a month adds ≈ +0.11 to the score. This is partly *mechanical* – a score is a count of positive minus negative mails, so more mails give more opportunities to be positive – and not necessarily evidence that people who write more are happier.
# * **Not significant:** average message length (p ≈ 0.06, positive sign), exclamation marks, reply/forward share, question share, subject length, previous-month score (≈ 0.06 per point, p ≈ 0.37 – almost no month-to-month persistence) and the linear time index.
# * **Forecasting.** When the model is trained on the first 18 months and tested on the last 6, R² ≈ 0 – i.e. no better than the mean – so these features do **not** give a reliable forecast of future sentiment. The 24 points in the company-wide trend line are noisy, but they do show a small upward drift (≈ +0.024 points per employee per month, p ≈ 0.015, R² ≈ 0.24) – roughly half a point per employee over two years.
# * **Limits.** Small sample (230 rows, 10 people), labels are model-generated (errors propagate into the target), and the dates look synthetic (see EDA), so the trend describes the `date` column rather than real calendar behaviour.

# ## 8. Conclusions and limitations
#
# **Results** (all regenerated by this notebook – see `outputs/` and `README.md` for the tables)
#
# 1. **Labelling** – 76 % Neutral, 19 % Positive, 5 % Negative; ≈ 87-93 % agreement with my hand labels on 2 × 60 messages (very few non-neutral cases, so treat as indicative).
# 2. **Ranking** – overall top-3 positive: lydia.delgado, john.arnold, johnny.palmer; lowest-3: rhonda.denton, kayne.coulter, patti.thompson. Monthly lists are in `outputs/monthly_rankings.csv`. Totals are partly driven by volume (lydia.delgado sends the most mail): on a per-message basis johnny.palmer ranks first and lydia.delgado seventh, while the bottom three are unchanged.
# 3. **Flight risk** – with the rule as specified (≥ 4 negative mails in any rolling 30 days) **no employee is flagged**; six employees reach 3 (watch-list). The flag set is sensitive to the negative threshold.
# 4. **Model** – linear regression explains ~18 % of out-of-sample variance; message frequency is the only significant driver; there is a slight upward company-wide trend.
#
# **Limitations / honest caveats**
#
# * The labeller is lexicon-based: it misses sarcasm and context ("your running backs suck" is banter, "any problems?" is boiler-plate). No ground-truth labels exist; validation used my own 120 hand labels.
# * Bodies are truncated at ~1000 characters, many mails are automated/newsletter text, and the dates/senders appear to be synthetic, so conclusions about *real* employee morale should not be drawn from this dataset.
# * The best next step in a production setting is to replace/augment the lexicon with an LLM or fine-tuned transformer (`src/llm_labeler.py`) and re-run this notebook unchanged.

