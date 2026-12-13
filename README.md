# Employee Sentiment Analysis

Sentiment labelling, monthly employee scoring, ranking, flight-risk detection and a linear-regression
model for **2,191 employee e-mails** (10 senders, Jan-2010 → Dec-2011, `data/test.csv`).

> **Main file:** [`Employee_Sentiment_Analysis.ipynb`](Employee_Sentiment_Analysis.ipynb) – every task is executed there,
> with section titles, commentary and observations. The notebook is shipped with its outputs already rendered.

## Repository layout

```
Employee_Sentiment_Analysis.ipynb   main notebook (Tasks 1-6, with commentary)
run_pipeline.py                     the same code as a plain script (auto-exported from the notebook)
src/sentiment.py                    text cleaning + lexicon sentiment labeller        (Task 1)
src/analytics.py                    monthly score, ranking, flight risk, OLS helpers   (Tasks 3-6)
src/llm_labeler.py                  OPTIONAL LLM labeller (needs API key; not used for submitted results)
data/test.csv                       input data (converted 1:1 from the supplied test.xlsx)
data/test.xlsx                      original file
data/validation_manual_labels.csv   120 hand-labelled messages used to sanity-check the labeller
outputs/                            all generated tables (labelled data, scores, rankings, flight risk, model)
visualization/                      10 PNG charts (EDA, rankings, flight risk, model performance)
Employee_Sentiment_Analysis_Report.docx   final report
.env.example, requirements.txt
```

## Setup & usage

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook Employee_Sentiment_Analysis.ipynb      # Run All  (≈ 20 s)
# or, without Jupyter:
python run_pipeline.py                                  # regenerates outputs/ and visualization/
```

No credentials are needed. `.env.example` is only for the optional LLM labeller
(`cp .env.example .env`, add `ANTHROPIC_API_KEY`, then `python src/llm_labeler.py`). That script was written
but **not executed** in the environment where this project was built (no internet access) – test it on a few rows first.
Everything is deterministic: re-running reproduces identical numbers.

## Methodology (short)

| Task | What was done |
|---|---|
| **1 Labelling** | Transparent weighted-lexicon labeller for business e-mail (cleaning of quoted/forwarded text and headers; ~250 weighted terms and ~20 phrases; negation, intensifiers, neutralised boiler-plate such as "best regards"/"any problems"). Positive if net score ≥ +2.0, Negative if ≤ −1.5, else Neutral. Validated on 120 hand-labelled messages (dev 60: 87 % acc.; held-out 60: 93 % acc.; very few non-neutral cases, single annotator → indicative only). |
| **2 EDA** | Structure/missing/duplicates, label distribution, monthly trend, per-employee mix, score heat-map, length/weekday/volume, anomalies (see below). |
| **3 Monthly score** | +1 / −1 / 0 per message, summed per employee per **calendar month** (grouping key = year-month, so it resets each month). Checked with assertions (totals, completeness, spot check). |
| **4 Ranking** | Per month: top-3 highest scores (score ↓, then name A-Z) and top-3 lowest (score ↑, then name A-Z). Plus an overall ranking. |
| **5 Flight risk** | ≥ 4 Negative e-mails in **any rolling 30-day window** (30 calendar days, months ignored). Cross-checked with an independent `pandas.rolling("30D")` implementation, unit-tested on edge cases, plus a threshold sensitivity analysis. |
| **6 Regression** | OLS linear regression of the employee-month score on message frequency, length, punctuation, reply share, previous-month score and time index. 80/20 split, 5-fold CV, forward-in-time split, mean-baseline comparison, coefficient p-values. |

## Results summary

**Label distribution:** Neutral 1,667 (76.1 %) · Positive 414 (18.9 %) · Negative 110 (5.0 %).

**Top three positive employees (overall score = sum of 24 monthly scores)**

| # | Employee | Score |
|---|---|---|
| 1 | lydia.delgado@enron.com | 39 |
| 2 | john.arnold@enron.com | 38 |
| 3 | johnny.palmer@enron.com | 35 |

**Top three negative employees (lowest overall scores – note none is net-negative; the gaps are small)**

| # | Employee | Score |
|---|---|---|
| 1 | rhonda.denton@enron.com | 19 |
| 2 | kayne.coulter@enron.com | 22 |
| 3 | patti.thompson@enron.com | 26 |

Month-by-month top-3 lists: `outputs/monthly_rankings.csv` (long) and `outputs/monthly_rankings_wide.csv`.
Totals depend partly on volume; per message, johnny.palmer ranks 1st and lydia.delgado 7th (`outputs/overall_ranking_per_message.csv`); the bottom three are unchanged.

**Flight risks (≥ 4 negative e-mails in any rolling 30 days): none.**
The worst window for every employee is 3 (**watch-list**: bobette.riner, don.baughman, eric.bass, johnny.palmer, rhonda.denton, sally.beck) or 2.
This is sensitive to labelling: with a more aggressive negative threshold (1.0) eric.bass and patti.thompson would be flagged
(`outputs/flight_risk_sensitivity.csv`). I deliberately did **not** tune the threshold until someone was flagged.

**Regression:** test R² = 0.18 (RMSE 1.36 vs 1.50 for the mean baseline), 5-fold CV R² = 0.21 ± 0.13. Only message frequency is
significant (+0.11 score per extra message, p < 0.001 – partly mechanical). Trained on the first 18 months, the model does no better
than the mean on the last 6 (R² ≈ 0). Company-wide there is a small upward drift of ≈ +0.024 points per employee per month (p = 0.015).

## Key insights & recommendations

1. **Sentiment is healthy but shallow**: ~19 % positive vs 5 % negative; no month has negative company-wide net sentiment, so there is no company-level morale signal here.
2. **Differences between employees are small** (19–39 points over 24 months); treat rankings as descriptive, not evaluative – they partly reflect how much e-mail someone writes.
3. **Flight-risk rule is rarely triggered** with 5 % negatives. Review the 6-person watch-list manually, and consider adding other signals (response times, volume drops, tone change vs. personal baseline).
4. **Upgrade the labeller** with an LLM / fine-tuned transformer (`src/llm_labeler.py`) before using results for any HR decision; the notebook re-runs unchanged on new labels.
5. **Data quality**: dates/senders look synthetic (see below) – validate on real timestamps before drawing business conclusions.

## Data observations / anomalies

* Exactly 91-92 messages in every month, spread evenly over all weekdays *including weekends* (30 % of mails) – unlike real corporate mail.
* Message text refers to 2000-2001 events while `date` says 2010-2011; ~45 % of rows share body text with another row, often under *different* senders. Dates/senders were evidently re-assigned.
* Bodies truncated at 999 characters; many automated notices, newsletters and "(No Subject)" mails; one external sender (`ipgdirect.com`, TradersNews commentary).

## Limitations

Lexicon-based labelling misses sarcasm/context; validation labels are mine (single annotator, small sample); regression target is derived from model-generated labels, so label noise propagates.
