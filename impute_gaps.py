"""Fill gaps in the data with trend-based estimates ("educated guesses"), and flag every filled value.

Gap 1  Survey B: 165 people answered "It depends" to "How do you feel after long device use?".
       -> Predict their answer (0-3) from their other answers with a ridge regression trained on the
          1,057 people who did answer. Burnout = mean(overuse, predicted tiredness). Flag: burnout_imputed.
Gap 2  MobileWell400+: 39 adults logged only 1-6 days and were dropped.
       -> Keep those with >= 3 days. Their averages are 'shrunk' toward the group average in proportion
          to how few days they logged (empirical Bayes), so a 3-day person counts as a cautious estimate.
          Flag: phone_estimated.
Gap 3  Hours above ~9/day and age 60+ in the survey model: handled in screen_burnout_model.py
       (trend extrapolation + wider uncertainty ranges).

Outputs: data/harmonized_imputed.csv, results/imputation_report.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from harmonize2 import build, RAW, pomp

HERE = Path(__file__).resolve().parent
OUT_DATA = HERE / "harmonized_imputed.csv"
REPORT = {}

h = build(save=False)

# ------------------------------------------------------------------ Gap 1: survey B "It depends"
raw = pd.read_csv(RAW / "dw.csv")
after = raw.iloc[:, 13].map({"More productive or connected": 0, "No significant effect": 1,
                             "Slightly tired or distracted": 2, "Very tired or distracted": 3})
B = h[h.dataset == "B"].reset_index(drop=True).copy()
B["fatigue_0_3"] = after.values
B["overuse_0_100"] = pomp(raw.iloc[:, 12].map({"Never": 0, "Occasionally": 1, "Sometimes": 2, "Often": 3, "Always": 4}), 0, 4).values
num = ["screen_h", "social_media_h", "bedtime_phone_0_100", "waking_phone_0_100", "checking_0_100",
       "breaks_0_100", "uses_controls", "overuse_0_100", "focus_0_100", "wellbeing_0_100"]
cat = ["age_group20", "occupation", "primary_use"]
known = B.fatigue_0_3.notna()
imp = make_pipeline(make_column_transformer((StandardScaler(), num),
                                            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)),
                    RidgeCV(alphas=np.logspace(-2, 3, 20)))
# how good is the guess? (cross-validated on people who did answer)
oof = np.clip(cross_val_predict(imp, B.loc[known, num + cat], B.loc[known, "fatigue_0_3"],
                                cv=KFold(5, shuffle=True, random_state=42)), 0, 3)
y = B.loc[known, "fatigue_0_3"].values
REPORT["gap1_survey_it_depends"] = {
    "people_filled": int((~known).sum()), "people_used_to_learn_trend": int(known.sum()),
    "guess_error_mae_on_0_3_scale": round(float(np.abs(oof - y).mean()), 2),
    "error_if_guessing_average": round(float(np.abs(y - y.mean()).mean()), 2),
    "guess_vs_actual_correlation": round(float(np.corrcoef(oof, y)[0, 1]), 2)}
imp.fit(B.loc[known, num + cat], y)
B.loc[~known, "fatigue_0_3"] = np.clip(imp.predict(B.loc[~known, num + cat]), 0, 3)
B["burnout_imputed"] = ~known
old = B.burnout_0_100.copy()
B["burnout_0_100"] = (B.overuse_0_100 + B.fatigue_0_3 / 3 * 100) / 2
REPORT["gap1_survey_it_depends"].update({
    "avg_guessed_tiredness_0_3": round(float(B.loc[~known, "fatigue_0_3"].mean()), 2),
    "avg_tiredness_of_answerers_0_3": round(float(y.mean()), 2),
    "burnout_of_filled_people_before": round(float(old[~known].mean()), 1),
    "burnout_of_filled_people_after": round(float(B.loc[~known, "burnout_0_100"].mean()), 1)})

# ------------------------------------------------------------------ Gap 2: MobileWell short loggers
days = pd.read_csv(HERE / "derived" / "mw_days.csv")
cnt = days.groupby("participant").size()
D = h[h.dataset == "D"].copy()
short = cnt[(cnt >= 3) & (cnt < 7)].index
per = days.groupby("participant").agg(screen_h=("screen_h", "mean"), unlocks=("unlocks", "mean"),
                                      night_min=("night_min", "mean"), n=("screen_h", "size"),
                                      energy=("energy", "mean"), tension=("tension", "mean"))
# shrinkage weight k = within-person day-to-day variance / between-person variance (per variable)
full = per[per.n >= 7]
shrunk = per.loc[per.index.isin(short)].copy()
for col, dcol in [("screen_h", "screen_h"), ("unlocks", "unlocks"), ("night_min", "night_min")]:
    within = days.groupby("participant")[dcol].var().mean()
    between = full[col].var()
    k = within / between
    shrunk[col] = (shrunk.n * shrunk[col] + k * full[col].mean()) / (shrunk.n + k)
    REPORT.setdefault("gap2_mobilewell_short_loggers", {})[f"shrink_k_{col}"] = round(float(k), 2)
i = pd.read_csv(Path("/home/claude/data2/mw") / "initial_survey.csv")
def P(x): return x
base = i.set_index("participant")
add = []
for pid, r in shrunk.iterrows():
    if pid not in base.index:
        continue
    b = base.loc[pid]
    phq = b[[f"PHQ_{k}" for k in range(1, 10)]].sum(min_count=9)
    if pd.isna(phq):
        continue
    add.append({"dataset": "D", "id": pid, "age": 2023 - b.birth_year, "gender": b.gender,
                "occupation": b.current_employment, "work_mode": b.employment_type,
                "screen_h": r.screen_h, "screen_measure": "logged by app (3-6 days, estimate)",
                "unlocks_per_day": r.unlocks, "night_min": r.night_min,
                "burnout_0_100": np.nanmean([pomp(b.PHQ_4, 0, 3), 100 - r.energy]),
                "focus_0_100": 100 - pomp(b.PHQ_7, 0, 3), "distress_0_100": pomp(phq, 0, 27),
                "anxiety_0_100": pomp(b[[f"GAD_{k}" for k in range(1, 8)]].sum(min_count=7), 0, 21),
                "stress_0_100": r.tension, "work_satisfaction_0_100": pomp(b.WORK_LS, 1, 4),
                "physical_activity": b.physical_activity, "phone_estimated": True})
add = pd.DataFrame(add)
add["age_group20"] = pd.cut(add.age, [0, 19, 39, 59, 200], labels=["Under 20", "20-39", "40-59", "60+"]).astype(str)
D["phone_estimated"] = False
REPORT["gap2_mobilewell_short_loggers"].update({
    "people_added": len(add), "people_before": len(D), "people_after": len(D) + len(add),
    "added_by_age_group": add.age_group20.value_counts().to_dict()})

others = h[~h.dataset.isin(["B", "D"])]
out = pd.concat([B.drop(columns=["fatigue_0_3", "overuse_0_100"]), D, add, others], ignore_index=True)
out["burnout_imputed"] = out["burnout_imputed"].fillna(False).astype(bool)
out["phone_estimated"] = out["phone_estimated"].fillna(False).astype(bool)
out.to_csv(OUT_DATA, index=False)
json.dump(REPORT, open(HERE / "results" / "imputation_report.json", "w"), indent=1, default=str)
print(json.dumps(REPORT, indent=1, default=str))
