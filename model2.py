"""Predictive models focused on screen time -> burnout / productivity. All trained on REAL data.

Model 1  "Quick survey"     (dataset B, n=1,222): 10 multiple-choice answers -> burnout, focus.
Model 2  "Phone stats"      (dataset D, n=345, logged): daily screen hours, unlocks, night use, age,
                            activity -> burnout, focus, distress. Inputs match what iPhone Screen Time /
                            Android Digital Wellbeing show, so a website can ask for them.
Model 3  "Personal baseline" (dataset E, 27,151 momentary reports): how much productivity changes when
                            today's phone use is above/below the person's OWN usual level.

Engineered variables (computed by predict2.py, some used as inputs):
  digital_habit_score   = mean(phone on waking, phone before bed, unprompted checks, 100 - breaks)   0-100
  excess_screen_h       = max(0, screen hours - 6)
  social_share          = social media hours / total screen hours
  unlocks_per_screen_h  = unlocks per hour of screen time (how 'fragmented' use is)
  night_share           = night (00-05) minutes / total screen minutes
  screen_deviation      = today's screen minutes per hour - person's usual (Model 3)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_validate, cross_val_predict
from sklearn.inspection import permutation_importance
from harmonize2 import build, load_E_long

HERE = Path(__file__).resolve().parent
MOD = HERE / "models"; MOD.mkdir(exist_ok=True)
RES = HERE / "results"; RES.mkdir(exist_ok=True)
SEED = 42

CANDIDATES = {
    "linear (ridge)": lambda: RidgeCV(alphas=np.logspace(-2, 3, 20)),
    "random forest": lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    "gradient boosting": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                                               l2_regularization=1.0, random_state=SEED),
}


def pipe(num, cat, est):
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return Pipeline([("pre", pre), ("est", est)])


def export_linear(model, num, cat, target, meta):
    pre, est = model.named_steps["pre"], model.named_steps["est"]
    sc, oh = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    k = len(num); coef = est.coef_
    out = {"target": target, "intercept": float(est.intercept_ - (coef[:k] * sc.mean_ / sc.scale_).sum()),
           "numeric": {n: float(c) for n, c in zip(num, coef[:k] / sc.scale_)}, "categorical": {}, "clip": [0, 100], **meta}
    i = k
    for col, levels in zip(cat, oh.categories_):
        out["categorical"][col] = {str(l): float(coef[i + j]) for j, l in enumerate(levels)}
        i += len(levels)
    return out


def fit(name, df, num, cat, targets, meta):
    X = df[num + cat]; cv = KFold(5, shuffle=True, random_state=SEED); out = {}
    for t in targets:
        y = df[t].values; m = {}
        for cname, mk in CANDIDATES.items():
            r = cross_validate(pipe(num, cat, mk()), X, y, cv=cv, scoring=("r2", "neg_mean_absolute_error"))
            m[cname] = {"cv_r2": round(float(r["test_r2"].mean()), 3), "cv_mae": round(float(-r["test_neg_mean_absolute_error"].mean()), 1)}
        m["guess_the_average_mae"] = round(float(np.abs(y - y.mean()).mean()), 1)
        lin = pipe(num, cat, CANDIDATES["linear (ridge)"]()).fit(X, y)
        joblib.dump(lin, MOD / f"{name}_{t}.joblib")
        json.dump(export_linear(lin, num, cat, t, meta), open(MOD / f"{name}_{t}.json", "w"), indent=1)
        pi = permutation_importance(lin, X, y, n_repeats=10, random_state=SEED, scoring="r2")
        m["importance_r2_drop"] = dict(sorted({c: round(float(v), 4) for c, v in zip(num + cat, pi.importances_mean)}.items(),
                                              key=lambda kv: -kv[1]))
        oof = cross_val_predict(pipe(num, cat, CANDIDATES["linear (ridge)"]()), X, y, cv=cv)
        q = pd.qcut(oof, 5, labels=False, duplicates="drop")
        m["calibration"] = pd.DataFrame({"pred": oof, "actual": y, "q": q}).groupby("q").mean().round(1).to_dict("list")
        out[t] = m
    return out


if __name__ == "__main__":
    h = build(save=False)
    # ---- Model 1: quick survey (B)
    B = h[h.dataset == "B"].copy()
    B["social_share"] = (B.social_media_h / B.screen_h).clip(0, 1)
    B["excess_screen_h"] = (B.screen_h - 6).clip(lower=0)
    num1 = ["screen_h", "social_media_h", "bedtime_phone_0_100", "waking_phone_0_100", "checking_0_100",
            "breaks_0_100", "uses_controls", "social_share", "excess_screen_h"]
    cat1 = ["age_group20", "occupation", "primary_use"]
    r1 = fit("m1_survey", B, num1, cat1, ["burnout_0_100", "focus_0_100"],
             {"trained_on": "Dataset B, 1,222 survey responses"})
    bands = {t: [round(float(B[t].quantile(q)), 1) for q in (1 / 3, 2 / 3)] for t in ["burnout_0_100", "focus_0_100"]}

    # ---- Model 2: phone stats (D)
    D = h[h.dataset == "D"].copy()
    D["unlocks_per_screen_h"] = D.unlocks_per_day / D.screen_h.clip(lower=0.5)
    D["night_share"] = (D.night_min / (D.screen_h * 60)).clip(0, 1)
    D["excess_screen_h"] = (D.screen_h - 6).clip(lower=0)
    D["active"] = D.physical_activity.map({"0-2": 0, "2-4": 1, "4-6": 2, "6-8": 3, "8+": 4})
    D = D.dropna(subset=["screen_h", "unlocks_per_day", "night_min", "active", "age"])
    num2 = ["screen_h", "excess_screen_h", "unlocks_per_day", "night_min", "age", "active"]
    cat2 = ["gender"]
    r2 = fit("m2_phone", D, num2, cat2, ["burnout_0_100", "focus_0_100", "distress_0_100"],
             {"trained_on": "Dataset D (MobileWell400+), 345 adults 18-72, phone use logged"})
    # screen-only baseline: how much do screen variables add beyond age + activity + gender?
    base = fit("m2_baseline", D, ["age", "active"], cat2, ["burnout_0_100", "focus_0_100", "distress_0_100"], {})
    bands.update({f"m2_{t}": [round(float(D[t].quantile(q)), 1) for q in (1 / 3, 2 / 3)]
                  for t in ["burnout_0_100", "focus_0_100", "distress_0_100"]})

    # ---- Model 3: personal baseline (E, within-person)
    L = load_E_long()[["person", "to", "sm", "productivity_0_100"]].dropna()
    for c in ["to", "sm", "productivity_0_100"]:
        L[c + "_dev"] = L[c] - L.groupby("person")[c].transform("mean")
    Xw = L[["to_dev", "sm_dev"]].values; yw = L.productivity_0_100_dev.values
    beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    pred = Xw @ beta
    r3 = {"slope_per_min_per_h_total": round(float(beta[0]), 3), "extra_slope_per_min_per_h_social": round(float(beta[1]), 3),
          "within_r2": round(float(1 - ((yw - pred) ** 2).sum() / (yw ** 2).sum()), 4), "obs": len(L), "people": L.person.nunique()}
    json.dump({"intercept": 0, "numeric": {"screen_dev_min_per_h": r3["slope_per_min_per_h_total"],
                                          "social_dev_min_per_h": r3["extra_slope_per_min_per_h_social"]},
               "target": "productivity change vs your usual (points)", "trained_on": "Dataset E, 27,151 momentary reports"},
              open(MOD / "m3_baseline.json", "w"), indent=1)
    json.dump(bands, open(MOD / "bands.json", "w"), indent=1)
    out = {"model1_survey": r1, "model2_phone": r2, "model2_baseline_no_screen": base, "model3_personal": r3}
    json.dump(out, open(RES / "model_metrics2.json", "w"), indent=1)
    for k, v in out.items():
        print("##", k)
        if k == "model3_personal":
            print(v); continue
        for t, m in v.items():
            print(t, {c: m[c] for c in CANDIDATES}, "guess:", m["guess_the_average_mae"])
            print("   top:", list(m["importance_r2_drop"].items())[:6])
