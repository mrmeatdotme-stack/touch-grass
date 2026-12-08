"""
Screen time -> burnout & productivity predictive model
======================================================

One file that does everything:
    python screen_burnout_model.py train          # train, cross-validate, compare algorithms, save model
    python screen_burnout_model.py demo           # example predictions + what-if
    python screen_burnout_model.py interactive    # answer the 10 questions in the terminal

Or from your own code / a website backend:
    from screen_burnout_model import ScreenBurnoutModel
    m = ScreenBurnoutModel.load()
    m.predict({...answers...})          -> burnout, productivity, risk bands, engineered variables, tips
    m.what_if({...}, {"breaks": "Very often"})
    m.explain({...})                    -> how much each answer pushed the score up or down

Data: data/harmonized_real.csv (built by harmonize2.py from the raw files).
  Main model    : survey B, 1,222 people (screen time, habits, burnout, focus)
  Phone model   : MobileWell400+, 345 adults with app-logged screen time (weak - illustrative)
  Today-vs-usual: coefficients estimated from 27,151 momentary reports (Aalbers et al., 221 students)

Scores are 0-100. Burnout: higher = worse. Productivity (focus): higher = better.
Requires: pandas, numpy, scikit-learn, joblib.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "harmonized_imputed.csv"   # gaps filled by impute_gaps.py (flagged)
MODEL_FILE = HERE / "trained_model.joblib"
REPORT_FILE = HERE / "training_report.json"
SEED = 42

# ----------------------------------------------------------------------------------------------
# 1. Answer options -> numbers  (the common 0-100 scale used in the report)
# ----------------------------------------------------------------------------------------------
QUESTIONS = {
    "age_band":         ["Below 18", "18-24", "25-34", "35-44", "45-59", "60 and above"],
    "occupation":       ["Student", "Employed", "Self-employed / Business", "Homemaker", "Unemployed", "Other"],
    "screen_time":      ["Less than 2 hours", "2-4 hours", "4-6 hours", "6-8 hours", "8-10 hours", "10-12 hours",
                         "More than 12 hours"],
    "social_media":     ["Less than 1 hour", "1-2 hours", "2-3 hours", "3-5 hours", "More than 5 hours"],
    "primary_use":      ["Work or study", "Social media", "Entertainment", "Communication", "Gaming", "Other"],
    "phone_before_bed": ["Never", "Rarely", "Occasionally", "Sometimes", "Often", "Every day"],
    "phone_on_waking":  ["Never", "Rarely", "Sometimes", "Often", "Every day"],
    "check_unprompted": ["Never", "Rarely", "Sometimes", "Often", "Very often"],
    "breaks":           ["Never", "Rarely", "Sometimes", "Often", "Very often"],
    "uses_controls":    ["No", "Yes"],
}
QUESTION_TEXT = {
    "age_band": "Your age group",
    "occupation": "Your occupation",
    "screen_time": "Total screen time per day",
    "social_media": "Social media time per day",
    "primary_use": "Main reason you use your devices",
    "phone_before_bed": "Phone use in the 30 minutes before sleep",
    "phone_on_waking": "Checking your phone within 15 minutes of waking",
    "check_unprompted": "Checking your phone without a notification or reason",
    "breaks": "Taking intentional breaks from screens during the day",
    "uses_controls": "Using screen-time limits or controls",
}
SCREEN_H = dict(zip(QUESTIONS["screen_time"], [1.5, 3, 5, 7, 9, 11, 13]))  # band midpoints
SCREEN_H["More than 8 hours"] = 9  # wording used in the original survey
DATA_MAX_HOURS = 9                 # survey data stop here (its top answer was "More than 8 hours")
SOCIAL_H = dict(zip(QUESTIONS["social_media"], [0.5, 1.5, 2.5, 4, 6]))
BED = dict(zip(QUESTIONS["phone_before_bed"], [0, 20, 40, 60, 80, 100]))
WAKE = dict(zip(QUESTIONS["phone_on_waking"], [0, 25, 50, 75, 100]))
FREQ = dict(zip(QUESTIONS["check_unprompted"], [0, 25, 50, 75, 100]))
AGE20 = {"Below 18": "Under 20", "18-24": "20-39", "25-34": "20-39", "35-44": "20-39", "45 and above": "40-59",
         "45-59": "40-59", "60 and above": "40-59"}  # 60+ = 40-59 effect + age-trend offset (see train)

NUMERIC = ["screen_h", "social_media_h", "bedtime_phone_0_100", "waking_phone_0_100", "checking_0_100",
           "breaks_0_100", "uses_controls", "social_share", "excess_screen_h"]
CATEGORICAL = ["age_group20", "occupation", "primary_use"]
TARGETS = {"burnout": "burnout_0_100", "productivity": "focus_0_100"}


def _norm(s) -> str:
    return str(s).replace("–", "-").strip()


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Common variables calculated from the raw answers (same formulas in training and prediction)."""
    d = df.copy()
    d["social_share"] = (d["social_media_h"] / d["screen_h"]).clip(0, 1)          # share of screen time on social
    d["excess_screen_h"] = (d["screen_h"] - 6).clip(lower=0)                      # hours above the 6 h plateau
    d["digital_habit_score"] = (d["waking_phone_0_100"] + d["bedtime_phone_0_100"] +
                                d["checking_0_100"] + 100 - d["breaks_0_100"]) / 4  # 0 healthy .. 100 risky
    d["screen_load_index"] = d["screen_h"].clip(0, 12) / 12 * 100                 # 0-100
    return d


def answers_to_row(a: dict) -> pd.DataFrame:
    """Validate a dict of answers and turn it into one model-ready row."""
    a = {k: _norm(v) if not isinstance(v, bool) else v for k, v in a.items()}
    for q in ["screen_time", "social_media", "phone_before_bed", "phone_on_waking", "check_unprompted", "breaks"]:
        if a.get(q) not in QUESTIONS[q] and not (q == "screen_time" and a.get(q) in SCREEN_H):
            raise ValueError(f"'{q}' must be one of {QUESTIONS[q]} (got {a.get(q)!r})")
    uc = a.get("uses_controls", False)
    row = {
        "age_group20": AGE20.get(a.get("age_band", "18-24"), "20-39"),
        "occupation": a.get("occupation", "Employed"),
        "primary_use": a.get("primary_use", "Other"),
        "screen_h": SCREEN_H[a["screen_time"]],
        "social_media_h": SOCIAL_H[a["social_media"]],
        "bedtime_phone_0_100": BED[a["phone_before_bed"]],
        "waking_phone_0_100": WAKE[a["phone_on_waking"]],
        "checking_0_100": FREQ[a["check_unprompted"]],
        "breaks_0_100": FREQ[a["breaks"]],
        "uses_controls": 1 if (uc is True or str(uc).lower() in ("yes", "true", "1")) else 0,
        "age60": 1 if a.get("age_band") == "60 and above" else 0,   # flag, not a model input
    }
    return engineer(pd.DataFrame([row]))


# ----------------------------------------------------------------------------------------------
# 2. Training
# ----------------------------------------------------------------------------------------------
ALGORITHMS = {
    "linear (ridge)": lambda: RidgeCV(alphas=np.logspace(-2, 3, 20)),
    "random forest": lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    "gradient boosting": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                                               l2_regularization=1.0, random_state=SEED),
}


def make_pipeline(est, num=NUMERIC, cat=CATEGORICAL) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return Pipeline([("prep", pre), ("model", est)])


def evaluate(X, y, num, cat) -> dict:
    cv = KFold(5, shuffle=True, random_state=SEED)
    out = {}
    for name, mk in ALGORITHMS.items():
        r = cross_validate(make_pipeline(mk(), num, cat), X, y, cv=cv, scoring=("r2", "neg_mean_absolute_error"))
        out[name] = {"r2": round(float(r["test_r2"].mean()), 3),
                     "mae": round(float(-r["test_neg_mean_absolute_error"].mean()), 1)}
    out["baseline_mae_guess_average"] = round(float(np.abs(y - y.mean()).mean()), 1)
    return out


def linear_coefs(pipe) -> dict:
    """Ridge pipeline -> intercept + weights in ORIGINAL units (hours, 0-100 points, yes/no switches)."""
    est, pre = pipe.named_steps["model"], pipe.named_steps["prep"]
    sc, oh = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    k = len(NUMERIC)
    t = {"intercept": float(est.intercept_ - (est.coef_[:k] * sc.mean_ / sc.scale_).sum()),
         "numeric": dict(zip(NUMERIC, map(float, est.coef_[:k] / sc.scale_))), "categorical": {}}
    i = k
    for col, levels in zip(CATEGORICAL, oh.categories_):
        t["categorical"][col] = {str(l): float(est.coef_[i + j]) for j, l in enumerate(levels)}
        i += len(levels)
    return t


def score_linear(c: dict, x: dict) -> float:
    y = c["intercept"] + sum(w * float(x[k]) for k, w in c["numeric"].items())
    return y + sum(lv.get(str(x[k]), 0.0) for k, lv in c["categorical"].items())


@dataclass
class ScreenBurnoutModel:
    models: dict = field(default_factory=dict)        # target -> fitted Pipeline
    bands: dict = field(default_factory=dict)         # target -> [low/moderate cut, moderate/high cut]
    phone_models: dict = field(default_factory=dict)  # secondary, logged phone stats
    report: dict = field(default_factory=dict)
    boot: dict = field(default_factory=dict)          # target -> list of coefficient sets (uncertainty)
    age60_offset: dict = field(default_factory=dict)  # target -> points added for 60+ (trend estimate)

    N_BOOT = 200
    WIDEN_PER_HOUR_BEYOND = 2.75  # extra +/- points per hour past the data (gap between equally good curves)
    WIDEN_AGE60 = 3.0             # extra +/- points for the 60+ estimate

    # Today-vs-usual coefficients, estimated in model2.py from 27,151 momentary reports
    # (productivity points per extra phone minute per hour above your own average)
    TODAY_PER_MIN = -0.268
    TODAY_SOCIAL_EXTRA_PER_MIN = -0.292

    # ---------------- training ----------------
    @classmethod
    def train(cls, data_path: Path = DATA, verbose: bool = True) -> "ScreenBurnoutModel":
        h = pd.read_csv(data_path, low_memory=False)
        B = engineer(h[h["dataset"] == "B"].dropna(subset=NUMERIC[:6] + list(TARGETS.values())))
        X = B[NUMERIC + CATEGORICAL]
        self = cls()
        self.report["main_model"] = {"trained_on": f"Survey B, {len(B)} people", "targets": {}}
        for name, col in TARGETS.items():
            y = B[col].values
            scores = evaluate(X, y, NUMERIC, CATEGORICAL)
            best = max(ALGORITHMS, key=lambda a: scores[a]["r2"])
            model = make_pipeline(ALGORITHMS[best]()).fit(X, y)
            oof = cross_val_predict(make_pipeline(ALGORITHMS[best]()), X, y, cv=KFold(5, shuffle=True, random_state=SEED))
            q = pd.qcut(oof, 5, labels=False, duplicates="drop")
            calib = pd.DataFrame({"predicted": oof, "actual": y, "q": q}).groupby("q").mean().round(1)
            self.models[name] = model
            self.bands[name] = [round(float(np.quantile(y, 1 / 3)), 1), round(float(np.quantile(y, 2 / 3)), 1)]
            self.report["main_model"]["targets"][name] = {
                "algorithm_comparison": scores, "chosen": best,
                "calibration_by_quintile": calib.to_dict("list")}
            if verbose:
                print(f"\n[{name}] 5-fold cross-validation on {len(B)} people")
                for a in ALGORITHMS:
                    print(f"   {a:18s} R2 = {scores[a]['r2']:.3f}   typical error = +/-{scores[a]['mae']}")
                print(f"   guessing the average:  typical error = +/-{scores['baseline_mae_guess_average']}")
                print(f"   -> chosen: {best}")
            # bootstrap: refit on 200 resampled datasets -> spread of plausible coefficient sets
            rng = np.random.default_rng(SEED)
            self.boot[name] = []
            for _ in range(self.N_BOOT):
                idx = rng.integers(0, len(B), len(B))
                bp = make_pipeline(ALGORITHMS["linear (ridge)"]()).fit(X.iloc[idx], y[idx])
                self.boot[name].append(linear_coefs(bp))

        # secondary: logged phone stats (MobileWell400+)
        D = h[h["dataset"] == "D"].copy()
        D["active"] = D["physical_activity"].map({"0-2": 0, "2-4": 1, "4-6": 2, "6-8": 3, "8+": 4})
        D["excess_screen_h"] = (D["screen_h"] - 6).clip(lower=0)
        pnum, pcat = ["screen_h", "excess_screen_h", "unlocks_per_day", "night_min", "age", "active"], ["gender"]
        D = D.dropna(subset=pnum)
        # age trend for 60+ (survey B has no 60+ group): difference between 60+ and 40-59 in the logged data
        for name, col in TARGETS.items():
            g = D.groupby("age_group20")[col].mean()
            self.age60_offset[name] = round(float(g["60+"] - g["40-59"]), 2)
        self.report["age60_offset_from_mobilewell"] = self.age60_offset
        if "burnout_imputed" in B:
            self.report["main_model"]["filled_gaps"] = {"survey_people_with_trend_filled_answer": int(B.burnout_imputed.sum())}
        if "phone_estimated" in D:
            self.report.setdefault("phone_model", {})["estimated_from_3_to_6_days"] = int(D.phone_estimated.sum())
        self.report.setdefault("phone_model", {}).update({"trained_on": f"MobileWell400+, {len(D)} adults (logged)", "targets": {}})
        for name, col in {"burnout": "burnout_0_100", "productivity": "focus_0_100", "distress": "distress_0_100"}.items():
            sc = evaluate(D[pnum + pcat], D[col].values, pnum, pcat)
            self.phone_models[name] = make_pipeline(ALGORITHMS["linear (ridge)"](), pnum, pcat).fit(D[pnum + pcat], D[col])
            self.report["phone_model"]["targets"][name] = sc["linear (ridge)"]
        if verbose:
            print("\n[phone model, logged data] R2:",
                  {k: v["r2"] for k, v in self.report["phone_model"]["targets"].items()},
                  "-> weak; show as illustrative only")
        return self

    # ---------------- persistence ----------------
    def save(self, path: Path = MODEL_FILE):
        joblib.dump({"models": self.models, "bands": self.bands, "phone_models": self.phone_models,
                     "report": self.report, "boot": self.boot, "age60_offset": self.age60_offset}, path)
        json.dump(self.report, open(REPORT_FILE, "w"), indent=1)
        self.export_json(HERE / "model_coefficients.json")

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> "ScreenBurnoutModel":
        if not Path(path).exists():
            m = cls.train(verbose=False); m.save(); return m
        d = joblib.load(path)
        return cls(models=d["models"], bands=d["bands"], phone_models=d["phone_models"], report=d["report"],
                   boot=d.get("boot", {}), age60_offset=d.get("age60_offset", {}))

    def export_json(self, path: Path):
        """Linear coefficients in original units - lets a JavaScript-only site compute the same scores,
        plus the bootstrap sets and gap-filling settings so the site can show the same ranges."""
        out = {"bands": self.bands, "targets": {n: linear_coefs(p) for n, p in self.models.items()},
               "boot": {n: [{"intercept": round(c["intercept"], 4),
                             "numeric": {k: round(v, 5) for k, v in c["numeric"].items()},
                             "categorical": {k: {a: round(b, 4) for a, b in v.items()} for k, v in c["categorical"].items()}}
                            for c in sets] for n, sets in self.boot.items()},
               "age60_offset": self.age60_offset, "data_max_hours": DATA_MAX_HOURS,
               "widen_per_hour_beyond": self.WIDEN_PER_HOUR_BEYOND, "widen_age60": self.WIDEN_AGE60}
        json.dump(out, open(path, "w"))

    # ---------------- prediction ----------------
    @staticmethod
    def _band(v, cuts):
        return "Low" if v < cuts[0] else "Moderate" if v < cuts[1] else "High"

    def predict(self, answers: dict) -> dict:
        row = answers_to_row(answers)
        X = row[NUMERIC + CATEGORICAL]
        r = row.iloc[0]
        x = r.to_dict()
        beyond = max(0.0, float(r.screen_h) - DATA_MAX_HOURS)
        notes, out = [], {}
        if beyond:
            notes.append(f"Screen time above {DATA_MAX_HOURS} h/day is beyond the survey data: the score follows "
                         "the trend line and the range is widened.")
        if r.age60:
            notes.append("No 60+ group in the survey: the 40-59 result is adjusted by the age trend seen in "
                         "logged data (MobileWell400+), and the range is widened.")
        for name in TARGETS:
            off = self.age60_offset.get(name, 0.0) if r.age60 else 0.0
            v = float(self.models[name].predict(X)[0]) + off
            sims = np.array([score_linear(c, x) for c in self.boot.get(name, [])]) + off
            lo, hi = (np.percentile(sims, [2.5, 97.5]) if len(sims) else (v, v))
            widen = self.WIDEN_PER_HOUR_BEYOND * beyond + (self.WIDEN_AGE60 if r.age60 else 0.0)
            out[name] = (float(np.clip(v, 0, 100)), float(np.clip(lo - widen, 0, 100)), float(np.clip(hi + widen, 0, 100)))
        b, p = out["burnout"][0], out["productivity"][0]
        return {
            "burnout_score": round(b, 1),
            "burnout_range": [round(out["burnout"][1], 1), round(out["burnout"][2], 1)],
            "burnout_risk": self._band(b, self.bands["burnout"]),
            "productivity_score": round(p, 1),
            "productivity_range": [round(out["productivity"][1], 1), round(out["productivity"][2], 1)],
            "productivity_level": self._band(p, self.bands["productivity"]),
            "estimate_type": "educated guess beyond the data" if notes else "within the data",
            "estimate_notes": notes,
            "engineered_variables": {
                "screen_hours_per_day": float(r.screen_h), "social_media_hours_per_day": float(r.social_media_h),
                "social_share": round(float(r.social_share), 2), "excess_screen_hours": float(r.excess_screen_h),
                "digital_habit_score": round(float(r.digital_habit_score), 1),
                "screen_load_index": round(float(r.screen_load_index), 1)},
            "top_tips": self.tips(answers),
            "accuracy_note": ("Range = where the average for people with your answers most likely falls (95%). "
                              "One person can differ by about +/-18 points. A screening estimate, not a diagnosis."),
        }

    def explain(self, answers: dict) -> dict:
        """Points each input adds to burnout, versus an average person (linear model only)."""
        pipe = self.models["burnout"]
        est = pipe.named_steps["model"]
        if not hasattr(est, "coef_"):
            return {}
        X = answers_to_row(answers)[NUMERIC + CATEGORICAL]
        z = pipe.named_steps["prep"].transform(X)[0]
        contrib = {k: round(float(v), 1) for k, v in zip(NUMERIC, z[:len(NUMERIC)] * est.coef_[:len(NUMERIC)])}
        return dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))

    def what_if(self, answers: dict, changes: dict) -> dict:
        before, after = self.predict(answers), self.predict({**answers, **changes})
        return {"changes": changes,
                "burnout": f"{before['burnout_score']} -> {after['burnout_score']} "
                           f"({after['burnout_score'] - before['burnout_score']:+.1f})",
                "productivity": f"{before['productivity_score']} -> {after['productivity_score']} "
                                f"({after['productivity_score'] - before['productivity_score']:+.1f})"}

    def tips(self, answers: dict, n: int = 3) -> list[str]:
        """Rank the changeable habits by how many burnout points improving them would save."""
        better = {"breaks": "Very often", "phone_on_waking": "Never", "check_unprompted": "Rarely",
                  "phone_before_bed": "Rarely", "screen_time": "2-4 hours", "social_media": "1-2 hours"}
        text = {"breaks": "Take short screen breaks through the day (strongest protective habit).",
                "phone_on_waking": "Wait 15+ minutes after waking before picking up your phone.",
                "check_unprompted": "Turn off non-essential notifications to cut unprompted checking.",
                "phone_before_bed": "Keep the phone away in the 30 minutes before sleep, especially after midnight.",
                "screen_time": "Bring total screen time toward 2-4 hours; burnout rises fastest up to ~6 h/day.",
                "social_media": "Cap social media - it costs about twice as much productivity per minute."}
        base = self.predict_raw(answers)
        gains = []
        for k, v in better.items():
            if _norm(answers.get(k)) == v:
                continue
            gains.append((base - self.predict_raw({**answers, k: v}), k))
        return [text[k] for g, k in sorted(gains, reverse=True)[:n] if g > 0.5]

    def predict_raw(self, answers: dict) -> float:
        return float(self.models["burnout"].predict(answers_to_row(answers)[NUMERIC + CATEGORICAL])[0])

    # ---------------- secondary models ----------------
    def predict_from_phone_stats(self, screen_h: float, unlocks_per_day: float, night_min: float,
                                 age: int, activity: str = "2-4", gender: str = "female") -> dict:
        """From iPhone Screen Time / Android Digital Wellbeing numbers. Weak model (R2 < 0.05)."""
        X = pd.DataFrame([{"screen_h": screen_h, "excess_screen_h": max(0, screen_h - 6),
                           "unlocks_per_day": unlocks_per_day, "night_min": night_min, "age": age,
                           "active": {"0-2": 0, "2-4": 1, "4-6": 2, "6-8": 3, "8+": 4}.get(activity, 1),
                           "gender": gender}])
        out = {k: round(float(np.clip(m.predict(X)[0], 0, 100)), 1) for k, m in self.phone_models.items()}
        out["note"] = "Logged phone stats explain under 5% of differences between people - illustrative only."
        return out

    def today_vs_usual(self, phone_min_per_hour_today: float, phone_min_per_hour_usual: float,
                       social_min_today: float = 0, social_min_usual: float = 0) -> dict:
        """Expected productivity change (0-100 points) vs your own normal level."""
        d = self.TODAY_PER_MIN * (phone_min_per_hour_today - phone_min_per_hour_usual) + \
            self.TODAY_SOCIAL_EXTRA_PER_MIN * (social_min_today - social_min_usual)
        return {"productivity_change_points": round(d, 1)}


# ----------------------------------------------------------------------------------------------
# 3. Command line
# ----------------------------------------------------------------------------------------------
DEMO = {"age_band": "18-24", "occupation": "Student", "screen_time": "6-8 hours", "social_media": "3-5 hours",
        "primary_use": "Social media", "phone_before_bed": "Every day", "phone_on_waking": "Often",
        "check_unprompted": "Often", "breaks": "Rarely", "uses_controls": "No"}


def _demo(m: ScreenBurnoutModel):
    print("\n=== Example person ===")
    print(json.dumps(m.predict(DEMO), indent=2))
    print("\n=== What pushes their burnout score (points vs an average person) ===")
    print(json.dumps(m.explain(DEMO), indent=2))
    print("\n=== What if they changed three habits but kept the same screen time? ===")
    print(json.dumps(m.what_if(DEMO, {"breaks": "Very often", "phone_on_waking": "Rarely",
                                      "check_unprompted": "Rarely"}), indent=2))
    heavy = {**DEMO, "screen_time": "More than 12 hours"}
    print("\n=== Same person at 12+ hours a day (beyond the data) ===")
    print(json.dumps({k: m.predict(heavy)[k] for k in ["burnout_score", "burnout_range", "productivity_score",
                                                       "productivity_range", "estimate_type", "estimate_notes"]}, indent=2))
    older = {**DEMO, "age_band": "60 and above", "occupation": "Employed"}
    print("\n=== A 60+ person with the same habits (trend estimate) ===")
    print(json.dumps({k: m.predict(older)[k] for k in ["burnout_score", "burnout_range", "productivity_score",
                                                       "productivity_range", "estimate_type"]}, indent=2))
    print("\n=== Phone-stats model (weak) ===")
    print(m.predict_from_phone_stats(screen_h=6.5, unlocks_per_day=80, night_min=60, age=30, activity="0-2"))
    print("\n=== Today vs usual: 25 vs 15 phone min/hour, 6 vs 4 of them social ===")
    print(m.today_vs_usual(25, 15, 6, 4))


def _interactive(m: ScreenBurnoutModel):
    answers = {}
    for q, opts in QUESTIONS.items():
        print(f"\n{QUESTION_TEXT[q]}")
        for i, o in enumerate(opts, 1):
            print(f"  {i}. {o}")
        while True:
            c = input("Choose a number: ").strip()
            if c.isdigit() and 1 <= int(c) <= len(opts):
                answers[q] = opts[int(c) - 1]; break
    print(json.dumps(m.predict(answers), indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "train":
        model = ScreenBurnoutModel.train(); model.save()
        print(f"\nSaved {MODEL_FILE.name}, {REPORT_FILE.name}, model_coefficients.json")
    elif cmd == "interactive":
        _interactive(ScreenBurnoutModel.load())
    else:
        _demo(ScreenBurnoutModel.load())
