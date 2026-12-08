"""Common schema for the four real datasets (B, C, D, E). Dataset A (simulated) is excluded.

Every outcome is POMP-scaled 0-100: (x - scale min) / (scale max - scale min) * 100.
Direction: burnout / distress / anxiety / fatigue -> higher = worse; focus / productivity / satisfaction -> higher = better.

B  Digital wellbeing survey (n=1,222, self-report bands)
C  Vietnam social-media survey with DBS-24 digital burnout scale (n=456, ages 18-29)
D  MobileWell400+ (adults 18-72, phone screen time LOGGED by app, PHQ-9, GAD-7, daily energy)
E  Aalbers et al. smartphone-logging + procrastination study (221 students, 27,151 momentary reports)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/claude/work")
from savreader import read_sav  # noqa: E402

RAW = Path("/home/claude/data")
MW = HERE / "derived"
E_DIR = Path("/home/claude/data2/21ffe168-r4jtc/osfdata/OSF data")
AGE_BINS = [0, 19, 39, 59, 200]
AGE_LABELS = ["Under 20", "20-39", "40-59", "60+"]

pomp = lambda x, lo, hi: (pd.to_numeric(x, errors="coerce") - lo) / (hi - lo) * 100
age20 = lambda a: pd.cut(a, AGE_BINS, labels=AGE_LABELS).astype(str)


def load_B():
    d = pd.read_csv(RAW / "dw.csv")
    d.columns = ["ts", "age_band", "occupation", "screen", "social", "use", "check", "bed", "wake",
                 "breaks", "controls", "distract", "overuse", "after", "wb"]
    M = {"screen": {"Less than 2 hours": 1.5, "2–4 hours": 3, "4–6 hours": 5, "6–8 hours": 7, "More than 8 hours": 9},
         "social": {"Less than 1 hour": 0.5, "1–2 hours": 1.5, "2–3 hours": 2.5, "3–5 hours": 4, "More than 5 hours": 6},
         "f5": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Very often": 4},
         "bed": {"Never": 0, "Rarely": 1, "Occasionally": 2, "Sometimes": 3, "Often": 4, "Every day": 5},
         "wake": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Every day": 4},
         "dis": {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4},
         "over": {"Never": 0, "Occasionally": 1, "Sometimes": 2, "Often": 3, "Always": 4},
         "after": {"More productive or connected": 0, "No significant effect": 1,
                   "Slightly tired or distracted": 2, "Very tired or distracted": 3},
         "wb": {"Very Poor": 0, "Poor": 1, "Average": 2, "Good": 3, "Excellent": 4},
         "age": {"Below 18": "Under 20", "18–24": "20-39", "25–34": "20-39", "35–44": "20-39", "45 and above": "40-59"}}
    over, fat = pomp(d.overuse.map(M["over"]), 0, 4), pomp(d["after"].map(M["after"]), 0, 3)
    return pd.DataFrame({
        "dataset": "B", "id": ["B%04d" % k for k in range(len(d))],
        "age_group20": d.age_band.map(M["age"]), "age_band_native": d.age_band, "occupation": d.occupation,
        "screen_h": d.screen.map(M["screen"]), "social_media_h": d.social.map(M["social"]),
        "screen_measure": "self-report band", "primary_use": d.use,
        "burnout_0_100": pd.concat([over, fat], axis=1).mean(axis=1),
        "focus_0_100": 100 - pomp(d.distract.map(M["dis"]), 0, 4),
        "wellbeing_0_100": pomp(d.wb.map(M["wb"]), 0, 4),
        "bedtime_phone_0_100": pomp(d.bed.map(M["bed"]), 0, 5),
        "waking_phone_0_100": pomp(d.wake.map(M["wake"]), 0, 4),
        "checking_0_100": pomp(d.check.map(M["f5"]), 0, 4),
        "breaks_0_100": pomp(d.breaks.map(M["f5"]), 0, 4),
        "uses_controls": d.controls.isin(["Yes, occasionally", "Yes, regularly"]).astype(int),
    })


def load_C():
    d, _ = read_sav(RAW / "spss.sav")
    items = [f"KTSLH{k}" for k in range(1, 13)] + [f"KTSTH{k}" for k in range(1, 7)] + [f"KTSCX{k}" for k in range(1, 7)]
    sm = {1: 0.5, 2: 2, 3: 5, 4: 8.5, 5: 11}
    return pd.DataFrame({
        "dataset": "C", "id": ["C%04d" % k for k in range(len(d))], "age_group20": "20-39",
        "age_band_native": d.TUOI.map({1: "18-22", 2: "23-25", 3: "26-29"}),
        "gender": d.GIOITINH.map({1: "Male", 2: "Female"}),
        "occupation": d["TÌNHTRANGCONGVIEC"].map({1: "Student", 2: "Employed", 3: "Not working"}),
        "social_media_h": d.TSMXH.map(sm), "screen_measure": "self-report band",
        "social_media_band": d.TSMXH.map({1: "<1h", 2: "1-3h", 3: "4-6h", 4: "7-10h", 5: ">10h"}),
        "burnout_0_100": pomp(d[items].mean(axis=1), 1, 5),
        "dbs_aging_0_100": pomp(d[items[:12]].mean(axis=1), 1, 5),
        "dbs_deprivation_0_100": pomp(d[items[12:18]].mean(axis=1), 1, 5),
        "dbs_exhaustion_0_100": pomp(d[items[18:]].mean(axis=1), 1, 5),
        "stress_0_100": pomp(d.STRESS, 1, 5),
    })


def load_D():
    p = pd.read_csv(MW / "mw_people.csv")
    fatigue = pomp(p.phq_fatigue, 0, 3)
    low_energy = 100 - p.energy  # daily energetic arousal is already 0-100
    return pd.DataFrame({
        "dataset": "D", "id": p.participant, "age": p.age, "age_group20": age20(p.age),
        "age_band_native": p.age.astype(int).astype(str), "gender": p.gender,
        "occupation": p.current_employment, "work_mode": p.employment_type,
        "screen_h": p.screen_h, "screen_measure": "logged by app", "unlocks_per_day": p.unlocks,
        "night_min": p.night_min, "morning_lag_min": p.morning_lag_min,
        "burnout_0_100": pd.concat([fatigue, low_energy], axis=1).mean(axis=1),
        "focus_0_100": 100 - pomp(p.phq_concentration, 0, 3),
        "distress_0_100": pomp(p.phq9, 0, 27), "anxiety_0_100": pomp(p.gad7, 0, 21),
        "stress_0_100": p.tension, "work_satisfaction_0_100": pomp(p.work_ls, 1, 4),
        "wellbeing_0_100": pomp(p.flourishing, 8, 56), "loneliness_0_100": pomp(p.loneliness, 3, 9),
        "physical_activity": p.physical_activity, "income": p.income,
    })


E_CATS = {"to": "Total", "sm": "Social media", "vs": "Video streaming", "me": "Messengers",
          "br": "Browsers", "ga": "Games", "no": "Notifications", "fr": "Fragmentation"}


def load_E_long():
    """Momentary data: one row per survey, usage in minutes per hour since the last survey."""
    # all eight files share the same row order (person, p, time); take each usage column by position
    out = pd.read_csv(E_DIR / "to.csv", sep=r"\s+", header=None, names=["person", "to", "p", "time"]).replace(999, np.nan)
    for k in E_CATS:
        if k == "to":
            continue
        col = pd.read_csv(E_DIR / f"{k}.csv", sep=r"\s+", header=None)[1].replace(999, np.nan)
        out[k] = col.values
    out["productivity_0_100"] = 100 - pomp(out.p, 1, 7)  # procrastination 1-7 reversed
    return out


def load_E():
    L = load_E_long()
    pm = L.groupby("person").agg(screen_min_per_h=("to", "mean"), social_min_per_h=("sm", "mean"),
                                 productivity_0_100=("productivity_0_100", "mean")).reset_index()
    pm["screen_h"] = pm.screen_min_per_h * 15 / 60  # ~15 waking hours, as in the paper
    pm["social_media_h"] = pm.social_min_per_h * 15 / 60
    return pd.DataFrame({"dataset": "E", "id": "E" + pm.person.astype(str), "age_group20": "20-39",
                         "occupation": "Student", "screen_h": pm.screen_h, "social_media_h": pm.social_media_h,
                         "screen_measure": "logged by app", "focus_0_100": pm.productivity_0_100})


def build(save=True):
    h = pd.concat([load_B(), load_C(), load_D(), load_E()], ignore_index=True)
    if save:
        h.to_csv(HERE / "harmonized_real.csv", index=False)
    return h


if __name__ == "__main__":
    h = build()
    print(h.groupby("dataset").size())
    print(h.groupby(["dataset", "age_group20"]).size())
    print(h.groupby("dataset")[["screen_h", "social_media_h", "burnout_0_100", "focus_0_100", "distress_0_100"]].mean().round(1))
