"""Website-ready predictions. Reads only the JSON files in models/ (no scikit-learn at runtime).
predict.js mirrors this file line for line for a browser-only site.

    from predict2 import quick_survey, phone_stats, today_vs_usual
"""
import json
from pathlib import Path

MOD = Path(__file__).resolve().parent / "models"
J = lambda n: json.load(open(MOD / n))
M1 = {t: J(f"m1_survey_{t}.json") for t in ["burnout_0_100", "focus_0_100"]}
M2 = {t: J(f"m2_phone_{t}.json") for t in ["burnout_0_100", "focus_0_100", "distress_0_100"]}
M3 = J("m3_baseline.json")
BANDS = J("bands.json")

SCREEN = {"Less than 2 hours": 1.5, "2-4 hours": 3, "4-6 hours": 5, "6-8 hours": 7, "More than 8 hours": 9}
SOCIAL = {"Less than 1 hour": 0.5, "1-2 hours": 1.5, "2-3 hours": 2.5, "3-5 hours": 4, "More than 5 hours": 6}
BED = {"Never": 0, "Rarely": 20, "Occasionally": 40, "Sometimes": 60, "Often": 80, "Every day": 100}
WAKE = {"Never": 0, "Rarely": 25, "Sometimes": 50, "Often": 75, "Every day": 100}
FREQ5 = {"Never": 0, "Rarely": 25, "Sometimes": 50, "Often": 75, "Very often": 100}
AGE20 = {"Below 18": "Under 20", "18-24": "20-39", "25-34": "20-39", "35-44": "20-39", "45 and above": "40-59"}
ACTIVE = {"0-2": 0, "2-4": 1, "4-6": 2, "6-8": 3, "8+": 4}  # hours of physical activity per week


def _score(m, x):
    y = m["intercept"] + sum(c * float(x[k]) for k, c in m["numeric"].items())
    y += sum(levels.get(str(x.get(k)), 0.0) for k, levels in m["categorical"].items())
    return max(0.0, min(100.0, y))


def _band(v, cuts, higher_is_worse=True):
    lab = ["Low", "Moderate", "High"]
    return lab[0] if v < cuts[0] else lab[1] if v < cuts[1] else lab[2]


TIPS = {
    "breaks_0_100": "Take short screen breaks during the day - the strongest protective habit in the data.",
    "waking_phone_0_100": "Wait 15+ minutes after waking before picking up your phone.",
    "checking_0_100": "Turn off non-essential notifications to cut unprompted checking.",
    "screen_h": "Trim total screen time - burnout rises fastest up to about 6 h/day.",
    "night_min": "Avoid phone use after midnight - heavy night users report more distress and anxiety.",
}


def quick_survey(a):
    """Model 1. a = dict of the 10 multiple-choice answers (see keys below)."""
    n = lambda s: str(s).replace("–", "-")
    x = {"age_group20": AGE20.get(n(a.get("age_band")), "20-39"), "occupation": a.get("occupation", "Employed"),
         "primary_use": a.get("primary_use", "Other"), "screen_h": SCREEN[n(a["screen_time"])],
         "social_media_h": SOCIAL[n(a["social_media"])], "bedtime_phone_0_100": BED[a["phone_before_bed"]],
         "waking_phone_0_100": WAKE[a["phone_on_waking"]], "checking_0_100": FREQ5[a["check_unprompted"]],
         "breaks_0_100": FREQ5[a["breaks"]], "uses_controls": 1 if a.get("uses_controls") else 0}
    x["social_share"] = min(1.0, x["social_media_h"] / x["screen_h"])
    x["excess_screen_h"] = max(0.0, x["screen_h"] - 6)
    x["digital_habit_score"] = (x["waking_phone_0_100"] + x["bedtime_phone_0_100"] + x["checking_0_100"]
                                + 100 - x["breaks_0_100"]) / 4
    b, f = _score(M1["burnout_0_100"], x), _score(M1["focus_0_100"], x)
    risky = sorted(["breaks_0_100", "waking_phone_0_100", "checking_0_100", "screen_h"],
                   key=lambda k: -(abs(M1["burnout_0_100"]["numeric"][k]) *
                                   ((100 - x[k]) if k == "breaks_0_100" else x[k] * (1 if k != "screen_h" else 11))))
    return {"burnout": round(b, 1), "burnout_band": _band(b, BANDS["burnout_0_100"]),
            "focus": round(f, 1), "focus_band": _band(f, BANDS["focus_0_100"]),
            "digital_habit_score": round(x["digital_habit_score"], 1), "excess_screen_h": x["excess_screen_h"],
            "social_share": round(x["social_share"], 2), "tips": [TIPS[k] for k in risky[:3]],
            "note": "Typical error about +/-18 points; a screening estimate, not a diagnosis."}


def phone_stats(a):
    """Model 2. a = {screen_h, unlocks_per_day, night_min, age, activity ('0-2'..'8+'), gender}. Weak model."""
    x = {"screen_h": a["screen_h"], "excess_screen_h": max(0.0, a["screen_h"] - 6),
         "unlocks_per_day": a["unlocks_per_day"], "night_min": a.get("night_min", 20), "age": a["age"],
         "active": ACTIVE.get(a.get("activity", "2-4"), 1), "gender": a.get("gender", "female")}
    out = {t.replace("_0_100", ""): round(_score(m, x), 1) for t, m in M2.items()}
    out["unlocks_per_screen_h"] = round(x["unlocks_per_day"] / max(x["screen_h"], 0.5), 1)
    out["night_share"] = round(min(1, x["night_min"] / max(x["screen_h"] * 60, 1)), 3)
    out["note"] = "Logged phone data explain under 5% of differences between people; treat as illustrative."
    if x["night_min"] > 35:
        out["tip"] = TIPS["night_min"]
    return out


def today_vs_usual(screen_min_per_h_today, screen_min_per_h_usual, social_today=0.0, social_usual=0.0):
    """Model 3. Expected change in productivity (0-100 points) vs your own usual level."""
    d = M3["numeric"]
    delta = d["screen_dev_min_per_h"] * (screen_min_per_h_today - screen_min_per_h_usual) + \
        d["social_dev_min_per_h"] * (social_today - social_usual)
    return {"productivity_change_points": round(delta, 1)}


if __name__ == "__main__":
    risky = {"age_band": "18-24", "occupation": "Student", "screen_time": "6-8 hours", "social_media": "3-5 hours",
             "primary_use": "Social media", "phone_before_bed": "Every day", "phone_on_waking": "Often",
             "check_unprompted": "Often", "breaks": "Rarely", "uses_controls": False}
    better = {**risky, "breaks": "Very often", "phone_on_waking": "Rarely", "check_unprompted": "Rarely"}
    print(json.dumps(quick_survey(risky), indent=1)); print(json.dumps(quick_survey(better), indent=1))
    print(phone_stats({"screen_h": 6.5, "unlocks_per_day": 80, "night_min": 60, "age": 30, "activity": "0-2"}))
    # 16 waking hours: 4 h/day usual = 15 min/h; a 6.7 h day = 25 min/h, 2 extra min/h of it social
    print(today_vs_usual(25, 15, social_today=6, social_usual=4))
