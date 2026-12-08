"""Dataset D - MobileWell400+: turn raw screen events into daily screen-time features and join
them to the surveys. Outputs: mw_days.csv (person-day) and mw_people.csv (person-level).

Screen time   = sum of SCREEN_ON -> next SCREEN_OFF intervals (single sessions capped at 3 h).
Unlocks       = number of SCREEN_UNLOCKED events (a proxy for 'checking').
Night minutes = screen-on minutes between 00:00 and 05:00.
Morning check = minutes from first screen event after 05:00 to first unlock (lower = checks sooner).
A day counts only if it has >= 10 screen sessions (filters days the logger was off).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/claude/data2/mw")
OUT = Path(__file__).resolve().parent / "derived"; OUT.mkdir(exist_ok=True)

s = pd.read_csv(SRC / "screen.csv", usecols=["participant", "timestamp", "screen_event"])
s["t"] = pd.to_datetime(s.timestamp, format="mixed")
s = s.sort_values(["participant", "t"]).reset_index(drop=True)

# sessions: an ON followed by the next OFF for the same person
on = s[s.screen_event == "SCREEN_ON"][["participant", "t"]].rename(columns={"t": "t_on"})
off = s[s.screen_event == "SCREEN_OFF"][["participant", "t"]].rename(columns={"t": "t_off"})
on = on.sort_values("t_on"); off = off.sort_values("t_off")
sess = pd.merge_asof(on, off, left_on="t_on", right_on="t_off", by="participant", direction="forward")
sess = sess.dropna()
sess["min"] = ((sess.t_off - sess.t_on).dt.total_seconds() / 60).clip(upper=180)
sess = sess[sess["min"] > 0]
sess["date"] = sess.t_on.dt.date
sess["night"] = sess.t_on.dt.hour < 5

day = sess.groupby(["participant", "date"]).agg(screen_min=("min", "sum"), sessions=("min", "size"))
day["night_min"] = sess[sess.night].groupby(["participant", "date"])["min"].sum()
unl = s[s.screen_event == "SCREEN_UNLOCKED"].assign(date=lambda d: d.t.dt.date)
day["unlocks"] = unl.groupby(["participant", "date"]).size()
first_any = s[s.t.dt.hour >= 5].assign(date=lambda d: d.t.dt.date).groupby(["participant", "date"]).t.min()
first_unl = unl[unl.t.dt.hour >= 5].groupby(["participant", "date"]).t.min()
day["morning_lag_min"] = (first_unl - first_any).dt.total_seconds() / 60
day = day.fillna({"night_min": 0, "unlocks": 0}).reset_index()
day = day[day.sessions >= 10]
day["screen_h"] = day.screen_min / 60

# daily experience sampling (3x/day): valence -50..50, energetic & tense arousal 0..100
d = pd.read_csv(SRC / "daily_survey.csv")
d["date"] = pd.to_datetime(d.timestamp, format="mixed").dt.date
ema = d.groupby(["participant", "date"]).agg(valence=("valence", "mean"), energy=("energetic_arousal", "mean"),
                                             tension=("tense_arousal", "mean"))
morning = d[d.occasion == 1].groupby(["participant", "date"]).agg(morning_energy=("energetic_arousal", "mean"),
                                                                  morning_valence=("valence", "mean"))
days = day.merge(ema.reset_index(), on=["participant", "date"], how="left") \
          .merge(morning.reset_index(), on=["participant", "date"], how="left")
days = days.sort_values(["participant", "date"])
# next-day morning mood/energy (same person, next calendar day)
days["date_dt"] = pd.to_datetime(days.date)
nxt = days[["participant", "date_dt", "morning_energy", "morning_valence"]].copy()
nxt["date_dt"] = nxt.date_dt - pd.Timedelta(days=1)
days = days.merge(nxt.rename(columns={"morning_energy": "next_morning_energy",
                                      "morning_valence": "next_morning_valence"}),
                  on=["participant", "date_dt"], how="left")
days.drop(columns="date_dt").to_csv(OUT / "mw_days.csv", index=False)

# ---- person level
i = pd.read_csv(SRC / "initial_survey.csv")
f = pd.read_csv(SRC / "final_survey.csv")
def scales(x):
    o = pd.DataFrame({"participant": x.participant})
    o["phq9"] = x[[f"PHQ_{k}" for k in range(1, 10)]].sum(axis=1, min_count=9)
    o["gad7"] = x[[f"GAD_{k}" for k in range(1, 8)]].sum(axis=1, min_count=7)
    o["phq_fatigue"] = x.PHQ_4          # 'feeling tired or having little energy' 0-3
    o["phq_concentration"] = x.PHQ_7    # 'trouble concentrating' 0-3
    o["work_ls"] = x.WORK_LS            # satisfaction with work/studies 1-4
    o["life_ls"] = x.GSL                # general life satisfaction 1-4
    o["flourishing"] = x[[f"FS_{k}" for k in range(1, 9)]].sum(axis=1, min_count=8)  # 8-56
    o["loneliness"] = x[["TILS_1", "TILS_2", "TILS_3"]].sum(axis=1, min_count=3)     # 3-9
    o["resilience"] = x[[f"BRS_{k}" for k in range(1, 7)]].mean(axis=1)              # raw, keyed per item
    return o
base = scales(i).merge(i[["participant", "gender", "birth_year", "current_employment", "employment_type",
                          "employment_dedication", "physical_activity", "income", "health"]], on="participant")
base["age"] = 2023 - base.birth_year
end = scales(f).add_suffix("_end").rename(columns={"participant_end": "participant"})
pp = days.groupby("participant").agg(
    days_logged=("screen_h", "size"), screen_h=("screen_h", "mean"), unlocks=("unlocks", "mean"),
    night_min=("night_min", "mean"), morning_lag_min=("morning_lag_min", "median"),
    energy=("energy", "mean"), tension=("tension", "mean"), valence=("valence", "mean")).reset_index()
pp = pp[pp.days_logged >= 7]
people = base.merge(pp, on="participant", how="inner").merge(end, on="participant", how="left")
people.to_csv(OUT / "mw_people.csv", index=False)
print("days", len(days), "people with >=7 logged days", len(people))
print(people[["age", "screen_h", "unlocks", "night_min", "morning_lag_min", "phq9", "gad7", "work_ls"]].describe().round(2))
