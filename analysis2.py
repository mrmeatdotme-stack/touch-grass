"""All descriptive, correlational, age-group and within-person analyses. Writes results/summary2.json."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from harmonize2 import build, load_E_long, E_CATS, MW

HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
h = build()
B, C, D, E = (h[h.dataset == k].copy() for k in "BCDE")
S = {}


def sp(df, x, y):
    s = df[[x, y]].dropna()
    r, p = stats.spearmanr(s[x], s[y])
    lo, hi = np.tanh(np.arctanh(r) + np.array([-1.96, 1.96]) / np.sqrt(len(s) - 3))
    return {"x": x, "y": y, "n": len(s), "rho": round(float(r), 3), "lo": round(float(lo), 3),
            "hi": round(float(hi), 3), "p": float(f"{p:.2g}")}


def pool(rs):
    z = np.array([np.arctanh(r) for r, n in rs]); w = np.array([n - 3 for r, n in rs])
    zb = (z * w).sum() / w.sum(); se = 1 / np.sqrt(w.sum())
    Q = (w * (z - zb) ** 2).sum(); I2 = max(0.0, (Q - (len(z) - 1)) / Q) if Q > 0 else 0.0
    return {"r": round(float(np.tanh(zb)), 3), "lo": round(float(np.tanh(zb - 1.96 * se)), 3),
            "hi": round(float(np.tanh(zb + 1.96 * se)), 3), "I2": round(I2, 2), "k": len(rs), "n": int(sum(n for _, n in rs))}


# ---------- 1. amount of screen time vs outcomes, per dataset
corr = []
for k, df, xs, ys in [
    ("B", B, ["screen_h", "social_media_h"], ["burnout_0_100", "focus_0_100", "wellbeing_0_100"]),
    ("C", C, ["social_media_h"], ["burnout_0_100", "dbs_exhaustion_0_100", "stress_0_100"]),
    ("D", D, ["screen_h", "unlocks_per_day", "night_min", "morning_lag_min"],
     ["burnout_0_100", "focus_0_100", "distress_0_100", "anxiety_0_100", "stress_0_100",
      "work_satisfaction_0_100", "wellbeing_0_100", "loneliness_0_100"]),
    ("E", E, ["screen_h", "social_media_h"], ["focus_0_100"])]:
    for x in xs:
        for y in ys:
            corr.append({"dataset": k, **sp(df, x, y)})
S["correlations"] = corr
pd.DataFrame(corr).to_csv(RES / "correlations.csv", index=False)
g = lambda df, x, y: (sp(df, x, y)["rho"], sp(df, x, y)["n"])
S["pooled_screen_burnout"] = pool([g(B, "screen_h", "burnout_0_100"), g(C, "social_media_h", "burnout_0_100"),
                                   g(D, "screen_h", "burnout_0_100")])
S["pooled_screen_focus"] = pool([g(B, "screen_h", "focus_0_100"), g(D, "screen_h", "focus_0_100"),
                                 g(E, "screen_h", "focus_0_100")])
S["pooled_selfreport_burnout"] = pool([g(B, "screen_h", "burnout_0_100"), g(C, "social_media_h", "burnout_0_100")])
S["pooled_logged_all"] = pool([g(D, "screen_h", "burnout_0_100"), g(D, "screen_h", "focus_0_100"),
                               g(E, "screen_h", "focus_0_100")])

# ---------- 2. dose-response by common hour bands
bands = [0, 2, 4, 6, 8, 99]; labels = ["<2h", "2-4h", "4-6h", "6-8h", "8h+"]
def dose(df, x, ys):
    t = df.assign(band=pd.cut(df[x], bands, labels=labels, right=False)).groupby("band", observed=True)
    out = t[ys].mean().round(1); out["n"] = t.size()
    return out.reset_index().to_dict("records")
S["dose_B"] = dose(B, "screen_h", ["burnout_0_100", "focus_0_100", "wellbeing_0_100"])
S["dose_D"] = dose(D, "screen_h", ["burnout_0_100", "focus_0_100", "distress_0_100", "anxiety_0_100",
                                   "work_satisfaction_0_100"])
_c = C.groupby("social_media_band")[["burnout_0_100", "stress_0_100"]].mean().round(1)
_c["n"] = C.groupby("social_media_band").size()
S["dose_C"] = _c.reindex(["<1h", "1-3h", "4-6h", "7-10h", ">10h"]).reset_index().to_dict("records")
cut = B.burnout_0_100.quantile(2 / 3)
S["B_high_burnout_share"] = (B.assign(hi=B.burnout_0_100 > cut).groupby("screen_h").hi.mean() * 100).round(1).to_dict()

# ---------- 3. where / how: app categories (E within-person), primary use + habits (B), checking (D)
L = load_E_long()
ecat = []
for k, name in E_CATS.items():
    s = L[["person", k, "productivity_0_100"]].dropna()
    m = s.groupby("person").transform("mean")
    w = np.corrcoef(s[k] - m[k], s.productivity_0_100 - m.productivity_0_100)[0, 1]
    pm = s.groupby("person").mean()
    b = stats.spearmanr(pm[k], pm.productivity_0_100)[0]
    ecat.append({"category": name, "mean_min_per_h": round(float(s[k].mean()), 2),
                 "within_r_with_productivity": round(float(w), 3), "between_rho": round(float(b), 3),
                 "obs": len(s), "people": s.person.nunique()})
S["E_categories"] = ecat
pu = B.groupby("primary_use")[["burnout_0_100", "focus_0_100", "screen_h"]].mean().round(1)
pu["n"] = B.groupby("primary_use").size()
S["B_primary_use"] = pu.sort_values("burnout_0_100").reset_index().to_dict("records")
S["B_primary_use_kruskal_p"] = float(f"{stats.kruskal(*[x.burnout_0_100 for _, x in B.groupby('primary_use')]).pvalue:.2g}")
S["B_habits"] = [{**sp(B, x, "burnout_0_100"), "rho_focus": sp(B, x, "focus_0_100")["rho"]}
                 for x in ["breaks_0_100", "waking_phone_0_100", "checking_0_100", "bedtime_phone_0_100",
                           "uses_controls", "screen_h", "social_media_h"]]
S["C_subscales"] = C[["dbs_aging_0_100", "dbs_deprivation_0_100", "dbs_exhaustion_0_100"]].mean().round(1).to_dict()

# ---------- 4. age groups
cols = ["screen_h", "social_media_h", "burnout_0_100", "focus_0_100", "distress_0_100", "anxiety_0_100",
        "work_satisfaction_0_100", "unlocks_per_day", "night_min"]
ag = h[h.age_group20 != "Under 20"].pipe(lambda x: x) if False else h
tab = h.groupby(["dataset", "age_group20"])[cols].mean().round(1)
tab["n"] = h.groupby(["dataset", "age_group20"]).size()
S["age_table"] = tab.reset_index().to_dict("records")
agec = []
for (k, a), d in h.groupby(["dataset", "age_group20"]):
    if len(d) < 30:
        continue
    x = "screen_h" if d.screen_h.notna().sum() >= 30 else "social_media_h"
    for y in ["burnout_0_100", "focus_0_100", "distress_0_100"]:
        if d[y].notna().sum() >= 30:
            agec.append({"dataset": k, "age_group20": a, **sp(d, x, y)})
S["age_corr"] = agec
# D: does age itself explain distress? partial correlation screen-distress controlling for age
from numpy.linalg import lstsq
dd = D.dropna(subset=["screen_h", "distress_0_100", "age"])
res = lambda y, X: y - X @ lstsq(X, y, rcond=None)[0]
X = np.column_stack([np.ones(len(dd)), dd.age])
S["D_partial_screen_distress_given_age"] = round(float(stats.spearmanr(res(dd.screen_h.values, X),
                                                                      res(dd.distress_0_100.values, X))[0]), 3)
S["D_age_screen_rho"] = sp(D, "age", "screen_h")["rho"]
S["D_age_distress_rho"] = sp(D, "age", "distress_0_100")["rho"]
S["D_age_unlocks_rho"] = sp(D, "age", "unlocks_per_day")["rho"]

# ---------- 5. day to day (within-person) in D
days = pd.read_csv(MW / "mw_days.csv")
days = days[days.participant.isin(D.id)]
def within(df, x, y):
    s = df[["participant", x, y]].dropna()
    m = s.groupby("participant")[[x, y]].transform("mean")
    r = np.corrcoef(s[x] - m[x], s[y] - m[y])[0, 1]
    # per-hour slope (pooled within)
    xs, ys = s[x] - m[x], s[y] - m[y]
    return {"x": x, "y": y, "obs": len(s), "people": s.participant.nunique(), "within_r": round(float(r), 3),
            "slope_per_unit": round(float((xs * ys).sum() / (xs ** 2).sum()), 2)}
S["D_within"] = [within(days, "screen_h", y) for y in ["energy", "tension", "valence", "next_morning_energy",
                                                        "next_morning_valence"]] + \
                [within(days, "night_min", "next_morning_energy"), within(days, "unlocks", "tension")]
# heavy-day vs light-day contrast: days > person's own mean + 2h
dd = days.dropna(subset=["screen_h", "next_morning_energy"]).copy()
dd["dev"] = dd.screen_h - dd.groupby("participant").screen_h.transform("mean")
dd["cat"] = pd.cut(dd.dev, [-99, -2, -0.5, 0.5, 2, 99], labels=["2h+ below usual", "0.5-2h below", "usual",
                                                                  "0.5-2h above", "2h+ above"])
dd["ne_dev"] = dd.next_morning_energy - dd.groupby("participant").next_morning_energy.transform("mean")
S["D_heavy_day_next_energy"] = dd.groupby("cat", observed=True).ne_dev.agg(["mean", "size"]).round(2).reset_index().to_dict("records")
# E within-person by heavier-than-usual interval
Lt = L[["person", "to", "productivity_0_100"]].dropna().copy()
Lt["dev"] = Lt["to"] - Lt.groupby("person")["to"].transform("mean")
Lt["pdev"] = Lt.productivity_0_100 - Lt.groupby("person").productivity_0_100.transform("mean")
Lt["cat"] = pd.cut(Lt.dev, [-999, -10, -3, 3, 10, 999], labels=["10+ min/h below usual", "3-10 below", "usual",
                                                                  "3-10 above", "10+ min/h above"])
S["E_heavy_interval_productivity"] = Lt.groupby("cat", observed=True).pdev.agg(["mean", "size"]).round(2).reset_index().to_dict("records")

# ---------- 6. occupation / work mode
S["D_work_mode"] = D.groupby("work_mode")[["screen_h", "burnout_0_100", "distress_0_100", "work_satisfaction_0_100"]] \
    .mean().round(1).assign(n=D.groupby("work_mode").size()).reset_index().to_dict("records")
S["B_occupation"] = B.groupby("occupation")[["screen_h", "burnout_0_100", "focus_0_100"]].mean().round(1) \
    .assign(n=B.groupby("occupation").size()).reset_index().to_dict("records")
S["D_occupation"] = D.groupby("occupation")[["screen_h", "burnout_0_100", "distress_0_100"]].mean().round(1) \
    .assign(n=D.groupby("occupation").size()).reset_index().to_dict("records")

json.dump(S, open(RES / "summary2.json", "w"), indent=1, default=str)
if __name__ == "__main__":
    for k, v in S.items():
        print("##", k); print(json.dumps(v, default=str)[:3000])
