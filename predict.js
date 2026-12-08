// Browser / Node port of predict2.py. Load the JSON files from models/ and pass them in:
//   const M = {m1b, m1f, m2b, m2f, m2d, m3, bands}
// Same math and same numbers as the Python version.

const SCREEN = {"Less than 2 hours": 1.5, "2-4 hours": 3, "4-6 hours": 5, "6-8 hours": 7, "More than 8 hours": 9};
const SOCIAL = {"Less than 1 hour": 0.5, "1-2 hours": 1.5, "2-3 hours": 2.5, "3-5 hours": 4, "More than 5 hours": 6};
const BED = {"Never": 0, "Rarely": 20, "Occasionally": 40, "Sometimes": 60, "Often": 80, "Every day": 100};
const WAKE = {"Never": 0, "Rarely": 25, "Sometimes": 50, "Often": 75, "Every day": 100};
const FREQ5 = {"Never": 0, "Rarely": 25, "Sometimes": 50, "Often": 75, "Very often": 100};
const AGE20 = {"Below 18": "Under 20", "18-24": "20-39", "25-34": "20-39", "35-44": "20-39", "45 and above": "40-59"};
const ACTIVE = {"0-2": 0, "2-4": 1, "4-6": 2, "6-8": 3, "8+": 4};

function score(m, x) {
  let y = m.intercept;
  for (const [k, c] of Object.entries(m.numeric)) y += c * Number(x[k]);
  for (const [k, lv] of Object.entries(m.categorical || {})) y += lv[String(x[k])] ?? 0;
  return Math.max(0, Math.min(100, y));
}
const band = (v, cuts) => (v < cuts[0] ? "Low" : v < cuts[1] ? "Moderate" : "High");
const r1 = (v) => Math.round(v * 10) / 10;

function quickSurvey(a, M) {
  const x = {
    age_group20: AGE20[a.age_band] || "20-39", occupation: a.occupation || "Employed",
    primary_use: a.primary_use || "Other", screen_h: SCREEN[a.screen_time], social_media_h: SOCIAL[a.social_media],
    bedtime_phone_0_100: BED[a.phone_before_bed], waking_phone_0_100: WAKE[a.phone_on_waking],
    checking_0_100: FREQ5[a.check_unprompted], breaks_0_100: FREQ5[a.breaks], uses_controls: a.uses_controls ? 1 : 0,
  };
  x.social_share = Math.min(1, x.social_media_h / x.screen_h);
  x.excess_screen_h = Math.max(0, x.screen_h - 6);
  const b = score(M.m1b, x), f = score(M.m1f, x);
  return {
    burnout: r1(b), burnout_band: band(b, M.bands.burnout_0_100),
    focus: r1(f), focus_band: band(f, M.bands.focus_0_100),
    digital_habit_score: r1((x.waking_phone_0_100 + x.bedtime_phone_0_100 + x.checking_0_100 + 100 - x.breaks_0_100) / 4),
    excess_screen_h: x.excess_screen_h, social_share: Math.round(x.social_share * 100) / 100,
  };
}

function phoneStats(a, M) {
  const x = {
    screen_h: a.screen_h, excess_screen_h: Math.max(0, a.screen_h - 6), unlocks_per_day: a.unlocks_per_day,
    night_min: a.night_min ?? 20, age: a.age, active: ACTIVE[a.activity ?? "2-4"] ?? 1, gender: a.gender || "female",
  };
  return {burnout: r1(score(M.m2b, x)), focus: r1(score(M.m2f, x)), distress: r1(score(M.m2d, x))};
}

function todayVsUsual(todayMinPerH, usualMinPerH, socialToday = 0, socialUsual = 0, M) {
  const d = M.m3.numeric;
  return {productivity_change_points: r1(d.screen_dev_min_per_h * (todayMinPerH - usualMinPerH) +
                                          d.social_dev_min_per_h * (socialToday - socialUsual))};
}

if (typeof module !== "undefined") module.exports = {quickSurvey, phoneStats, todayVsUsual, score};
