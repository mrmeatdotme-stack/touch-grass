// Same questions, answer-to-number mapping and formulas as screen_burnout_model.py.
// MODEL (coefficients) comes from model.js, written by export_web_model.py.

const QUESTIONS = {
  age_band:         ["Your age group", ["Below 18", "18-24", "25-34", "35-44", "45-59", "60 and above"]],
  occupation:       ["Your occupation", ["Student", "Employed", "Self-employed / Business", "Homemaker", "Unemployed", "Other"]],
  screen_time:      ["Total screen time per day", ["Less than 2 hours", "2-4 hours", "4-6 hours", "6-8 hours", "8-10 hours", "10-12 hours", "More than 12 hours"]],
  social_media:     ["Social media time per day", ["Less than 1 hour", "1-2 hours", "2-3 hours", "3-5 hours", "More than 5 hours"]],
  primary_use:      ["Main reason you use your devices", ["Work or study", "Social media", "Entertainment", "Communication", "Gaming", "Other"]],
  phone_before_bed: ["Phone use in the 30 minutes before sleep", ["Never", "Rarely", "Occasionally", "Sometimes", "Often", "Every day"]],
  phone_on_waking:  ["Checking your phone within 15 minutes of waking", ["Never", "Rarely", "Sometimes", "Often", "Every day"]],
  check_unprompted: ["Checking your phone without a notification or reason", ["Never", "Rarely", "Sometimes", "Often", "Very often"]],
  breaks:           ["Taking intentional breaks from screens during the day", ["Never", "Rarely", "Sometimes", "Often", "Very often"]],
  uses_controls:    ["Using screen-time limits or controls", ["No", "Yes"]],
};
const SCREEN_H = {"Less than 2 hours": 1.5, "2-4 hours": 3, "4-6 hours": 5, "6-8 hours": 7, "8-10 hours": 9, "10-12 hours": 11, "More than 12 hours": 13};
const SOCIAL_H = {"Less than 1 hour": 0.5, "1-2 hours": 1.5, "2-3 hours": 2.5, "3-5 hours": 4, "More than 5 hours": 6};
const BED = {"Never": 0, "Rarely": 20, "Occasionally": 40, "Sometimes": 60, "Often": 80, "Every day": 100};
const WAKE = {"Never": 0, "Rarely": 25, "Sometimes": 50, "Often": 75, "Every day": 100};
const FREQ = {"Never": 0, "Rarely": 25, "Sometimes": 50, "Often": 75, "Very often": 100};
const AGE20 = {"Below 18": "Under 20", "18-24": "20-39", "25-34": "20-39", "35-44": "20-39", "45-59": "40-59", "60 and above": "40-59"};

function features(a) {
  const x = {
    age_group20: AGE20[a.age_band], occupation: a.occupation, primary_use: a.primary_use,
    screen_h: SCREEN_H[a.screen_time], social_media_h: SOCIAL_H[a.social_media],
    bedtime_phone_0_100: BED[a.phone_before_bed], waking_phone_0_100: WAKE[a.phone_on_waking],
    checking_0_100: FREQ[a.check_unprompted], breaks_0_100: FREQ[a.breaks],
    uses_controls: a.uses_controls === "Yes" ? 1 : 0,
    age60: a.age_band === "60 and above" ? 1 : 0,
  };
  x.social_share = Math.min(1, x.social_media_h / x.screen_h);
  x.excess_screen_h = Math.max(0, x.screen_h - 6);
  x.digital_habit_score = (x.waking_phone_0_100 + x.bedtime_phone_0_100 + x.checking_0_100 + 100 - x.breaks_0_100) / 4;
  return x;
}

function linear(m, x) {
  let y = m.intercept;
  for (const [k, c] of Object.entries(m.numeric)) y += c * x[k];
  for (const [k, levels] of Object.entries(m.categorical)) y += levels[String(x[k])] ?? 0;
  return y;
}
const clip = v => Math.max(0, Math.min(100, v));
function score(target, x) {
  return clip(linear(MODEL.targets[target], x) + (x.age60 ? MODEL.age60_offset[target] : 0));
}
function range(target, x) {
  // spread across the 200 bootstrap models, widened where the model is guessing beyond the data
  const off = x.age60 ? MODEL.age60_offset[target] : 0;
  const sims = MODEL.boot[target].map(c => linear(c, x) + off).sort((p, q) => p - q);
  const pct = q => sims[Math.min(sims.length - 1, Math.max(0, Math.round(q * (sims.length - 1))))];
  const widen = MODEL.widen_per_hour_beyond * Math.max(0, x.screen_h - MODEL.data_max_hours) + (x.age60 ? MODEL.widen_age60 : 0);
  return [clip(pct(0.025) - widen), clip(pct(0.975) + widen)];
}
function notes(x) {
  const n = [];
  if (x.screen_h > MODEL.data_max_hours) n.push(`Screen time above ${MODEL.data_max_hours} hours a day is beyond the survey data. This score follows the trend line, so its range is wider.`);
  if (x.age60) n.push("The survey had no 60+ group. This score adjusts the 40-59 result by the age trend in app-logged data, so its range is wider.");
  return n;
}

function band(v, cuts) { return v < cuts[0] ? "Low" : v < cuts[1] ? "Moderate" : "High"; }

function predict(a) {
  const x = features(a);
  const b = score("burnout", x), p = score("productivity", x);
  return {burnout: b, productivity: p, burnoutBand: band(b, MODEL.bands.burnout),
          productivityBand: band(p, MODEL.bands.productivity), x,
          burnoutRange: range("burnout", x), productivityRange: range("productivity", x), notes: notes(x)};
}

const BETTER = {breaks: "Very often", phone_on_waking: "Never", check_unprompted: "Rarely",
                phone_before_bed: "Rarely", screen_time: "2-4 hours", social_media: "1-2 hours"};
const TIP_TEXT = {
  breaks: "Take short screen breaks through the day (the strongest protective habit in the data).",
  phone_on_waking: "Wait 15+ minutes after waking before picking up your phone.",
  check_unprompted: "Turn off non-essential notifications to cut unprompted checking.",
  phone_before_bed: "Keep the phone away in the 30 minutes before sleep, especially after midnight.",
  screen_time: "Bring total screen time toward 2-4 hours; burnout rises fastest up to about 6 hours a day.",
  social_media: "Cap social media; it costs about twice as much productivity per minute.",
};
function tips(a) {
  const base = score("burnout", features(a));
  return Object.entries(BETTER)
    .filter(([k, v]) => a[k] !== v)
    .map(([k, v]) => [base - score("burnout", features({...a, [k]: v})), k])
    .filter(([g]) => g > 0.5)
    .sort((p, q) => q[0] - p[0]).slice(0, 3)
    .map(([g, k]) => `${TIP_TEXT[k]} (about ${(g / 100).toFixed(2)} less burnout)`);
}

// ---------- page ----------
const form = document.getElementById("quiz");
for (const [key, [text, options]] of Object.entries(QUESTIONS)) {
  const fs = document.createElement("fieldset");
  const lg = document.createElement("legend"); lg.textContent = text; fs.appendChild(lg);
  const sel = document.createElement("select"); sel.name = key;
  sel.appendChild(new Option("Choose...", ""));
  options.forEach(o => sel.appendChild(new Option(o, o)));
  fs.appendChild(sel); form.appendChild(fs);
}

document.getElementById("go").addEventListener("click", () => {
  const a = Object.fromEntries(new FormData(form));
  const missing = Object.keys(QUESTIONS).filter(k => !a[k]);
  const err = document.getElementById("error");
  if (missing.length) { err.textContent = `Please answer: ${missing.map(k => QUESTIONS[k][0]).join(", ")}`; err.hidden = false; return; }
  err.hidden = true;
  const r = predict(a);
  const setBand = (id, text, good) => { const el = document.getElementById(id); el.textContent = text; el.className = "band " + good; };
  const f = v => (v / 100).toFixed(2);
  document.getElementById("burnout").textContent = f(r.burnout);
  document.getElementById("productivity").textContent = f(r.productivity);
  document.getElementById("burnoutRange").textContent = `Likely range ${f(r.burnoutRange[0])}-${f(r.burnoutRange[1])}`;
  document.getElementById("productivityRange").textContent = `Likely range ${f(r.productivityRange[0])}-${f(r.productivityRange[1])}`;
  const nb = document.getElementById("estimate"); nb.hidden = !r.notes.length;
  nb.textContent = r.notes.length ? "Educated guess: " + r.notes.join(" ") : "";
  setBand("burnoutBand", `${r.burnoutBand} burnout`, {Low: "Low", Moderate: "Moderate", High: "High"}[r.burnoutBand]);
  setBand("productivityBand", `${r.productivityBand} productivity`, {Low: "High", Moderate: "Moderate", High: "Low"}[r.productivityBand]);
  const vars = document.getElementById("vars"); vars.innerHTML = "";
  [["Screen hours per day", r.x.screen_h], ["Social media hours per day", r.x.social_media_h],
   ["Share of screen time on social media", Math.round(r.x.social_share * 100) + "%"],
   ["Hours above 6 per day", r.x.excess_screen_h],
   ["Digital habit score (0 healthy - 100 risky)", Math.round(r.x.digital_habit_score)]]
    .forEach(([k, v]) => { const li = document.createElement("li"); li.textContent = `${k}: ${v}`; vars.appendChild(li); });
  const tl = document.getElementById("tips"); tl.innerHTML = "";
  const t = tips(a);
  (t.length ? t : ["Your habits are already in the healthiest range the model knows about."])
    .forEach(s => { const li = document.createElement("li"); li.textContent = s; tl.appendChild(li); });
  document.getElementById("results").hidden = false;
  document.getElementById("results").scrollIntoView({behavior: "smooth"});
});

if (typeof module !== "undefined") module.exports = {predict, tips};
