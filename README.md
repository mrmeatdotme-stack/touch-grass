# Screen time -> burnout & productivity: predictive model (Python)

## Quick start
    pip install pandas numpy scikit-learn joblib      # + flask for the web API
    python screen_burnout_model.py train              # retrain (uses data/harmonized_imputed.csv), cross-validate, compare algorithms, save
    python screen_burnout_model.py demo               # example prediction, explanation, what-if
    python screen_burnout_model.py interactive        # answer the 10 questions yourself
    python app.py                                     # web API on http://localhost:5000

## Use it from code
    from screen_burnout_model import ScreenBurnoutModel
    m = ScreenBurnoutModel.load()
    m.predict({"age_band": "18-24", "occupation": "Student", "screen_time": "6-8 hours",
               "social_media": "3-5 hours", "primary_use": "Social media", "phone_before_bed": "Every day",
               "phone_on_waking": "Often", "check_unprompted": "Often", "breaks": "Rarely", "uses_controls": "No"})
    m.what_if(answers, {"breaks": "Very often"})
    m.explain(answers)
    m.predict_from_phone_stats(screen_h=6.5, unlocks_per_day=80, night_min=60, age=30)
    m.today_vs_usual(25, 15)

Allowed answers for each question: `QUESTIONS` at the top of screen_burnout_model.py (or GET /questions).

## Accuracy (5-fold cross-validation, survey B, 1,222 people)
| Target | Linear (chosen) | Random forest | Gradient boosting | Typical error | Guess-the-average error |
|---|---|---|---|---|---|
| Burnout | R2 0.227 | 0.200 | 0.195 | +/-17.5 | +/-20.0 |
| Productivity | R2 0.282 | 0.261 | 0.236 | +/-18.9 | +/-22.1 |
Phone-stats model (logged data, 345 adults): R2 below 0.05 - illustrative only.

## Files
- screen_burnout_model.py  the model: features, training, saving, prediction, tips, what-if, CLI
- app.py                   Flask API for the future website
- trained_model.joblib     trained models (recreated automatically if missing)
- model_coefficients.json  same model as plain coefficients (for a JavaScript-only site)
- training_report.json     every accuracy number and calibration table
- data/harmonized_real.csv all 2,244 people from the 4 real datasets on the common 0-100 scale
- analysis/                the full study pipeline (harmonize2.py -> analysis2.py -> model2.py), results/summary2.json
                           holds every number in the report; predict.js is a browser version of the model

## Website (GitHub Pages)
The `docs/` folder is a complete website (index.html, style.css, app.js, model.js). It runs the model in the
browser, so it needs no server and works on free GitHub Pages. Open docs/index.html locally to try it.
After retraining: `python screen_burnout_model.py train` then `python export_web_model.py`, then commit + push.

## Optional: Python API online (Render)
requirements.txt is ready. On render.com: New > Web Service > connect the repo >
Build command `pip install -r requirements.txt`, Start command `gunicorn app:app`.

## Filled gaps (educated guesses) - all flagged
| Gap | How it was filled | Effect |
|---|---|---|
| 165 survey answers of "It depends" (feeling after screen use) | Predicted from each person's other answers (ridge regression trained on the 1,057 who answered); flag `burnout_imputed` | Accuracy on real answers unchanged (R2 0.21 both ways) |
| 29 MobileWell adults with only 3-6 logged days | Their averages shrunk toward the group average in proportion to how few days they logged; flag `phone_estimated` | Logged sample 345 -> 374 |
| Screen time above 9 h/day | Model's trend line continues (+1.6 burnout points per extra hour); range widened by +/-2.75 points per hour past 9 | New answers: 8-10 h, 10-12 h, more than 12 h |
| Age 60+ (no survey group) | 40-59 result + the 60+ vs 40-59 difference in logged data (burnout -1.4, productivity +1.7); range widened +/-3 | New answer: 60 and above |

Every prediction now includes a 95% range from 200 bootstrap refits, and `estimate_type` says whether it is
"within the data" or an "educated guess beyond the data". Code: analysis/impute_gaps.py -> data/harmonized_imputed.csv.
