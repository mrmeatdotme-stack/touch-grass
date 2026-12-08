"""Minimal web API around the model (for later - the website itself is not built yet).

    pip install flask
    python app.py
    curl -X POST localhost:5000/predict -H "Content-Type: application/json" \
         -d '{"age_band":"18-24","occupation":"Student","screen_time":"6-8 hours","social_media":"3-5 hours",
              "primary_use":"Social media","phone_before_bed":"Every day","phone_on_waking":"Often",
              "check_unprompted":"Often","breaks":"Rarely","uses_controls":"No"}'
"""
from flask import Flask, jsonify, request

from screen_burnout_model import QUESTIONS, QUESTION_TEXT, ScreenBurnoutModel

app = Flask(__name__)
model = ScreenBurnoutModel.load()


@app.get("/questions")
def questions():
    """The form a front end should render: question text + allowed answers."""
    return jsonify({q: {"text": QUESTION_TEXT[q], "options": o} for q, o in QUESTIONS.items()})


@app.post("/predict")
def predict():
    try:
        return jsonify(model.predict(request.get_json(force=True)))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.post("/what-if")
def what_if():
    body = request.get_json(force=True)
    return jsonify(model.what_if(body["answers"], body["changes"]))


@app.post("/phone-stats")
def phone_stats():
    return jsonify(model.predict_from_phone_stats(**request.get_json(force=True)))


@app.post("/today-vs-usual")
def today_vs_usual():
    return jsonify(model.today_vs_usual(**request.get_json(force=True)))


if __name__ == "__main__":
    app.run(debug=True)
