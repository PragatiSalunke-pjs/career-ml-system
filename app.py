from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

model = pickle.load(open("career_model.pkl", "rb"))
le_interest = pickle.load(open("le_interest.pkl", "rb"))
le_skill = pickle.load(open("le_skill.pkl", "rb"))
le_career = pickle.load(open("le_career.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        interest = data["interest"].strip()
        skill = data["skill"].strip()

        interest_enc = le_interest.transform([interest])[0]
        skill_enc = le_skill.transform([skill])[0]

        pred = model.predict([[interest_enc, skill_enc]])
        career = le_career.inverse_transform(pred)[0]

        return jsonify({"career": career})

    except Exception as e:
        return jsonify({
            "error": str(e),
            "valid_interest": le_interest.classes_.tolist(),
            "valid_skill": le_skill.classes_.tolist()
        }), 400

if __name__ == "__main__":
    app.run(debug=False)
