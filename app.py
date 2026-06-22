"""
app.py — Flask web app for AI Response Quality Evaluator
Live demo: input response features → get quality prediction
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load trained model
MODEL_PATH = "models/best_model.pkl"
model_data = None

def load_model():
    global model_data
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model_data = pickle.load(f)
        print(f"✓ Loaded model: {model_data['model_name']}")
    else:
        print("⚠ Model not found. Run: python models/train_models.py")

load_model()

@app.route("/")
def index():
    model_name = model_data["model_name"] if model_data else "Not loaded"
    return render_template("index.html", model_name=model_name)

@app.route("/predict", methods=["POST"])
def predict():
    if not model_data:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    enc = model_data["encoders"]
    pipeline = model_data["model"]

    try:
        task_enc  = enc["task"].transform([data["task_type"]])[0]
        model_enc = enc["model"].transform([data["model_name"]])[0]

        features = np.array([[
            task_enc,
            model_enc,
            float(data["prompt_length"]),
            float(data["response_length"]),
            float(data["factual_accuracy"]),
            float(data["coherence"]),
            float(data["relevance"]),
            float(data["completeness"]),
            float(data["harmlessness"]),
            float(data["grammar_score"]),
            float(data["hallucination_score"])
        ]])

        pred_enc  = pipeline.predict(features)[0]
        pred_prob = pipeline.predict_proba(features)[0]
        label     = enc["label"].inverse_transform([pred_enc])[0]
        confidence = round(float(max(pred_prob)) * 100, 1)

        label_colors = {
            "Excellent": "#16a34a",
            "Good":      "#2563eb",
            "Average":   "#d97706",
            "Poor":      "#dc2626"
        }

        return jsonify({
            "prediction": label,
            "confidence": confidence,
            "color": label_colors.get(label, "#555"),
            "all_probs": {
                cls: round(float(p) * 100, 1)
                for cls, p in zip(enc["label"].classes_, pred_prob)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/model-info")
def model_info():
    if not model_data:
        return jsonify({"error": "Model not loaded"})
    comp_path = "models/model_comparison.csv"
    feat_path = "models/feature_importance.csv"
    results, feat_imp = [], []
    if os.path.exists(comp_path):
        results = pd.read_csv(comp_path).to_dict(orient="records")
    if os.path.exists(feat_path):
        feat_imp = pd.read_csv(feat_path).to_dict(orient="records")
    return jsonify({
        "best_model": model_data["model_name"],
        "comparison": results,
        "feature_importance": feat_imp
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
