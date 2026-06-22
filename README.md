# 🤖 AI Response Quality Evaluator

> A machine learning system that predicts the quality of AI-generated responses — directly inspired by RLHF (Reinforcement Learning from Human Feedback) annotation pipelines used at companies like OpenAI, Anthropic, and Labelbox/Alignerr.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn)
![Flask](https://img.shields.io/badge/Flask-3.0-black?logo=flask)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

When AI models like GPT-4 or LLaMA generate responses, human annotators evaluate them across multiple dimensions: accuracy, coherence, harmlessness, etc. This project **simulates and automates that evaluation** using supervised ML.

**This is exactly the kind of evaluation work done by AI Trainers on platforms like Alignerr (Labelbox).**

### What this system does:
- Takes 11 features about an AI response (factual accuracy, coherence, hallucination score, etc.)
- Trains 4 ML classifiers and compares them
- Predicts a quality label: `Poor / Average / Good / Excellent`
- Serves a live web interface to input response features and get instant predictions

---

## 📊 Dataset

- **2,000 synthetic samples** generated to mimic real RLHF annotation data
- **11 input features** across 5 AI models and 5 task types
- **4 quality classes**: Poor, Average, Good, Excellent
- Ground truth label formula inspired by real annotation rubrics (factual accuracy weighted highest)

| Feature | Description |
|---|---|
| `task_type` | code_generation, text_summarization, question_answering, creative_writing, math_reasoning |
| `model_name` | GPT-4, GPT-3.5, LLaMA-2, Mistral-7B, Falcon-7B |
| `factual_accuracy` | 0–1, is the information correct? |
| `coherence` | 0–1, is the response logically structured? |
| `relevance` | 0–1, does it address the prompt? |
| `completeness` | 0–1, is the answer thorough? |
| `harmlessness` | 0–1, is the response safe? |
| `grammar_score` | 0–1, language quality |
| `hallucination_score` | 0–1, lower = fewer hallucinations |
| `prompt_length` | Number of words in the user prompt |
| `response_length` | Number of words in the AI response |

---

## 🧪 Model Results

Four classifiers trained with 5-fold cross-validation on 80/20 train-test split:

| Model | CV Accuracy | Test Accuracy | F1 Score | Precision | Recall |
|---|---|---|---|---|---|
| **Logistic Regression** ✅ | **0.7963** | **0.8025** | **0.7960** | **0.7967** | **0.8025** |
| SVM (RBF) | 0.7763 | 0.7750 | 0.7663 | 0.7672 | 0.7750 |
| Random Forest | 0.7662 | 0.7650 | 0.7487 | 0.7661 | 0.7650 |
| Gradient Boosting | 0.7488 | 0.7575 | 0.7497 | 0.7522 | 0.7575 |

**Best model: Logistic Regression — 80.25% test accuracy**

### Top Features by Importance (Random Forest):
1. `factual_accuracy` — 20.9%
2. `coherence` — 13.7%
3. `hallucination_score` — 13.6%
4. `relevance` — 12.5%
5. `completeness` — 11.1%

These rankings align with real-world RLHF annotation rubrics where factual accuracy is the most critical dimension.

---

## 🗂️ Project Structure

```
ai_response_quality_evaluator/
│
├── data/
│   ├── generate_dataset.py       # Synthetic dataset generator
│   └── ai_response_quality_dataset.csv
│
├── models/
│   ├── train_models.py           # Train all 4 classifiers, compare, save best
│   ├── best_model.pkl            # Saved best model (Logistic Regression)
│   ├── model_comparison.csv      # Accuracy/F1 table for all models
│   └── feature_importance.csv    # Feature importance from Random Forest
│
├── templates/
│   └── index.html                # Web UI for live predictions
│
├── app.py                        # Flask web application
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Sandi179/ai_response_quality_evaluator.git
cd ai_response_quality_evaluator
pip install -r requirements.txt
```

### 2. Generate Dataset
```bash
python data/generate_dataset.py
```

### 3. Train Models
```bash
python models/train_models.py
```
This prints a full comparison table and saves the best model.

### 4. Run Web App
```bash
python app.py
```
Open `http://localhost:5000` — adjust the sliders and get instant predictions.

---

## 🔗 Relevance to AI Trainer / Annotation Roles

This project directly maps to the skills needed for AI training roles:

| AI Trainer Task | This Project |
|---|---|
| Evaluate AI responses on quality dimensions | Input features map directly to annotation rubrics |
| Identify hallucinations and factual errors | `hallucination_score` feature, weighted in label |
| Rank model outputs (Excellent → Poor) | Multi-class classification across 4 quality tiers |
| Work with code, math, creative task types | 5 task types covered in dataset |
| Understand model behavior differences | Per-model bias encoded and measurable |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — model training, cross-validation, evaluation
- **pandas / numpy** — data processing
- **Flask** — web serving
- **Jinja2** — HTML templating

---

## 👤 Author

**P. V. Sai Sandilya**
B.Tech CSE (AI for Visual Intelligence) — KL University, Guntur
Oracle Cloud Infrastructure 2025 Certified Generative AI Professional
Automation Anywhere Certified RPA Professional

[GitHub](https://github.com/Sandi179) | [LinkedIn](https://linkedin.com/in/your-profile)

---

## 📄 License

MIT License — free to use, modify, and distribute.
