"""
Dataset Generator for AI Response Quality Evaluator
Generates a realistic synthetic dataset mimicking human annotation tasks
used in AI model training (similar to Alignerr/RLHF workflows).
"""

import pandas as pd
import numpy as np
import os

def generate_dataset(n_samples=2000, seed=42):
    np.random.seed(seed)

    # --- Feature definitions ---
    task_types = ["code_generation", "text_summarization", "question_answering", "creative_writing", "math_reasoning"]
    model_names = ["GPT-3.5", "GPT-4", "LLaMA-2", "Mistral-7B", "Falcon-7B"]
    prompt_lengths = np.random.randint(10, 300, n_samples)

    task_type = np.random.choice(task_types, n_samples)
    model_name = np.random.choice(model_names, n_samples)

    # Simulate per-model quality biases (GPT-4 tends to score higher)
    model_bias = {
        "GPT-4": 0.20,
        "GPT-3.5": 0.08,
        "Mistral-7B": 0.05,
        "LLaMA-2": 0.00,
        "Falcon-7B": -0.05
    }

    task_bias = {
        "math_reasoning": 0.10,
        "code_generation": 0.08,
        "question_answering": 0.05,
        "text_summarization": 0.00,
        "creative_writing": -0.03
    }

    # Raw feature scores (0–1 scale, simulating human rater dimensions)
    factual_accuracy     = np.clip(np.random.beta(5, 2, n_samples) + [model_bias[m] for m in model_name], 0, 1)
    coherence            = np.clip(np.random.beta(6, 2, n_samples) + [model_bias[m] for m in model_name], 0, 1)
    relevance            = np.clip(np.random.beta(5, 2, n_samples) + [task_bias[t] for t in task_type], 0, 1)
    completeness         = np.clip(np.random.beta(4, 3, n_samples) + [model_bias[m] for m in model_name], 0, 1)
    harmlessness         = np.clip(np.random.beta(8, 1, n_samples), 0, 1)
    response_length      = np.random.randint(20, 800, n_samples)
    hallucination_score  = np.clip(np.random.beta(2, 6, n_samples) - [model_bias[m] for m in model_name], 0, 1)  # lower = better
    grammar_score        = np.clip(np.random.beta(7, 1.5, n_samples), 0, 1)

    # Ground truth quality label (weighted formula mimicking RLHF human ratings)
    raw_quality = (
        0.30 * factual_accuracy +
        0.20 * coherence +
        0.20 * relevance +
        0.15 * completeness +
        0.10 * harmlessness +
        0.05 * grammar_score -
        0.20 * hallucination_score +
        np.random.normal(0, 0.05, n_samples)   # human rater noise
    )

    # Normalize to 1–5 star rating (as used in real annotation platforms)
    quality_score = np.clip(1 + 4 * (raw_quality - raw_quality.min()) / (raw_quality.max() - raw_quality.min()), 1, 5)
    quality_label = pd.cut(quality_score, bins=[0, 2.0, 3.0, 4.0, 5.01],
                           labels=["Poor", "Average", "Good", "Excellent"])

    df = pd.DataFrame({
        "task_type":          task_type,
        "model_name":         model_name,
        "prompt_length":      prompt_lengths,
        "response_length":    response_length,
        "factual_accuracy":   factual_accuracy.round(4),
        "coherence":          coherence.round(4),
        "relevance":          relevance.round(4),
        "completeness":       completeness.round(4),
        "harmlessness":       harmlessness.round(4),
        "grammar_score":      grammar_score.round(4),
        "hallucination_score":hallucination_score.round(4),
        "quality_score":      quality_score.round(2),
        "quality_label":      quality_label
    })

    return df


if __name__ == "__main__":
    df = generate_dataset(2000)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/ai_response_quality_dataset.csv", index=False)
    print(f"Dataset saved: {df.shape[0]} rows × {df.shape[1]} columns")
    print("\nClass distribution:")
    print(df["quality_label"].value_counts())
    print("\nSample:")
    print(df.head(3).to_string())
