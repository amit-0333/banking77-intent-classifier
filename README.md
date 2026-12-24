# Banking77 Intent Classifier
Classifies bank customer messages into 77 intents.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Qwen2.5-0.5B + LoRA | 92.0% | 92.1% |
| TF-IDF + Logistic Regression | 85.5% | 85.3% |
| Gemini 3.5 Flash-Lite (zero-shot) | 83.7% | 82.3% |

Test set: 3,080 messages. Gemini was sent 40 messages per request.
Limit: English-only, clean data.
