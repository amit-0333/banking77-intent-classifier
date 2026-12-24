# Banking77 Intent Classifier

Classifying banking customer messages into 77 intents by fine-tuning **Qwen2.5-0.5B-Instruct** with **LoRA**, benchmarked against a TF-IDF baseline and zero-shot Gemini.

## Highlights

- Achieved **92.1% macro F1** on 77-intent banking message classification, **9.8 points above Gemini 3.5 Flash-Lite (zero-shot)**, by fine-tuning Qwen2.5-0.5B with LoRA.
- Improved macro F1 from **85.3% to 92.1%** over a TF-IDF + logistic regression baseline, evaluated on **3,080 test messages**.

## Results

| Model | Accuracy | Macro F1 | Wrong out of 3,080 |
|---|---|---|---|
| **Qwen2.5-0.5B + LoRA** | **92.0%** | **92.1%** | **245** |
| TF-IDF + logistic regression | 85.5% | 85.3% | 448 |
| Gemini 3.5 Flash-Lite (zero-shot) | 83.7% | 82.3% | 502 |

Compared by number of errors, the fine-tuned model makes **45% fewer** than the baseline and **51% fewer** than Gemini.

**Reading the comparison:** the Qwen model and the baseline both learned from 10,003 labelled messages. Gemini received only the 77 intent names, with no examples. The results show what fine-tuning adds over prompting without examples, not which underlying model is stronger. A few-shot Gemini run was not tested.

## Dataset

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) contains online banking queries, each labelled with one of 77 intents.

| Split | Messages |
|---|---|
| Train | 10,003 |
| Test | 3,080 |

Example: `"I am still waiting on my card?"`

## Approach

### 1. Baseline
TF-IDF features (unigrams and bigrams) with logistic regression (`max_iter=1000`).

### 2. Fine-tuned Qwen
A 77-class classification head on Qwen2.5-0.5B-Instruct, trained with LoRA.

| Setting | Value |
|---|---|
| LoRA rank / alpha | 16 / 32 |
| Target modules | `q_proj`, `v_proj` |
| Epochs | 5 |
| Batch size | 16 |
| Learning rate | 2e-4 |
| Max sequence length | 128 tokens |
| Mixed precision | fp16 |

### 3. Gemini comparison
- Model: `gemini-3.5-flash-lite`, temperature 0, JSON output
- 40 messages per request, 77 batches
- Busy-server errors are retried; a batch that keeps returning unusable output is split into smaller ones
- Final run: 0 unanswered or invalid predictions
- Recorded usage: 93,383 input tokens and 29,722 output tokens

## Inference speed

**Median 356 ms per message** on Google Colab, running on CPU. This was measured over 20 predictions (5 messages repeated 4 times). Gemini latency was not measured.

## How to run

The notebook is written for **Google Colab**. Use a GPU runtime for training.

1. Open `fine_tune_Qwen2.5-0.5B-Instruct.ipynb` in Colab.
2. Run Steps 1 to 5 to load the data, train, evaluate and save the adapter.
3. For the Gemini comparison, run the **"Step 6 continued"** cell and enter your API key when asked. It runs the full test on its own, so you can skip the first Step 6 cell.
4. For Steps 7 to 9, upload `banking77-lora.zip`. If Colab renames it, for example to `banking77-lora (1).zip`, update the filename in the Step 8 cell.

Main libraries: `transformers`, `peft`, `datasets`, `torch`, `scikit-learn`, `google-genai`.

## Using the saved model

Step 4 saves the adapter to `banking77-lora/`. To load it:

```python
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("banking77-lora")
model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", num_labels=77, dtype=torch.float32)
model.config.pad_token_id = tok.pad_token_id
model = PeftModel.from_pretrained(model, "banking77-lora").eval()

names = load_dataset(
    "PolyAI/banking77", revision="refs/convert/parquet"
)["test"].features["label"].names

def predict(text):
    with torch.no_grad():
        logits = model(**tok(text, return_tensors="pt")).logits
    return names[logits.argmax(-1).item()]

print(predict("I lost my card"))
```

Sample predictions from the trained model:

| Message | Predicted intent |
|---|---|
| I lost my card | `lost_or_stolen_card` |
| Why was I charged twice? | `transaction_charged_twice` |

## Limitations

- Results come from a single training run, so scores may vary slightly on retraining.
- The model always picks one of the 77 intents, even for an unrelated message.
- The reloaded adapter was timed, but not re-scored on the test set.

## Reference

Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020 (introduces Banking77).
