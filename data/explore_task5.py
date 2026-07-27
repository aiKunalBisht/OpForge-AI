# data/explore_task5.py
# Task 5: Fake Review Detection
# Model  : Phi-2 (2.7B) + QLoRA
# Method : Binary classification — genuine (0) vs fake (1)

import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset
from collections import Counter

print("=" * 60)
print("TASK 5 — Fake Review Detection Dataset")
print("Model  : Phi-2 (2.7B) + QLoRA")
print("Method : Binary classification")
print("=" * 60)

print("""
WHAT IS QLoRA — READ BEFORE THE DATA LOADS:

You already know LoRA from Task 4:
  Train small matrices A and B instead of full weight W
  ΔW = B × A  |  only 0.38% of params get gradients

QLoRA adds one more idea on top: QUANTIZATION.

Normal storage of Phi-2 weights (2.7B params):
  float32 → 4 bytes per number → 2.7B × 4 = 10.8 GB
  float16 → 2 bytes per number → 2.7B × 2 =  5.4 GB

4-bit NF4 quantization:
  NF4    → 0.5 bytes per number → 2.7B × 0.5 = 1.35 GB

The base model weights are stored in 4-bit NF4 format.
The LoRA adapter matrices A and B stay in bfloat16.
Combined memory: ~1.35 GB (base) + ~50 MB (adapters) = ~1.4 GB

Colab free T4 has 16 GB VRAM.
You use ~1.4 GB for the model — 14 GB left for activations and batch.
Training a 2.7B model on a free GPU. That is QLoRA.

NF4 = NormalFloat4:
  Neural network weights follow a normal (bell curve) distribution.
  NF4 places its 16 quantization levels to match that distribution.
  More levels near zero (where most weights cluster).
  Fewer levels at extremes (rare large weights).
  Result: better accuracy than standard INT4 quantization.

Double quantization:
  The quantization constants themselves take memory.
  Double quantization quantizes THOSE constants too.
  Saves another ~0.37 bits per parameter.

bitsandbytes library handles all of this automatically.
You configure it with BitsAndBytesConfig — 4 lines of code.
DO NOT install bitsandbytes on Windows locally.
Install it only inside Google Colab before Task 5 training.
""")

# datasets 5.0.0 compatible candidates
CANDIDATES = [
    ("mcauleylab/deceptive_opinion_spam", {},
     "Deceptive Opinion Spam — Ott et al. gold standard"),

    ("brandenchan/deceptive-opinion-spam-corpus", {},
     "Deceptive Opinion Spam — alternate upload"),

    ("fhamborg/news_sentiment_newsmtsc", {"name": "mt"},
     "Fallback NLP binary classification dataset"),

    ("dair-ai/emotion",  {},
     "Emotion dataset — binary collapse possible"),
]

dataset     = None
description = ""

for path, kwargs, desc in CANDIDATES:
    try:
        print(f"Trying {path}...")
        dataset     = load_dataset(path, **kwargs)
        description = desc
        print(f"✓ Loaded: {desc}\n")
        break
    except Exception as e:
        print(f"  Failed: {str(e)[:80]}")

if dataset is None:
    print("\nAll candidates failed.")
    print("Run this instead to create a synthetic dataset:")
    print("  python data/build_fake_synthetic.py")
    exit()

split = list(dataset.keys())[0]

print("--- Dataset structure ---")
print(dataset)

print(f"\n--- Column names ---")
print(dataset[split].column_names)

print(f"\n--- Features ---")
print(dataset[split].features)

print("\n--- First 3 samples ---")
for i in range(3):
    s = dataset[split][i]
    print(f"\n  Sample {i+1}:")
    for col in dataset[split].column_names:
        val = s[col]
        if isinstance(val, str) and len(val) > 100:
            print(f"  {col:10}: {val[:100]}...")
        else:
            print(f"  {col:10}: {val}")

print("\n--- Label distribution ---")
# DSA: Counter hash map  |  O(n) build  |  O(1) lookup
labels = [s["label"] for s in dataset[split]]
dist   = Counter(labels)
total  = len(labels)
for lbl, cnt in sorted(dist.items()):
    pct = cnt / total * 100
    print(f"  label {lbl}: {cnt:>6} samples  ({pct:.1f}%)")

print("\n--- Available splits ---")
for sp, data in dataset.items():
    print(f"  {sp:12}: {len(data)} samples")

print(f"\n--- Dataset: {description}")
print("\n--- What the model will learn ---")
print("  Input  : review text")
print("  Output : 0 (genuine) or 1 (fake)")
print("  Loss   : CrossEntropyLoss (binary)")
print("  Metric : F1, accuracy, precision, recall")

print("\n✓ Task 5 dataset exploration complete.")
print("  Next: python data/tokenise_task5.py")