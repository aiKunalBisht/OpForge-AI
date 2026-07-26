# data/explore_task3.py
# Task 3: Review Summarisation
# Model  : T5-small (encoder-decoder)
# Method : Seq2Seq fine-tuning
# Input  : full review text  (encoder)
# Output : short summary     (decoder generates it)

import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset

print("=" * 60)
print("TASK 3 — Summarisation Dataset")
print("Goal  : given a review, generate a short summary")
print("Model : T5-small (encoder-decoder)")
print("=" * 60)

print("""
HOW T5 SUMMARISATION WORKS:

T5 treats every NLP task as text-to-text.
You prefix the input with a task name so T5 knows what to do:

  Encoder input : "summarize: The battery life on this phone
                   is absolutely terrible. It barely lasts
                   3 hours even with light usage..."

  Decoder output: "Poor battery life, barely lasts 3 hours."

During training:
  - Encoder reads the full review
  - Decoder is trained to produce the target summary
  - Loss is computed on decoder output tokens only
  - This is called teacher forcing

During inference:
  - Encoder reads the review
  - Decoder generates tokens one by one (autoregressive)
  - Stops at end-of-sequence token
  - No target needed — model generates freely

Metric: ROUGE (not F1)
  ROUGE-1 = overlap of single words
  ROUGE-2 = overlap of word pairs
  ROUGE-L = longest common subsequence
  Higher is better. Range 0-1.
""")

# datasets 5.0.0 compatible candidates — Parquet format only
CANDIDATES = [
    ("knkarthick/dialogsum", {}, "dialogue", "summary",
     "DialogSum — 13k dialogues with human summaries"),

    ("EdinburghNLP/xsum",          {},  "document", "summary",
     "XSum — 226k BBC articles with one-sentence summaries"),

    ("ccdv/arxiv-summarization",   {"name": "section"}, "article", "abstract",
     "ArXiv — paper sections with abstracts"),

    ("Samsung/samsum",             {},  "dialogue", "summary",
     "SAMSum — messenger dialogues with summaries"),
]

dataset     = None
input_col   = ""
target_col  = ""
description = ""

for path, kwargs, inp, tgt, desc in CANDIDATES:
    try:
        print(f"Trying {path}...")
        dataset     = load_dataset(path, **kwargs)
        input_col   = inp
        target_col  = tgt
        description = desc
        print(f"✓ Loaded: {desc}\n")
        break
    except Exception as e:
        print(f"  Failed: {str(e)[:80]}")

if dataset is None:
    print("\nAll candidates failed — paste this output to continue.")
    exit()

print("--- Dataset structure ---")
print(dataset)

split = list(dataset.keys())[0]

print(f"\n--- Column names ---")
print(dataset[split].column_names)

print(f"\n--- Input column  : '{input_col}'")
print(f"--- Target column : '{target_col}'")

print("\n--- First 3 samples ---")
for i in range(3):
    s = dataset[split][i]
    inp = s[input_col]
    tgt = s[target_col]
    print(f"\n  Sample {i+1}")
    print(f"  INPUT  ({len(inp.split())} words): {inp[:150]}...")
    print(f"  TARGET ({len(tgt.split())} words): {tgt}")

print("\n--- Input length distribution ---")
# DSA: sorted list  |  O(n log n)
from collections import Counter
lengths = sorted([len(s[input_col].split())
                  for s in dataset[split]])
n = len(lengths)
for p in [50, 75, 90, 95, 99, 100]:
    idx = min(int(n * p / 100), n - 1)
    print(f"  p{p:>3}: {lengths[idx]:>5} words")

print("\n--- Target length distribution ---")
t_lengths = sorted([len(s[target_col].split())
                    for s in dataset[split]])
for p in [50, 75, 90, 95, 99, 100]:
    idx = min(int(n * p / 100), n - 1)
    print(f"  p{p:>3}: {t_lengths[idx]:>4} words")

print("\n--- Available splits ---")
for sp, data in dataset.items():
    print(f"  {sp:12}: {len(data)} samples")

print(f"\n--- Dataset chosen: {description}")
print(f"--- Input column  : {input_col}")
print(f"--- Target column : {target_col}")
print(f"\n--- T5 input format (with task prefix) ---")
sample = dataset[split][0]
print(f"  'summarize: {sample[input_col][:100]}...'")
print(f"  → target: '{sample[target_col]}'")

print("\n--- What the model will learn ---")
print("  Input  : 'summarize: <full review text>'")
print("  Output : '<short summary>'")
print("  Loss   : CrossEntropyLoss on decoder output tokens")
print("  Metric : ROUGE-1, ROUGE-2, ROUGE-L")

print("\n✓ Task 3 dataset exploration complete.")
print("  Next: python data/tokenise_task3.py")