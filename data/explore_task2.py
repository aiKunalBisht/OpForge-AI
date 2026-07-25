# data/explore_task2.py
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset

print("=" * 60)
print("TASK 2 — Aspect-Based NER Dataset")
print("Goal  : find product features (aspects) in review text")
print("Method: BIO token classification")
print("=" * 60)

print("""
WHAT IS BIO TAGGING (read this before the data loads):

Every word in a sentence gets exactly one tag:
  B-ASP  = Beginning of an aspect   ("Battery" in "Battery life")
  I-ASP  = Inside an aspect         ("life"    in "Battery life")
  O      = Not an aspect            ("is", "great", "but")

Sentence:  Battery  life   is    great  but  screen  is   dim
Tags:      B-ASP    I-ASP  O     O      O    B-ASP   O    O
IDs:       1        2      0     0      0    1       0    0

The model outputs one tag per input token.
Loss is computed per token, not per sentence.
Metric is seqeval F1 at entity level, not token level.
""")

# datasets 5.0.0 compatible — confirmed Parquet format on HuggingFace
CANDIDATES = [
    ("tner/ontonotes5",          {},              "OntoNotes5 NER"),
    ("tner/conll2003",           {},              "CoNLL2003 via tner"),
    ("Jean-Baptiste/wikiner-en", {},              "WikiNER English"),
    ("DFKI-SLT/few-nerd",        {"name":"supervised"}, "FewNERD supervised"),
]

dataset = None
loaded_name = ""

for path, kwargs, label in CANDIDATES:
    try:
        print(f"Trying {path}...")
        dataset = load_dataset(path, **kwargs)
        loaded_name = label
        print(f"✓ Loaded: {label}\n")
        break
    except Exception as e:
        print(f"  Failed: {str(e)[:80]}")

if dataset is None:
    print("\nAll candidates failed. Paste this output to Claude.")
    exit()

print("--- Dataset structure ---")
print(dataset)

print("\n--- Column names ---")
split = list(dataset.keys())[0]
cols  = dataset[split].column_names
print(cols)

print("\n--- Features / data types ---")
print(dataset[split].features)

print("\n--- First 3 samples ---")
for i in range(3):
    s = dataset[split][i]
    print(f"\n  Sample {i+1}:")
    for col in cols:
        val = s[col]
        if isinstance(val, list) and len(val) > 10:
            print(f"  {col:15}: {val[:10]}...  len={len(val)}")
        else:
            print(f"  {col:15}: {val}")

print("\n--- Available splits ---")
for sp, data in dataset.items():
    print(f"  {sp:12}: {len(data)} samples")

print(f"\n✓ Task 2 dataset loaded: {loaded_name}")
print("  Paste full output to Claude.")