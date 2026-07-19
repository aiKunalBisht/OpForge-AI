# data/explore_task1.py
import os
from dotenv import load_dotenv

load_dotenv()                                           # load HF_TOKEN from .env first
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset
from collections import Counter

print("=" * 60)
print("TASK 1 — Sentiment Classification Dataset")
print("Source : cardiffnlp/tweet_eval  (sentiment subset)")
print("Why    : datasets 5.0.0 requires namespace/name format.")
print("         yelp_review_full has no namespace → fails.")
print("         tweet_eval has 3 classes already mapped:")
print("         0=negative  1=neutral  2=positive")
print("=" * 60)

print("\nLoading dataset...")
dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")

print("\n--- Dataset structure ---")
print(dataset)

print("\n--- Column names ---")
print(dataset["train"].column_names)

print("\n--- Features / data types ---")
print(dataset["train"].features)

print("\n--- First 3 raw samples ---")
names = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
for i in range(3):
    s = dataset["train"][i]
    print(f"\n  Sample {i+1}")
    print(f"  label : {s['label']}  ({names[s['label']]})")
    print(f"  text  : {s['text'][:120]}...")

print("\n--- Label distribution in train set ---")
# DSA: Counter = hash map  |  O(n) build  |  O(1) lookup
labels = [s["label"] for s in dataset["train"]]
dist   = Counter(labels)
total  = len(labels)
for lbl in sorted(dist):
    bar = "█" * (dist[lbl] // 50)
    pct = dist[lbl] / total * 100
    print(f"  {names[lbl]:10} (label {lbl}): {dist[lbl]:>6}  {pct:5.1f}%  {bar}")

print("\n--- Label mapping ---")
print("  Labels are already 0/1/2 — no conversion needed.")
print("  0 → NEGATIVE  (model output class 0)")
print("  1 → NEUTRAL   (model output class 1)")
print("  2 → POSITIVE  (model output class 2)")

print("\n--- Available splits ---")
for split, data in dataset.items():
    print(f"  {split:12}: {len(data):>8} samples")

print("\n--- Class balance check ---")
train_total = len(dataset["train"])
for lbl in sorted(dist):
    pct = dist[lbl] / train_total * 100
    if pct < 15:
        print(f"  ⚠ class {lbl} ({names[lbl]}) is underrepresented: {pct:.1f}%")
    else:
        print(f"  ✓ class {lbl} ({names[lbl]}): {pct:.1f}%")

print("\n--- What the model will learn ---")
print("  Input : tweet / review text  (string)")
print("  Output: 0, 1, or 2           (negative / neutral / positive)")
print("  Loss  : CrossEntropyLoss     (standard multi-class classification)")

print("\n✓ Task 1 dataset exploration complete.")
print("  Next: write tokeniser for this dataset, then explore_task2.py")