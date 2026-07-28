# data/tokenise_task5.py
# Task 5: Fake Review Detection tokeniser
# Model : Phi-2 (2.7B) + QLoRA
# Input : data/processed/task5_fake_reviews.jsonl (800 records)
# Output: data/processed/task5/

import os, json, random
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from collections import Counter

# ── CONFIG ─────────────────────────────────────────────────────────────────────
MODEL_NAME = "microsoft/phi-2"
MAX_LENGTH = 128    # tweets are short — confirmed safe from Task 1 analysis

print("=" * 60)
print("TASK 5 — Tokeniser for Fake Review Detection")
print(f"Model     : {MODEL_NAME}")
print(f"Max length: {MAX_LENGTH}")
print("=" * 60)

# ── LOAD JSONL ─────────────────────────────────────────────────────────────────
INPUT_PATH = "data/processed/task5_fake_reviews.jsonl"
print(f"\nLoading {INPUT_PATH}...")

records = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        records.append({"text": obj["text"], "label": obj["label"]})

print(f"Total records: {len(records)}")

# DSA: Counter hash map — O(n) to verify balance
dist = Counter(r["label"] for r in records)
print(f"Genuine (0): {dist[0]}  |  Fake (1): {dist[1]}")

# ── TRAIN / VAL / TEST SPLIT ──────────────────────────────────────────────────
# DSA: list slicing — O(n)
# 70% train, 15% val, 15% test
total     = len(records)
random.seed(42)          # seed = reproducible shuffle every time
random.shuffle(records)  # mixes genuine and fake throughout
train_end = int(total * 0.70)
val_end   = int(total * 0.85)

train_data = records[:train_end]
val_data   = records[train_end:val_end]
test_data  = records[val_end:]

print(f"\nSplit:")
print(f"  Train : {len(train_data)}")
print(f"  Val   : {len(val_data)}")
print(f"  Test  : {len(test_data)}")

dataset = DatasetDict({
    "train":      Dataset.from_list(train_data),
    "validation": Dataset.from_list(val_data),
    "test":       Dataset.from_list(test_data),
})

# ── LOAD TOKENISER ────────────────────────────────────────────────────────────
print(f"\nLoading tokeniser: {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)
tokenizer.pad_token = tokenizer.eos_token
print(f"Vocab size: {tokenizer.vocab_size}")

# ── TOKENISE FUNCTION ─────────────────────────────────────────────────────────
def tokenise(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )

# ── TEST ON 3 SAMPLES ─────────────────────────────────────────────────────────
print("\n--- Test on 3 samples ---")
sample_3    = dataset["train"].select(range(3))
tokenised_3 = sample_3.map(tokenise, batched=True)

label_names = ["genuine", "fake"]
for i in range(3):
    s = tokenised_3[i]
    print(f"\n  Sample {i+1}")
    print(f"  label     : {s['label']}  ({label_names[s['label']]})")
    print(f"  text      : {s['text'][:60]}...")
    print(f"  input_ids : {s['input_ids'][:6]}...  len={len(s['input_ids'])}")

# ── COLUMN CHECK ──────────────────────────────────────────────────────────────
print("\n--- Column check ---")
print(f"  Columns: {tokenised_3.column_names}")
assert "label"          in tokenised_3.column_names
assert "input_ids"      in tokenised_3.column_names
assert "attention_mask" in tokenised_3.column_names
print("  ✓ All required columns present")

# ── TOKENISE FULL DATASET ─────────────────────────────────────────────────────
print("\n--- Tokenising full dataset ---")
tokenised = dataset.map(
    tokenise,
    batched=True,
    batch_size=256,
    desc="Tokenising",
)
print(f"  train      : {len(tokenised['train'])}")
print(f"  validation : {len(tokenised['validation'])}")
print(f"  test       : {len(tokenised['test'])}")

# ── LENGTH DISTRIBUTION ───────────────────────────────────────────────────────
# DSA: sorted list  |  O(n log n)
print("\n--- Sequence length distribution (train) ---")
lengths   = sorted([len(x) for x in tokenised["train"]["input_ids"]])
n         = len(lengths)
truncated = sum(1 for l in lengths if l == MAX_LENGTH)

for p in [50, 75, 90, 95, 99, 100]:
    idx = min(int(n * p / 100), n - 1)
    print(f"  p{p:>3}: {lengths[idx]:>4} tokens")

print(f"\n  Truncated at {MAX_LENGTH}: {truncated}/{n}  ({truncated/n*100:.1f}%)")
if truncated / n > 0.10:
    print(f"  ⚠  Over 10% truncated — consider increasing MAX_LENGTH")
else:
    print(f"  ✓  Truncation acceptable")

# ── CLASS BALANCE CHECK ───────────────────────────────────────────────────────
print("\n--- Class balance in each split ---")
for split_name in ["train", "validation", "test"]:
    split_labels = tokenised[split_name]["label"]
    split_dist   = Counter(split_labels)
    total_split  = len(split_labels)
    g_pct = split_dist[0] / total_split * 100
    f_pct = split_dist[1] / total_split * 100
    print(f"  {split_name:12}: genuine={split_dist[0]} ({g_pct:.0f}%)  "
          f"fake={split_dist[1]} ({f_pct:.0f}%)")

# ── SAVE ──────────────────────────────────────────────────────────────────────
print("\n--- Saving to data/processed/task5/ ---")
os.makedirs("data/processed/task5", exist_ok=True)
tokenised.save_to_disk("data/processed/task5")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 5 TOKENISER SUMMARY")
print("=" * 60)
print(f"  Model          : {MODEL_NAME}")
print(f"  Max length     : {MAX_LENGTH}")
print(f"  Train samples  : {len(tokenised['train'])}")
print(f"  Val samples    : {len(tokenised['validation'])}")
print(f"  Test samples   : {len(tokenised['test'])}")
print(f"  Truncation     : {truncated/n*100:.1f}%")
print(f"  Classes        : 0=genuine  1=fake")
print(f"  Columns        : {tokenised['train'].column_names}")
print(f"  Saved to       : data/processed/task5/")
print("\n✓ Task 5 tokeniser complete.")
print("  Phase 1 is done. All 5 datasets explored and tokenised.")
print("  Next phase: Google Colab training.")