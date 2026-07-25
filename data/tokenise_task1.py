# data/tokenise_task1.py
# Run: python data/tokenise_task1.py
# Tests the tokeniser locally on CPU before Colab training.
# No model loaded. No GPU needed. Just the tokeniser.

import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset
from transformers import AutoTokenizer
from collections import Counter

# ── CONFIG ────────────────────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128        # tweets are short — 512 is overkill and wastes compute
DATASET    = "cardiffnlp/tweet_eval"
SUBSET     = "sentiment"

print("=" * 60)
print("TASK 1 — Tokeniser Test")
print(f"Model     : {MODEL_NAME}")
print(f"Max length: {MAX_LENGTH}")
print("=" * 60)

# ── LOAD DATASET ──────────────────────────────────────────────────────────────
print("\nLoading dataset...")
dataset = load_dataset(DATASET, SUBSET)

# ── LOAD TOKENISER ────────────────────────────────────────────────────────────
print(f"Loading tokeniser: {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"Vocab size: {tokenizer.vocab_size}")
print(f"Max model length: {tokenizer.model_max_length}")

# ── TOKENISE FUNCTION ─────────────────────────────────────────────────────────
# This exact function goes into the Colab training notebook.
# padding=False here — DataCollatorWithPadding pads per batch dynamically.
# This is more memory-efficient than padding everything to MAX_LENGTH upfront.
def tokenise(batch):
    return tokenizer(
        batch["text"],
        truncation=True,       # cut anything longer than MAX_LENGTH
        max_length=MAX_LENGTH,
        padding=False,         # DataCollatorWithPadding handles this per batch
    )

# ── TEST ON 10 SAMPLES FIRST ──────────────────────────────────────────────────
print("\n--- Tokenising 10 samples (CPU test) ---")
sample_10 = dataset["train"].select(range(10))
tokenised_10 = sample_10.map(tokenise, batched=True)

for i in range(3):
    s = tokenised_10[i]
    print(f"\n  Sample {i+1}")
    print(f"  text        : {s['text'][:60]}...")
    print(f"  label       : {s['label']}")
    print(f"  input_ids   : {s['input_ids'][:8]}...  (len={len(s['input_ids'])})")
    print(f"  attn_mask   : {s['attention_mask'][:8]}...  (len={len(s['attention_mask'])})")

# ── CHECK: label column still present ────────────────────────────────────────
print("\n--- Column check after tokenisation ---")
print(f"  Columns: {tokenised_10.column_names}")
assert "label" in tokenised_10.column_names, "label column missing — Trainer needs it"
assert "input_ids" in tokenised_10.column_names, "input_ids missing"
assert "attention_mask" in tokenised_10.column_names, "attention_mask missing"
print("  ✓ All required columns present")

# ── TOKENISE FULL DATASET ─────────────────────────────────────────────────────
print("\n--- Tokenising full dataset (this may take 1-2 minutes on CPU) ---")
tokenised = dataset.map(
    tokenise,
    batched=True,
    batch_size=256,
    desc="Tokenising",
)
print(f"  train : {len(tokenised['train'])} samples")
print(f"  val   : {len(tokenised['validation'])} samples")
print(f"  test  : {len(tokenised['test'])} samples")

# ── SEQUENCE LENGTH ANALYSIS ──────────────────────────────────────────────────
# DSA: sorted list for percentile calculation
# Algorithm: index access after sort  |  Big-O: O(n log n)
print("\n--- Sequence length distribution (train set) ---")
lengths = sorted([len(x) for x in tokenised["train"]["input_ids"]])
n       = len(lengths)

percentiles = [50, 75, 90, 95, 99, 100]
for p in percentiles:
    idx = min(int(n * p / 100), n - 1)
    print(f"  p{p:>3}: {lengths[idx]:>4} tokens")

truncated = sum(1 for l in lengths if l == MAX_LENGTH)
print(f"\n  Truncated (hit {MAX_LENGTH} token limit): {truncated} / {n}  "
      f"({truncated/n*100:.1f}%)")

if truncated / n > 0.10:
    print(f"  ⚠  More than 10% truncated — consider increasing MAX_LENGTH")
else:
    print(f"  ✓  Truncation is minimal — MAX_LENGTH={MAX_LENGTH} is correct")

# ── CLASS WEIGHT CALCULATION ──────────────────────────────────────────────────
# DSA: Counter hash map  |  O(n) build  |  O(1) lookup
# Used later in training to penalise the model less for the minority class
print("\n--- Class weights for imbalanced dataset ---")
print("  NEGATIVE is only 15.5% of training data.")
print("  We will pass class_weight to CrossEntropyLoss in training.")
print("  Formula: weight[c] = total_samples / (num_classes * count[c])")

labels  = tokenised["train"]["label"]
counts  = Counter(labels)
total   = len(labels)
n_class = 3
names   = ["NEGATIVE", "NEUTRAL", "POSITIVE"]

weights = []
for c in range(n_class):
    w = total / (n_class * counts[c])
    weights.append(round(w, 4))
    print(f"  class {c} ({names[c]:>10}): count={counts[c]:>6}  weight={w:.4f}")

print(f"\n  class_weights = {weights}")
print("  Pass this to: nn.CrossEntropyLoss(weight=torch.tensor(weights))")
print("  in the Colab training notebook.")

# ── SAVE PROCESSED DATASET ────────────────────────────────────────────────────
print("\n--- Saving tokenised dataset to data/processed/task1/ ---")
os.makedirs("data/processed/task1", exist_ok=True)
tokenised.save_to_disk("data/processed/task1")
print("  ✓ Saved — load later with: load_from_disk('data/processed/task1')")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 1 TOKENISER SUMMARY")
print("=" * 60)
print(f"  Model          : {MODEL_NAME}")
print(f"  Max length     : {MAX_LENGTH}")
print(f"  Train samples  : {len(tokenised['train'])}")
print(f"  Val samples    : {len(tokenised['validation'])}")
print(f"  Test samples   : {len(tokenised['test'])}")
print(f"  Truncation     : {truncated/n*100:.1f}%")
print(f"  Class weights  : {weights}")
print(f"  Columns        : {tokenised['train'].column_names}")
print("\n✓ Tokeniser verified. Ready for Colab training.")
print("  Next: python data/explore_task2.py")