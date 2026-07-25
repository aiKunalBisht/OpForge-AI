# data/tokenise_task2.py
# Run: python data/tokenise_task2.py
# Task 2: NER token classification using FewNERD supervised
# Model : BERT-base-uncased
# Key challenge: word-level labels must align to subword tokens

import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset
from transformers import AutoTokenizer

# ── CONFIG ─────────────────────────────────────────────────────────────────────
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
LABEL_NAMES = ['O', 'art', 'building', 'event', 'location',
               'organization', 'other', 'person', 'product']
NUM_LABELS  = len(LABEL_NAMES)
LABEL2ID    = {l: i for i, l in enumerate(LABEL_NAMES)}
ID2LABEL    = {i: l for i, l in enumerate(LABEL_NAMES)}

print("=" * 60)
print("TASK 2 — Tokeniser for NER Token Classification")
print(f"Model     : {MODEL_NAME}")
print(f"Max length: {MAX_LENGTH}")
print(f"Labels    : {LABEL_NAMES}")
print("=" * 60)

# ── THE CORE PROBLEM ───────────────────────────────────────────────────────────
print("""
THE SUBWORD ALIGNMENT PROBLEM:

FewNERD gives us words and one label per word:
  words  : ["Battery", "life",  "is",  "great"]
  labels : [8,          8,       0,      0    ]
                        ↑ product              ↑ O

BERT tokenises "Battery" → ["battery"] (fine)
But "life"    → ["li", "##fe"]  (splits into 2 subword tokens)

Now labels and tokens are misaligned:
  tokens : ["battery", "li", "##fe", "is",  "great"]
  labels : [8,          8,    ???,    0,      0    ]
                              ↑ what goes here?

Fix: assign -100 to all subword continuations (## tokens).
  labels : [8,         8,    -100,   0,      0    ]

PyTorch CrossEntropyLoss ignores -100 automatically.
So the model only learns from the FIRST subword of each word.
This is the standard approach used across all NER papers.
""")

# ── LOAD ───────────────────────────────────────────────────────────────────────
print("Loading FewNERD supervised...")
dataset   = load_dataset("DFKI-SLT/few-nerd", name="supervised")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

# ── ALIGNMENT FUNCTION ─────────────────────────────────────────────────────────
# DSA: hash map (word_id → label) for O(1) label lookup per token
# Algorithm: iterate tokens, use word_ids() to find parent word
# Big-O: O(T) where T = number of subword tokens in sequence

def tokenise_and_align(batch):
    tokenised = tokenizer(
        batch["tokens"],           # list of word lists (already split)
        is_split_into_words=True,  # CRITICAL: tells tokenizer input is pre-split
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )

    all_labels = []
    for i, word_labels in enumerate(batch["ner_tags"]):
        word_ids   = tokenised.word_ids(batch_index=i)
        # word_ids maps each subword token → its parent word index
        # Example: ["bat","##tery","is"] → [0, 0, 1]
        # Special tokens ([CLS], [SEP]) map to None

        prev_word  = None
        label_ids  = []

        for word_id in word_ids:
            if word_id is None:
                # [CLS] and [SEP] tokens — not real words, ignore in loss
                label_ids.append(-100)

            elif word_id != prev_word:
                # First subword of a new word — assign the real label
                label_ids.append(word_labels[word_id])

            else:
                # Continuation subword (e.g. ##tery) — assign -100
                # Model does not learn from these tokens
                label_ids.append(-100)

            prev_word = word_id

        all_labels.append(label_ids)

    tokenised["labels"] = all_labels
    return tokenised

# ── TEST ON 3 SAMPLES ──────────────────────────────────────────────────────────
print("\n--- Alignment test on 3 samples ---")
sample_3    = dataset["train"].select(range(3))
tokenised_3 = sample_3.map(tokenise_and_align, batched=True,
                            remove_columns=["id", "fine_ner_tags"])

for i in range(3):
    s         = tokenised_3[i]
    orig      = dataset["train"][i]
    input_ids = s["input_ids"]
    labels    = s["labels"]
    tokens    = tokenizer.convert_ids_to_tokens(input_ids)

    print(f"\n  Sample {i+1}")
    print(f"  Original words : {orig['tokens'][:6]}")
    print(f"  Original labels: {orig['ner_tags'][:6]}")
    print(f"  Subword tokens : {tokens[:10]}")
    print(f"  Aligned labels : {labels[:10]}")
    print(f"  (-100 = continuation subword or special token, ignored in loss)")

# ── COLUMN CHECK ──────────────────────────────────────────────────────────────
print("\n--- Column check ---")
print(f"  Columns: {tokenised_3.column_names}")
assert "labels"           in tokenised_3.column_names
assert "input_ids"        in tokenised_3.column_names
assert "attention_mask"   in tokenised_3.column_names
print("  ✓ All required columns present")

# ── TOKENISE FULL DATASET ─────────────────────────────────────────────────────
print("\n--- Tokenising full dataset ---")
tokenised = dataset.map(
    tokenise_and_align,
    batched=True,
    batch_size=256,
    remove_columns=["id", "fine_ner_tags"],
    desc="Tokenising",
)
print(f"  train      : {len(tokenised['train'])} samples")
print(f"  validation : {len(tokenised['validation'])} samples")
print(f"  test       : {len(tokenised['test'])} samples")

# ── LENGTH DISTRIBUTION ────────────────────────────────────────────────────────
# DSA: sorted list for percentile lookup  |  O(n log n)
print("\n--- Sequence length distribution (train) ---")
lengths    = sorted([len(x) for x in tokenised["train"]["input_ids"]])
n          = len(lengths)
truncated  = sum(1 for l in lengths if l == MAX_LENGTH)

for p in [50, 75, 90, 95, 99, 100]:
    idx = min(int(n * p / 100), n - 1)
    print(f"  p{p:>3}: {lengths[idx]:>4} tokens")

print(f"\n  Truncated at {MAX_LENGTH}: {truncated}/{n}  ({truncated/n*100:.1f}%)")
if truncated / n > 0.10:
    print(f"  ⚠  Over 10% truncated — consider increasing MAX_LENGTH")
else:
    print(f"  ✓  Truncation acceptable")

# ── LABEL DISTRIBUTION ────────────────────────────────────────────────────────
print("\n--- Label distribution (real tokens only, excluding -100) ---")
from collections import Counter
# DSA: Counter hash map  |  O(n) build
all_labels = [
    lbl
    for seq in tokenised["train"]["labels"]
    for lbl in seq
    if lbl != -100         # exclude padding and subword continuations
]
dist  = Counter(all_labels)
total = sum(dist.values())

for lbl_id in sorted(dist):
    name = LABEL_NAMES[lbl_id]
    pct  = dist[lbl_id] / total * 100
    bar  = "█" * max(1, int(pct))
    print(f"  {lbl_id} {name:15}: {dist[lbl_id]:>8}  {pct:5.1f}%  {bar}")

# ── SAVE ──────────────────────────────────────────────────────────────────────
print("\n--- Saving to data/processed/task2/ ---")
os.makedirs("data/processed/task2", exist_ok=True)
tokenised.save_to_disk("data/processed/task2")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 2 TOKENISER SUMMARY")
print("=" * 60)
print(f"  Model          : {MODEL_NAME}")
print(f"  Max length     : {MAX_LENGTH}")
print(f"  Num labels     : {NUM_LABELS}  {LABEL_NAMES}")
print(f"  Train samples  : {len(tokenised['train'])}")
print(f"  Val samples    : {len(tokenised['validation'])}")
print(f"  Test samples   : {len(tokenised['test'])}")
print(f"  Truncation     : {truncated/n*100:.1f}%")
print(f"  Columns        : {tokenised['train'].column_names}")
print(f"  Saved to       : data/processed/task2/")
print("\n✓ Task 2 tokeniser complete. Ready for Colab training.")
print("  Next: python data/explore_task3.py")