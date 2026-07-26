# data/tokenise_task3.py
# Task 3: Seq2Seq summarisation tokeniser
# Model : T5-small
# Key difference from Tasks 1 and 2:
#   Task 1, 2 → one tokenisation pass (input only)
#   Task 3    → two tokenisation passes (encoder input + decoder labels)

import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset
from transformers import AutoTokenizer

# ── CONFIG ─────────────────────────────────────────────────────────────────────
MODEL_NAME        = "t5-small"
MAX_INPUT_LENGTH  = 512    # covers p99 of dialogue lengths (375 words ≈ 450 tokens)
MAX_TARGET_LENGTH = 128    # covers p99 of summary lengths  (57 words  ≈ 70 tokens)
PREFIX            = "summarize: "   # T5 task prefix — tells the model what to do

print("=" * 60)
print("TASK 3 — T5-small Seq2Seq Tokeniser")
print(f"Model            : {MODEL_NAME}")
print(f"Max input length : {MAX_INPUT_LENGTH}")
print(f"Max target length: {MAX_TARGET_LENGTH}")
print(f"Task prefix      : '{PREFIX}'")
print("=" * 60)

print("""
WHY TWO TOKENISATION PASSES:

In Tasks 1 and 2, the model reads input and outputs a label.
One pass: tokenise the input text.

In Task 3, the model reads input AND generates output text.
Two passes are needed:

  Pass 1 — ENCODER SIDE (the input):
    "summarize: #Person1#: Hi, Mr. Smith..."
    → input_ids, attention_mask
    → fed to T5 encoder

  Pass 2 — DECODER SIDE (the target summary):
    "Mr. Smith is getting a check-up..."
    → labels (token IDs the decoder must predict)
    → padding positions replaced with -100
    → CrossEntropyLoss ignores -100

During training:
  Encoder reads input_ids    → produces context vectors
  Decoder reads labels[:-1]  → predicts labels[1:]  (teacher forcing)
  Loss computed on decoder predictions only

During inference (no target available):
  Encoder reads input_ids
  Decoder generates freely, token by token
  Stops at </s> end-of-sequence token
""")

# ── LOAD ───────────────────────────────────────────────────────────────────────
print("Loading DialogSum...")
dataset   = load_dataset("knkarthick/dialogsum")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"T5 vocab size    : {tokenizer.vocab_size}")
print(f"T5 model max len : {tokenizer.model_max_length}")

# ── TOKENISE FUNCTION ─────────────────────────────────────────────────────────
def tokenise(batch):
    # ── PASS 1: encoder input ─────────────────────────────────────────────────
    # Add "summarize: " prefix to every input — this is how T5 knows the task
    inputs = [PREFIX + text for text in batch["dialogue"]]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False,      # DataCollatorForSeq2Seq pads per batch
    )

    # ── PASS 2: decoder labels ────────────────────────────────────────────────
    # Tokenise the target summaries separately
    # text_target tells the tokenizer these are decoder-side sequences
    labels = tokenizer(
        text_target=batch["summary"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )

    # Replace pad token IDs with -100 so loss ignores padding positions
    # DSA: list comprehension — O(T) per sequence where T = target length
    model_inputs["labels"] = [
        [(token if token != tokenizer.pad_token_id else -100)
         for token in label_seq]
        for label_seq in labels["input_ids"]
    ]

    return model_inputs

# ── TEST ON 3 SAMPLES ─────────────────────────────────────────────────────────
print("\n--- Two-pass tokenisation test on 3 samples ---")
sample_3    = dataset["train"].select(range(3))
tokenised_3 = sample_3.map(
    tokenise, batched=True,
    remove_columns=dataset["train"].column_names
)

for i in range(3):
    s     = tokenised_3[i]
    orig  = dataset["train"][i]

    # Decode input_ids back to text to confirm prefix was added
    decoded_input  = tokenizer.decode(s["input_ids"][:12],
                                       skip_special_tokens=False)
    # Decode labels — replace -100 with pad_id first
    label_ids      = [t if t != -100 else tokenizer.pad_token_id
                      for t in s["labels"]]
    decoded_labels = tokenizer.decode(label_ids, skip_special_tokens=True)

    print(f"\n  Sample {i+1}")
    print(f"  Original dialogue  : {orig['dialogue'][:60]}...")
    print(f"  Original summary   : {orig['summary']}")
    print(f"  Encoder input_ids  : len={len(s['input_ids'])}")
    print(f"  Decoded input start: '{decoded_input}'")
    print(f"  Decoder labels     : len={len(s['labels'])}")
    print(f"  Decoded labels     : '{decoded_labels}'")
    print(f"  Label -100 count   : {s['labels'].count(-100)}  (padding positions)")

# ── COLUMN CHECK ──────────────────────────────────────────────────────────────
print("\n--- Column check ---")
print(f"  Columns: {tokenised_3.column_names}")
assert "input_ids"      in tokenised_3.column_names
assert "attention_mask" in tokenised_3.column_names
assert "labels"         in tokenised_3.column_names
print("  ✓ input_ids, attention_mask, labels — all present")

# ── TOKENISE FULL DATASET ─────────────────────────────────────────────────────
print("\n--- Tokenising full dataset ---")
tokenised = dataset.map(
    tokenise,
    batched=True,
    batch_size=256,
    remove_columns=dataset["train"].column_names,
    desc="Tokenising",
)
print(f"  train      : {len(tokenised['train'])} samples")
print(f"  validation : {len(tokenised['validation'])} samples")
print(f"  test       : {len(tokenised['test'])} samples")

# ── LENGTH ANALYSIS — ENCODER SIDE ───────────────────────────────────────────
# DSA: sorted list for percentile lookup  |  O(n log n)
print("\n--- Encoder input length distribution ---")
enc_lengths  = sorted([len(x) for x in tokenised["train"]["input_ids"]])
n            = len(enc_lengths)
enc_truncated = sum(1 for l in enc_lengths if l == MAX_INPUT_LENGTH)

for p in [50, 75, 90, 95, 99, 100]:
    idx = min(int(n * p / 100), n - 1)
    print(f"  p{p:>3}: {enc_lengths[idx]:>4} tokens")
print(f"\n  Truncated at {MAX_INPUT_LENGTH}: {enc_truncated}/{n}  "
      f"({enc_truncated/n*100:.1f}%)")

# ── LENGTH ANALYSIS — DECODER SIDE ───────────────────────────────────────────
print("\n--- Decoder label length distribution ---")
dec_lengths   = sorted([len(x) for x in tokenised["train"]["labels"]])
dec_truncated = sum(1 for l in dec_lengths if l == MAX_TARGET_LENGTH)

for p in [50, 75, 90, 95, 99, 100]:
    idx = min(int(n * p / 100), n - 1)
    print(f"  p{p:>3}: {dec_lengths[idx]:>4} tokens")
print(f"\n  Truncated at {MAX_TARGET_LENGTH}: {dec_truncated}/{n}  "
      f"({dec_truncated/n*100:.1f}%)")

# ── SAVE ──────────────────────────────────────────────────────────────────────
print("\n--- Saving to data/processed/task3/ ---")
os.makedirs("data/processed/task3", exist_ok=True)
tokenised.save_to_disk("data/processed/task3")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 3 TOKENISER SUMMARY")
print("=" * 60)
print(f"  Model             : {MODEL_NAME}")
print(f"  Task prefix       : '{PREFIX}'")
print(f"  Max input length  : {MAX_INPUT_LENGTH}")
print(f"  Max target length : {MAX_TARGET_LENGTH}")
print(f"  Train samples     : {len(tokenised['train'])}")
print(f"  Val samples       : {len(tokenised['validation'])}")
print(f"  Test samples      : {len(tokenised['test'])}")
print(f"  Encoder truncated : {enc_truncated/n*100:.1f}%")
print(f"  Decoder truncated : {dec_truncated/n*100:.1f}%")
print(f"  Columns           : {tokenised['train'].column_names}")
print(f"  Saved to          : data/processed/task3/")
print("\n✓ Task 3 tokeniser complete. Ready for Colab training.")
print("  Next: python data/explore_task4.py")