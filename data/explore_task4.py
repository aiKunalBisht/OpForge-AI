# data/explore_task4.py
# Task 4: Response Generation — dataset builder
# Model  : TinyLlama-1.1B + LoRA
# Method : Build (review → reply) pairs using Groq API
#          Then fine-tune TinyLlama on those pairs
#
# This file does two things:
#   1. Explains LoRA concept before any code runs
#   2. Builds the training dataset (500 pairs) using Groq

import os
import json
import time
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset
from groq import Groq

print("=" * 60)
print("TASK 4 — Response Generation Dataset Builder")
print("Model  : TinyLlama-1.1B + LoRA")
print("Method : Build JSONL via Groq, then fine-tune")
print("=" * 60)

print("""
WHAT IS LoRA — READ BEFORE THE DATASET BUILDS:

Normal fine-tuning updates ALL weights in the model.
TinyLlama has 1.1 billion parameters.
Updating all of them needs enormous GPU memory and time.

LoRA (Low-Rank Adaptation) solves this with one idea:
Instead of updating a weight matrix W directly,
learn two small matrices A and B such that:

  ΔW = B × A

where:
  W has shape (d × d)     e.g. (2048 × 2048) = 4,194,304 numbers
  B has shape (d × r)     e.g. (2048 × 16)   =    32,768 numbers
  A has shape (r × d)     e.g. (16 × 2048)   =    32,768 numbers
  r = rank (hyperparameter, typically 8–64)

Parameters trained with LoRA : 32,768 + 32,768 = 65,536
Parameters in original W     : 4,194,304
Reduction                    : 64× fewer parameters per layer

During training:
  W stays completely frozen — no gradients flow through it
  Only A and B receive gradients and get updated

After training (merge step):
  W_final = W_frozen + (alpha/r) × B × A
  alpha is a scaling hyperparameter
  After merging, inference cost is IDENTICAL to the base model
  No extra latency. No extra memory at runtime.

In TinyLlama we apply LoRA to:
  q_proj  (query projection)
  k_proj  (key projection)
  v_proj  (value projection)
  o_proj  (output projection)
  — these are the attention layers inside each transformer block

Total trainable params: ~4.2M out of 1.1B = 0.38%
You train 0.38% of the model and get near full fine-tune quality.
""")

# ── STEP 1: LOAD SOURCE REVIEWS ────────────────────────────────────────────────
print("Loading source reviews (cardiffnlp/tweet_eval sentiment)...")
print("We use 500 reviews from the test split to build training pairs.")
print("These reviews were NOT used in Task 1 training — no data leakage.\n")

source = load_dataset("cardiffnlp/tweet_eval", "sentiment")
reviews = source["test"].select(range(500))

label_names = ["negative", "neutral", "positive"]
print(f"Reviews loaded: {len(reviews)}")
print(f"Columns       : {reviews.column_names}")
print(f"Label spread  :")

from collections import Counter
dist = Counter([r["label"] for r in reviews])
for lbl, cnt in sorted(dist.items()):
    print(f"  {label_names[lbl]:10}: {cnt}")

# ── STEP 2: GROQ API SETUP ────────────────────────────────────────────────────
print("\n--- Groq API connection ---")
groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    print("✗ GROQ_API_KEY not found in .env — cannot build dataset")
    exit()

client = Groq(api_key=groq_key)
print("✓ Groq client initialised")

SYSTEM_PROMPT = """You are a professional e-commerce seller assistant.
Your job is to write a polite, empathetic, and helpful reply to customer reviews.
Rules:
- Keep the reply under 60 words
- Never be defensive
- Always thank the customer
- For negative reviews: apologise and offer a resolution
- For neutral reviews: acknowledge and invite further feedback
- For positive reviews: express gratitude warmly
- Output the reply text only — no labels, no preamble"""

def generate_reply(review_text: str, sentiment_label: int) -> str:
    sentiment = label_names[sentiment_label]
    response  = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content":
             f"Sentiment: {sentiment}\nReview: {review_text}"}
        ],
        max_tokens=120,
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()

# ── STEP 3: BUILD DATASET ─────────────────────────────────────────────────────
OUTPUT_PATH = "data/processed/task4_responses.jsonl"
os.makedirs("data/processed", exist_ok=True)

# Resume support — skip already-processed reviews
# DSA: set for O(1) deduplication lookup
already_done = set()
if os.path.exists(OUTPUT_PATH):
    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            already_done.add(obj["review"])
    print(f"\nResuming — {len(already_done)} reviews already processed")
else:
    print(f"\nStarting fresh — building {OUTPUT_PATH}")

print(f"Target: 500 pairs  |  Remaining: {500 - len(already_done)}")
print("Rate limit: 1 second between calls (Groq free: 60 req/min)\n")

success = len(already_done)
failed  = 0

with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
    for i, sample in enumerate(reviews):
        review_text = sample["text"]
        label       = sample["label"]

        # Skip already processed
        if review_text in already_done:
            continue

        try:
            reply = generate_reply(review_text, label)

            record = {
                "review":    review_text,
                "sentiment": label_names[label],
                "reply":     reply,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()   # write immediately — safe if script is interrupted

            success += 1
            already_done.add(review_text)

            if success % 10 == 0:
                print(f"  [{success}/500] Sample reply: {reply[:60]}...")

            time.sleep(1.0)   # 1 second gap — stays within 60 req/min

        except Exception as e:
            print(f"  ✗ Sample {i} failed: {str(e)[:60]}")
            failed += 1
            time.sleep(2.0)   # longer wait after error

print(f"\n--- Build complete ---")
print(f"  Successful : {success}")
print(f"  Failed     : {failed}")
print(f"  Saved to   : {OUTPUT_PATH}")

# ── STEP 4: VERIFY OUTPUT ─────────────────────────────────────────────────────
print("\n--- First 3 pairs in dataset ---")
with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
    lines = f.readlines()

for i, line in enumerate(lines[:3]):
    obj = json.loads(line)
    print(f"\n  Pair {i+1}")
    print(f"  Sentiment : {obj['sentiment']}")
    print(f"  Review    : {obj['review'][:80]}...")
    print(f"  Reply     : {obj['reply']}")

print(f"\n  Total pairs in file: {len(lines)}")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 4 DATASET SUMMARY")
print("=" * 60)
print(f"  Source      : cardiffnlp/tweet_eval test split")
print(f"  Pairs built : {len(lines)}")
print(f"  Format      : JSONL  (one JSON object per line)")
print(f"  Fields      : review, sentiment, reply")
print(f"  Location    : {OUTPUT_PATH}")
print(f"  Used for    : TinyLlama-1.1B LoRA fine-tuning on Colab")
print("\n✓ Task 4 dataset complete.")
print("  Next: python data/explore_task5.py")