# data/explore_task5.py
import os, json, time
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

from datasets import load_dataset
from groq import Groq
from collections import Counter

print("=" * 60)
print("TASK 5 — Fake Review Detection Dataset Builder")
print("Model  : Phi-2 (2.7B) + QLoRA")
print("Method : Build genuine + fake pairs using Groq")
print("=" * 60)

print("""
WHAT IS QLoRA — READ BEFORE THE DATA BUILDS:

You already know LoRA from Task 4:
  Train small matrices A and B instead of full weight W
  ΔW = B × A  |  only 0.38% of params get gradients

QLoRA adds QUANTIZATION on top:
  Normal Phi-2 weights : 2.7B × 4 bytes = 10.8 GB
  4-bit NF4 quantized  : 2.7B × 0.5 bytes = 1.35 GB
  LoRA adapters        : ~50 MB (bfloat16)
  Total on GPU         : ~1.4 GB out of 16 GB on free T4

NF4 works because neural network weights follow a normal
bell curve — NF4 places more quantization levels near zero
where most weights cluster. Better accuracy than INT4.

DO NOT install bitsandbytes on Windows locally.
Only install it inside Google Colab before Task 5 training.
""")

# ── STEP 1: LOAD REAL REVIEWS (label = 0) ─────────────────────────────────────
print("Loading real reviews from Task 1 dataset...")
source  = load_dataset("cardiffnlp/tweet_eval", "sentiment")

# Use validation split — not used in Task 1 or Task 4 training
# DSA: list slice — O(n)
real_reviews = [
    {"text": s["text"], "label": 0}
    for s in source["validation"].select(range(400))
]
print(f"Real reviews loaded : {len(real_reviews)}")

# ── STEP 2: GENERATE FAKE REVIEWS (label = 1) ─────────────────────────────────
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

FAKE_SYSTEM_PROMPT = """You are generating fake product reviews for a research dataset.
Write ONE fake review that sounds like a real customer review but is actually spam or deceptive.
Characteristics of fake reviews:
- Overly generic praise or criticism with no specific details
- Exaggerated language ("absolutely perfect", "completely terrible")
- No mention of specific product features
- Sometimes irrelevant content
- Short and vague
Output the fake review text only — no labels, no explanation."""

OUTPUT_PATH = "data/processed/task5_fake_reviews.jsonl"
os.makedirs("data/processed", exist_ok=True)

# Resume support
# DSA: set — O(1) lookup for deduplication
already_done = set()
if os.path.exists(OUTPUT_PATH):
    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            already_done.add(obj["text"])
    print(f"Resuming — {len(already_done)} records already saved")

# Count how many genuine and fake already in file
genuine_done = sum(1 for t in already_done
                   if any(r["text"] == t for r in real_reviews))
fake_done    = len(already_done) - genuine_done

print(f"Target: 400 genuine + 400 fake = 800 total")
print(f"Done  : {len(already_done)} so far\n")

with open(OUTPUT_PATH, "a", encoding="utf-8") as f:

    # Write genuine reviews not yet saved
    for r in real_reviews:
        if r["text"] not in already_done:
            f.write(json.dumps(
                {"text": r["text"], "label": 0, "type": "genuine"},
                ensure_ascii=False
            ) + "\n")
            f.flush()
            already_done.add(r["text"])

    print(f"Genuine reviews written. Now generating 400 fake reviews...")
    print(f"Rate limit: 1 second between calls\n")

    fake_count = fake_done
    topics = [
        "phone", "laptop", "headphones", "shoes", "jacket",
        "coffee maker", "book", "camera", "watch", "backpack"
    ]

    while fake_count < 400:
        topic = topics[fake_count % len(topics)]
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": FAKE_SYSTEM_PROMPT},
                    {"role": "user",   "content":
                     f"Generate a fake deceptive review about: {topic}"}
                ],
                max_tokens=80,
                temperature=0.9,   # higher temp = more variety in fake reviews
            )
            fake_text = response.choices[0].message.content.strip()

            if fake_text not in already_done:
                record = {"text": fake_text, "label": 1, "type": "fake"}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                already_done.add(fake_text)
                fake_count += 1

                if fake_count % 40 == 0:
                    print(f"  [{fake_count}/400] {fake_text[:60]}...")

            time.sleep(1.0)

        except Exception as e:
            print(f"  Error: {str(e)[:60]}")
            time.sleep(2.0)

# ── STEP 3: VERIFY ────────────────────────────────────────────────────────────
print("\n--- Dataset verification ---")
records = []
with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

# DSA: Counter hash map — O(n)
dist = Counter(r["label"] for r in records)
print(f"  Total records : {len(records)}")
print(f"  Genuine (0)   : {dist[0]}")
print(f"  Fake    (1)   : {dist[1]}")
print(f"  Balance       : {dist[0]/len(records)*100:.1f}% / "
      f"{dist[1]/len(records)*100:.1f}%")

print("\n--- Sample genuine ---")
genuine = next(r for r in records if r["label"] == 0)
print(f"  {genuine['text'][:100]}")

print("\n--- Sample fake ---")
fake = next(r for r in records if r["label"] == 1)
print(f"  {fake['text'][:100]}")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 5 DATASET SUMMARY")
print("=" * 60)
print(f"  Total pairs : {len(records)}")
print(f"  Genuine     : {dist[0]}  (label 0)")
print(f"  Fake        : {dist[1]}  (label 1)")
print(f"  Format      : JSONL")
print(f"  Location    : {OUTPUT_PATH}")
print(f"  Used for    : Phi-2 QLoRA binary classification on Colab")
print("\n✓ Task 5 dataset complete.")
print("  Next: python data/tokenise_task5.py")