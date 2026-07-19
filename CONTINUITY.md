# OpForge-AI — Project Continuity Document

> Paste this file into any LLM (Claude, ChatGPT, Gemini) and it will know exactly
> what OpForge-AI is, what has been built, where work stopped, and what to do next.
> Update the CURRENT STATE section every time you finish a session.

---

## CURRENT STATE

```
Phase     : Phase 1 — Data Exploration
Step      : Task 1 dataset explorer updated, waiting for output
File      : data/explore_task1.py  →  run it, paste output
Blocked   : No blockers
Next      : After Task 1 output confirmed → write explore_task2.py
Last commit: "chore: add task1 dataset explorer"
```

---

## IMMEDIATE NEXT ACTION

```
1. Run:   python data/explore_task1.py
2. Paste the full terminal output to the LLM
3. LLM verifies columns, label distribution, class balance
4. Write tokeniser for Task 1 (DistilBERT)
5. Then write: data/explore_task2.py  (Aspect NER)
6. Then write: data/explore_task3.py  (Summarisation)
7. Then write: data/explore_task4.py  (build Groq response pairs)
8. Then write: data/explore_task5.py  (Fake review detection)
9. After all 5 datasets explored and tokenisers written → Google Colab training
```

---

## PROJECT IDENTITY

```
Project name  : OpForge-AI
Full name     : Operational Intelligence Forge
Owner         : Kunal Bisht
GitHub        : github.com/aiKunalBisht/OpForge-AI
HuggingFace   : huggingface.co/KunalTheBeast
DagsHub       : dagshub.com/kunalbisht909/OpForge-AI
Local path    : C:\All Projects\OpForge-AI
```

---

## WHAT OPFORGE-AI DOES

A user submits a product review. The system returns:

| Field        | Description                                               |
| ------------ | --------------------------------------------------------- |
| `sentiment`  | positive / neutral / negative + confidence score          |
| `aspects`    | each product feature mentioned + its individual sentiment |
| `summary`    | one-sentence summary of the full review                   |
| `reply`      | professional seller response ready to post                |
| `fake_score` | probability (0–1) that the review is fake                 |

---

## THE FIVE TASKS

| #   | Task                  | Model          | Fine-tuning method | Status        |
| --- | --------------------- | -------------- | ------------------ | ------------- |
| 1   | Sentiment classif.    | DistilBERT     | Full fine-tuning   | Dataset stage |
| 2   | Aspect NER            | BERT-base      | Token classif.     | Not started   |
| 3   | Review summarisation  | T5-small       | Seq2Seq            | Not started   |
| 4   | Response generation   | TinyLlama-1.1B | LoRA (PEFT)        | Not started   |
| 5   | Fake review detection | Phi-2 (2.7B)   | QLoRA              | Not started   |

---

## DATASETS

| Task | Dataset                             | Source          | Load command                                          |
| ---- | ----------------------------------- | --------------- | ----------------------------------------------------- |
| 1    | cardiffnlp/tweet_eval (sentiment)   | HuggingFace Hub | `load_dataset("cardiffnlp/tweet_eval", "sentiment")`  |
| 2    | sem_eval_2014_task_4                | HuggingFace Hub | `load_dataset("sem_eval_2014_task_4", "restaurants")` |
| 3    | Amazon review titles                | HuggingFace Hub | TBD after explore_task3.py                            |
| 4    | Custom JSONL (Groq-generated)       | Built locally   | 500 reviews → Groq API → (review, reply) pairs        |
| 5    | Deceptive Opinion Spam (Ott et al.) | Direct download | myleott.com/op_spam.html → 800 genuine + 800 fake     |

---

## ARCHITECTURE OVERVIEW

```
TRAINING PIPELINE (runs once per task on Google Colab)
  Google Colab (free T4 GPU, no weekly cap)
      → DagsHub MLflow (experiment tracking, free hosted)
      → HuggingFace Hub (stores fine-tuned model weights, private)

SERVING PIPELINE (runs on every user request)
  User submits review
      → FastAPI Gateway
          → Trie        (keyword screen, O(L) per word)
          → Redis cache (O(1), skip all 5 models if cached)
          → Priority queue (O(log n), urgent reviews first)
          → asyncio.gather() → all 5 tasks run in PARALLEL
      → Results merged into one JSON response

DEPLOYMENT
  Phase 4: HuggingFace Spaces (demo, free, Upstash Redis)
  Phase 5: GCP Cloud Run (production, same Docker image, Cloud Memorystore Redis)
```

---

## DSA COMPONENTS IN THE GATEWAY

| Component      | Data structure    | Algorithm             | Big-O    | Purpose                      |
| -------------- | ----------------- | --------------------- | -------- | ---------------------------- |
| Keyword screen | Trie              | Char insert + search  | O(L)     | Flag spam before any model   |
| Request order  | Min-heap (heapq)  | heappush / heappop    | O(log n) | Urgent reviews first         |
| Result cache   | Redis hash map    | SHA-256 + hash lookup | O(1)     | Skip models for seen reviews |
| Loss tracking  | Deque (maxlen=50) | Sliding window avg    | O(1)     | Smooth training monitoring   |

---

## ENVIRONMENT — VERIFIED VERSIONS

```
OS            : Windows (MINGW64)
Python        : 3.14.2
Shell path    : C:\All Projects\OpForge-AI
venv          : .venv  ← ALWAYS activate before working: source .venv/Scripts/activate

Verified packages:
  torch             2.13.0+cpu
  transformers      5.14.1       ← v5.x — APIs differ slightly from 4.x tutorials
  datasets          5.0.0        ← v5.x — breaking changes (see notes below)
  peft              0.19.1
  trl               1.8.0
  fastapi           0.139.2
  mlflow            3.14.0
  dagshub           installed and connected
  groq              installed
  redis             installed
  huggingface_hub   installed
  python-dotenv     installed
```

---

## ACCOUNTS AND TOKENS

```
HuggingFace   : account exists  |  HF_TOKEN in .env (starts with hf_)
GitHub        : aiKunalBisht    |  repo OpForge-AI connected
DagsHub       : kunalbisht909   |  DAGSHUB_TOKEN in .env
                                   connection confirmed — test run visible at dagshub.com
Groq          : account exists  |  GROQ_API_KEY in .env (starts with gsk_)

.env file contains:
  HF_TOKEN=hf_...
  GROQ_API_KEY=gsk_...
  DAGSHUB_TOKEN=...
  DAGSHUB_USERNAME=kunalbisht909
  HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

---

## IMPORTANT TECHNICAL NOTES

```
ALWAYS activate venv first:
  source .venv/Scripts/activate
  Without this, no packages will import. The (.venv) prefix confirms it is active.

datasets 5.0.0 — two breaking changes discovered:
  1. Loading scripts no longer supported.
     mteb/amazon_reviews_multi uses a .py loading script → fails.
     Fix: use datasets that are in Parquet format only.

  2. Dataset names must be in namespace/name format.
     Single-word names like "yelp_review_full" fail with HfUriError.
     Fix: always use "organisation/dataset-name" format.
     Example: "cardiffnlp/tweet_eval" not "tweet_eval"

  3. Always load .env and set token before any HuggingFace call:
       from dotenv import load_dotenv
       load_dotenv()
       os.environ["HUGGING_FACE_HUB_TOKEN"] = os.getenv("HF_TOKEN", "")

transformers 5.x vs 4.x:
  Core APIs identical: AutoModel, pipeline, Trainer, AutoTokenizer.
  Internal class names and some config fields changed.
  If tutorial code breaks → suspect 5.x API change first.

bitsandbytes (QLoRA — Task 5):
  Windows-only restriction — DO NOT install locally.
  Install ONLY inside Google Colab before Task 5 training.
  Colab is Linux — it works there.

Colab session management:
  Sessions disconnect after ~12 hours or 90 min idle.
  All training scripts save checkpoint every 200 steps to Google Drive.
  Resume: trainer.train(resume_from_checkpoint="/content/drive/MyDrive/OpForge-AI/...")

DagsHub connection (paste into every Colab notebook):
  import os, dagshub, mlflow
  os.environ["DAGSHUB_USER_TOKEN"] = "your_dagshub_token"
  dagshub.init(repo_owner="kunalbisht909", repo_name="OpForge-AI", mlflow=True)

WHY Colab not Kaggle:
  Kaggle = 30 GPU hours/week. At 3-4 hrs/day → runs out in 8 days.
  Colab = no weekly cap. Only 12-hour session limit. Handle with checkpoints.

WHY HF Spaces before GCP:
  Spaces proves the project works publicly for free.
  GCP teaches production infra after the demo is live.
  Docker image is IDENTICAL between Spaces and GCP.
```

---

## FILE STRUCTURE (current state)

```
OpForge-AI/
│
├── .venv/                         ✓ virtual environment
├── .env                           ✓ all tokens loaded and verified
├── .gitignore                     ✓ excludes .env, models/, __pycache__
│
├── verify.py                      ✓ all green
├── README.md                      ✓ committed to GitHub
├── CONTINUITY.md                  ✓ this file — update every session
├── requirements.txt               ✓ pip freeze committed
│
├── data/
│   ├── explore_task1.py           ✓ written — waiting to run and see output
│   ├── explore_task2.py           ✗ not created yet
│   ├── explore_task3.py           ✗ not created yet
│   ├── explore_task4.py           ✗ not created yet
│   ├── explore_task5.py           ✗ not created yet
│   ├── raw/                       ✗ empty
│   └── processed/                 ✗ empty
│
├── training/                      ✗ all empty (Colab notebooks written later)
│   ├── task1_sentiment.py
│   ├── task2_aspect_ner.py
│   ├── task3_summarise.py
│   ├── task4_lora.py
│   └── task5_qlora.py
│
├── api/
│   ├── main.py                    ✗ not created yet
│   ├── cache.py                   ✗ not created yet
│   ├── trie.py                    ✗ not created yet
│   ├── scheduler.py               ✗ not created yet
│   └── services/
│       ├── sentiment.py           ✗ not created yet
│       ├── aspect.py              ✗ not created yet
│       ├── summary.py             ✗ not created yet
│       ├── response.py            ✗ not created yet
│       └── fake.py                ✗ not created yet
│
├── templates/
│   └── index.html                 ✗ not created yet
├── static/
│   └── style.css                  ✗ not created yet
├── scripts/
│   └── build_response_data.py     ✗ not created yet
├── models/
│   └── .gitkeep                   ✗ always empty locally — models on HF Hub
└── Dockerfile                     ✗ not created yet (Phase 4)
```

---

## PHASE ROADMAP

### Phase 0 — Environment Setup ✅ COMPLETE

```
[✓] Python 3.14.2 + .venv
[✓] All packages installed and verified (verify.py all green)
[✓] HuggingFace account + HF_TOKEN
[✓] GitHub repo OpForge-AI created and connected
[✓] Groq account + GROQ_API_KEY
[✓] DagsHub account (kunalbisht909) + token + test run confirmed live
[✓] README.md + CONTINUITY.md committed to GitHub
```

### Phase 1 — Data Exploration (local, CPU only) ⏳ IN PROGRESS

```
[ ] Task 1: run explore_task1.py → verify output → write tokeniser
[ ] Task 2: write + run explore_task2.py → write tokeniser
[ ] Task 3: write + run explore_task3.py → write tokeniser
[ ] Task 4: write + run explore_task4.py → build Groq JSONL dataset
[ ] Task 5: write + run explore_task5.py → write tokeniser
[ ] All tokenisers tested on 10 samples on CPU
[ ] data/processed/ populated
[ ] commit: "feat: phase 1 complete — all 5 datasets explored and tokenised"
```

### Phase 2 — Training (Google Colab, free T4) ✗ NOT STARTED

```
One-time Colab setup:
[ ] Runtime → T4 GPU
[ ] Mount Google Drive
[ ] Create /content/drive/MyDrive/OpForge-AI/ folder

Per task:
[ ] Task 1: DistilBERT full fine-tune (~2 hrs) → push to HF Hub
[ ] Task 2: BERT-base NER (~3 hrs)             → push to HF Hub
[ ] Task 3: T5-small seq2seq (~4 hrs)           → push to HF Hub
[ ] Task 4: TinyLlama + LoRA (~6 hrs)           → merge adapter → push
[ ] Task 5: Phi-2 + QLoRA (~8 hrs)              → push adapter

[ ] commit: "feat: phase 2 complete — all 5 models on HF Hub"
```

### Phase 3 — Application Build (local) ✗ NOT STARTED

```
[ ] api/trie.py, api/cache.py, api/scheduler.py
[ ] api/services/ — all 5 inference files
[ ] api/main.py — FastAPI gateway
[ ] templates/index.html + static/style.css
[ ] Local Redis: docker run -d -p 6379:6379 redis:7-alpine
[ ] Full app tested on localhost:8000
[ ] commit: "feat: phase 3 complete — app working on localhost"
```

### Phase 4 — Demo (HuggingFace Spaces) ✗ NOT STARTED

```
[ ] Dockerfile written and tested
[ ] Upstash Redis free account created
[ ] HF Space created and secrets added
[ ] App live at huggingface.co/spaces/KunalTheBeast/OpForge-AI
[ ] commit: "feat: phase 4 complete — live on HuggingFace Spaces"
```

### Phase 5 — Production (GCP Cloud Run) ✗ NOT STARTED

```
[ ] GCP account + 90-day free trial
[ ] Docker image in Artifact Registry
[ ] Cloud Memorystore Redis
[ ] App live on Cloud Run URL
[ ] commit: "feat: phase 5 complete — production on GCP"
```

---

## FOR THE LLM READING THIS

```
User      : Kunal Bisht — AI/ML engineer, building OpForge-AI from scratch
            to learn the full fine-tuning landscape while making a real portfolio project.

Style     : Explain WHY before HOW. One task at a time. Never skip ahead.
            DSA-first: always state data structure + algorithm + Big-O before code.
            User uses voice dictation — interpret outputs charitably.
            Tasks 4 (LoRA) and 5 (QLoRA) are brand new — explain maths first.

Resume    : Look at CURRENT STATE and IMMEDIATE NEXT ACTION at the top.
            That is exactly where to pick up.

Other project: TranscriptAI — multilingual meeting intelligence platform.
               OpForge-AI is separate — the ML fine-tuning learning project.
```

---

## HOW TO UPDATE THIS FILE

```
At the end of every session:
1. Update CURRENT STATE block (phase, step, next action, last commit)
2. Update FILE STRUCTURE (mark new files ✓)
3. Check off completed items in PHASE ROADMAP

Then run:
  git add CONTINUITY.md
  git commit -m "docs: update continuity — [what you finished today]"
  git push
```

---

_Last updated: Phase 1 in progress — Task 1 explorer written, awaiting output_
