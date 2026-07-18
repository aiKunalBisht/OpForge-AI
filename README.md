# OpForge-AI

> **Operational Intelligence Forge** — A production-grade, multi-task NLP platform that analyses e-commerce product reviews using five fine-tuned transformer models, each trained with a different fine-tuning technique.

---

## What is OpForge-AI?

Companies like Amazon, Flipkart, Meesho, and Myntra receive millions of product reviews every day but have no unified intelligence layer over them. A seller cannot tell at a glance which product features customers love or hate, whether a review is fake, or how to respond professionally at scale.

OpForge-AI solves all five problems in a single platform. You submit a review, and the system returns:

| Output       | What it means                                                       |
| ------------ | ------------------------------------------------------------------- |
| `sentiment`  | Overall positive / neutral / negative label with confidence score   |
| `aspects`    | Every product feature mentioned and its individual sentiment        |
| `summary`    | A concise one-sentence summary of the full review                   |
| `reply`      | A professional seller response ready to post                        |
| `fake_score` | Probability (0–1) that the review is machine-generated or deceptive |

The project is also a complete self-contained ML engineering curriculum. Every output comes from a different model trained with a different fine-tuning technique — so by the time the project is done, you have hands-on experience with the full fine-tuning landscape.

---

## The Five Tasks

| #   | Task                       | Model          | Fine-tuning technique    | What you learn                                                              |
| --- | -------------------------- | -------------- | ------------------------ | --------------------------------------------------------------------------- |
| 1   | Sentiment classification   | DistilBERT     | **Full fine-tuning**     | Classification head, CrossEntropy loss, Trainer API, all weights updated    |
| 2   | Aspect-based NER           | BERT-base      | **Token classification** | BIO tagging, subword alignment, `word_ids()`, seqeval metrics               |
| 3   | Review summarisation       | T5-small       | **Seq2Seq fine-tuning**  | Encoder-decoder, teacher forcing, ROUGE metrics, generation hyperparameters |
| 4   | Seller response generation | TinyLlama-1.1B | **LoRA (PEFT)**          | Low-rank adapter matrices, training 0.38% of params, adapter merge          |
| 5   | Fake review detection      | Phi-2 (2.7B)   | **QLoRA**                | 4-bit NF4 quantization, double quantization, paged AdamW, kbit training     |

---

## Tech Stack — Verified Versions

These are the exact versions confirmed working in this environment.

```
Python        3.14.2
PyTorch       2.13.0+cpu      (CPU locally, T4 GPU on Colab for training)
transformers  5.14.1          ← v5.x — some APIs differ from v4.x tutorials online
datasets      5.0.0           ← v5.x — same note
peft          0.19.1
trl           1.8.0
accelerate    latest
fastapi       0.139.2
uvicorn       latest
jinja2        latest
mlflow        3.14.0
dagshub       latest          (free hosted MLflow)
groq          latest          (for building Task 4 training dataset)
redis         latest          (local via Docker during dev, Upstash free on Spaces)
huggingface_hub latest
```

> **Note on transformers 5.x:** The high-level APIs (`AutoModel`, `pipeline`, `Trainer`, `AutoTokenizer`) are identical to 4.x. Internal class names and some config fields have changed. If you copy code from a blog post or YouTube tutorial and get an `AttributeError` or `ImportError`, the version difference is almost certainly the cause. Check the [HuggingFace v5 migration guide](https://huggingface.co/docs/transformers/migration).

> **Note on bitsandbytes (QLoRA):** This library is Linux-only. Do NOT install it on Windows locally. It is only used inside Google Colab (Linux) during Task 5 training. It is not needed on your local machine at all.

---

## Project Structure

```
OpForge-AI/
│
├── data/
│   ├── raw/                   # datasets downloaded from HuggingFace Hub
│   └── processed/             # tokenised, formatted, ready for training
│
├── training/                  # Colab notebooks — one per task
│   ├── task1_sentiment.py     # DistilBERT full fine-tune
│   ├── task2_aspect_ner.py    # BERT-base token classification
│   ├── task3_summarise.py     # T5-small seq2seq
│   ├── task4_lora.py          # TinyLlama + LoRA
│   └── task5_qlora.py         # Phi-2 + QLoRA
│
├── api/
│   ├── main.py                # FastAPI gateway — orchestrates all 5 tasks
│   ├── cache.py               # Redis async cache (LRU, O(1) hit)
│   ├── trie.py                # Keyword pre-screener (O(L) per word)
│   ├── scheduler.py           # Priority queue request scheduler (O(log n))
│   └── services/
│       ├── sentiment.py       # Task 1 inference
│       ├── aspect.py          # Task 2 inference
│       ├── summary.py         # Task 3 inference
│       ├── response.py        # Task 4 inference
│       └── fake.py            # Task 5 inference
│
├── templates/                 # Jinja2 HTML templates
│   └── index.html
│
├── static/                    # CSS + Alpine.js
│   └── style.css
│
├── scripts/
│   └── build_response_data.py # One-time: use Groq to generate Task 4 training pairs
│
├── models/                    # NOT committed to Git
│   └── .gitkeep               # Kept empty — models live on HuggingFace Hub
│
├── Dockerfile                 # Used for both HF Spaces and GCP Cloud Run
├── requirements.txt
├── .env                       # Secret keys — NEVER committed
├── .gitignore
├── verify.py                  # Environment health check
└── README.md                  # This file
```

---

## DSA Layer — Built Into the Gateway

The API gateway is not just a dumb router. Three data structure patterns make it efficient:

```
Request arrives
      │
      ▼
┌─────────────────────────────────────────┐
│  Trie — keyword pre-screen              │
│  O(L) per word                          │
│  Flags spam/abuse before any model runs │
└─────────────────────┬───────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────┐
│  Redis cache — O(1) lookup              │
│  SHA-256(review_text) → cached result   │
│  Identical review? Return instantly     │
│  No model called. Zero cost.            │
└─────────────────────┬───────────────────┘
                      │
              (cache miss only)
                      │
                      ▼
┌─────────────────────────────────────────┐
│  Priority queue — O(log n)              │
│  Priority 0 = urgent (enterprise)       │
│  Priority 1 = normal                    │
│  Priority 2 = batch / low              │
└─────────────────────┬───────────────────┘
                      │
                      ▼
         asyncio.gather() → 5 models run in parallel
         results merged → JSON response
```

---

## Phase Roadmap

Track your progress here. Check off each item as you complete it.

### Phase 0 — Environment Setup

- [x] Python 3.14.2 installed
- [x] Virtual environment (.venv) created and activated
- [x] All packages installed and verified (verify.py passes)
- [x] HuggingFace account created
- [x] GitHub account — repo `OpForge-AI` created and connected
- [x] Groq account — API key in .env
- [ ] DagsHub account — connect to `OpForge-AI` repo
- [ ] README.md added to GitHub repo

### Phase 1 — Data Exploration (local, CPU only)

- [ ] Task 1 dataset loaded and explored (`mteb/amazon_reviews_multi`)
- [ ] Task 2 dataset loaded and explored (`sem_eval_2014_task_4`)
- [ ] Task 3 dataset loaded and explored (Amazon review titles)
- [ ] Task 4 dataset built (500 reviews → Groq generates responses → saved as JSONL)
- [ ] Task 5 dataset loaded and explored (Deceptive Opinion Spam)
- [ ] All tokenisation functions written and tested on 10 samples locally
- [ ] `data/raw/` and `data/processed/` populated

### Phase 2 — Training (Google Colab, T4 GPU, free)

- [ ] Task 1: DistilBERT sentiment — trained, metrics logged to DagsHub, model pushed to HF Hub
- [ ] Task 2: BERT-base NER — trained, metrics logged, model pushed
- [ ] Task 3: T5-small summarisation — trained, ROUGE logged, model pushed
- [ ] Task 4: TinyLlama + LoRA — trained (may take 2-3 sessions), adapter merged, pushed
- [ ] Task 5: Phi-2 + QLoRA — trained (2-3 sessions), adapter pushed
- [ ] All 5 models visible in your HuggingFace Hub profile (private repos)

### Phase 3 — Application Build (local)

- [ ] FastAPI gateway (`api/main.py`) written
- [ ] Trie keyword screener written
- [ ] Priority queue scheduler written
- [ ] Redis cache written (async)
- [ ] All 5 inference services written
- [ ] Frontend (`templates/index.html`) written
- [ ] Local Redis running via Docker
- [ ] Full app tested on `localhost:8000` with real reviews
- [ ] All 5 model outputs confirmed working

### Phase 4 — Demo Deployment (HuggingFace Spaces, free)

- [ ] `Dockerfile` written and tested locally
- [ ] Upstash Redis account created (free tier)
- [ ] HuggingFace Space created (`OpForge-AI`)
- [ ] Secrets added to Spaces (HF_TOKEN, GROQ_API_KEY, REDIS_URL)
- [ ] App live at `huggingface.co/spaces/YourUsername/OpForge-AI`
- [ ] All 5 tasks working on the live URL
- [ ] Portfolio demo link ready for interviews

### Phase 5 — Production (GCP Cloud Run)

- [ ] GCP account created (90-day free trial)
- [ ] Docker image pushed to GCP Artifact Registry
- [ ] Cloud Memorystore Redis instance created
- [ ] App deployed on Cloud Run
- [ ] Production URL working
- [ ] Auto-scaling confirmed (scales to zero on no traffic)

---

## Datasets Used

| Task          | Dataset                             | Source          | Size                                  |
| ------------- | ----------------------------------- | --------------- | ------------------------------------- |
| 1 Sentiment   | `mteb/amazon_reviews_multi`         | HuggingFace Hub | ~210k reviews, 6 languages (use `en`) |
| 2 Aspect NER  | `sem_eval_2014_task_4`              | HuggingFace Hub | ~3.5k sentences, restaurant + laptop  |
| 3 Summary     | Amazon review titles                | HuggingFace Hub | First 50k from Electronics category   |
| 4 Response    | Custom JSONL built with Groq        | Local           | 500 (review → reply) pairs            |
| 5 Fake detect | Deceptive Opinion Spam (Ott et al.) | Direct download | 1600 reviews (800 genuine, 800 fake)  |

---

## Training Environment

All training runs in **Google Colab (free tier)**:

- GPU: NVIDIA T4 (16GB VRAM)
- No weekly hour cap (unlike Kaggle's 30hr/week limit)
- Sessions up to 12 hours per run
- Checkpoints saved to Google Drive every 200 steps
- Training resumes from checkpoint on next session
- All runs tracked on DagsHub MLflow

**Why not Kaggle?** At 3–4 hours of daily work, Kaggle's 30-hour weekly cap runs out in 8 days. Colab has no weekly cap.

---

## Deployment Architecture

```
                    ┌─────────────────────────────┐
  Training          │  Google Colab (T4 GPU)       │
                    │  DagsHub MLflow (tracking)    │
                    └──────────────┬──────────────┘
                                   │ push weights
                                   ▼
                    ┌─────────────────────────────┐
  Model Storage     │  HuggingFace Hub (private)   │
                    │  5 fine-tuned models          │
                    └──────────────┬──────────────┘
                                   │ load at startup
                                   ▼
                    ┌─────────────────────────────┐
  Application       │  FastAPI + Jinja2 + Alpine   │
                    │  Trie + Priority Q + Redis   │
                    └──────────────┬──────────────┘
                                   │
               ┌───────────────────┴──────────────────┐
               ▼                                       ▼
  Phase 4      HuggingFace Spaces          Phase 5    GCP Cloud Run
  (demo)       + Upstash Redis (free)      (prod)     + Cloud Memorystore
```

---

## What Comes Next (Phase 1)

The next step is **data exploration on your local machine with no GPU**.

You will:

1. Load each dataset using `load_dataset()` from HuggingFace
2. Print sample rows to understand the structure
3. Check label distributions
4. Write the tokenisation function for each task
5. Test each tokeniser on 10 samples and confirm the output shapes

No model is loaded. No GPU is used. This phase runs entirely on your CPU. It takes approximately one working day.

The goal: when you open Google Colab for the first time to train, your code is already written and debugged. You are not discovering data problems while your GPU session is burning.

**Start here:**

```python
# data/explore.py  — run this locally
from datasets import load_dataset

# Task 1 — look at this first
dataset = load_dataset("mteb/amazon_reviews_multi", "en", trust_remote_code=True)
print(dataset)
print(dataset["train"][0])
print(dataset["train"].features)
```

---

## Interview Claims This Project Enables

Once all five phases are complete, every one of these is backed by a specific file, line number, and MLflow run in your repo:

- "I full-fine-tuned DistilBERT for 3-class sentiment and achieved X% weighted F1."
- "I implemented token classification fine-tuning with subword-to-word label alignment using `word_ids()` to prevent label leakage on continuation tokens."
- "I fine-tuned T5-small for abstractive summarisation using seq2seq training with teacher forcing and evaluated with ROUGE-L."
- "I used LoRA on TinyLlama-1.1B, training only 0.38% of parameters — 4.2M out of 1.1B — using rank-16 adapters on Q, K, V, and O projection matrices."
- "I applied QLoRA on Phi-2 (2.7B) with 4-bit NF4 quantization and double quantization, enabling 2.7B model training on a single free T4 GPU in Google Colab."
- "The API gateway uses a Trie for O(L) keyword screening, a min-heap priority queue for request ordering, and a Redis hash map for O(1) result caching."
- "All five training runs are tracked in MLflow on DagsHub with hyperparameters, metrics, and model artefacts logged per run."
- "The application is containerised with Docker and deployed on HuggingFace Spaces (demo) and GCP Cloud Run (production), with the identical Docker image used in both environments."

---

_OpForge-AI — Built from zero. Fine-tuned end to end._
