# verify.py
import sys
print(f"Python: {sys.version}")

print("Checking torch...", end=" ")
import torch
print(f"✓  version={torch.__version__}  cuda={torch.cuda.is_available()}")

print("Checking transformers...", end=" ")
import transformers
print(f"✓  version={transformers.__version__}")

print("Checking datasets...", end=" ")
import datasets
print(f"✓  version={datasets.__version__}")

print("Checking peft...", end=" ")
import peft
print(f"✓  version={peft.__version__}")

print("Checking trl...", end=" ")
import trl
print(f"✓  version={trl.__version__}")

print("Checking fastapi...", end=" ")
import fastapi
print(f"✓  version={fastapi.__version__}")

print("Checking mlflow...", end=" ")
import mlflow
print(f"✓  version={mlflow.__version__}")

print("Checking groq...", end=" ")
import groq
print(f"✓")

print("Checking huggingface_hub...", end=" ")
from huggingface_hub import HfApi
api = HfApi()
print(f"✓")

print("\nChecking HF token...")
import os
from dotenv import load_dotenv
load_dotenv()
token = os.getenv("HF_TOKEN")
if token and token.startswith("hf_"):
    print("✓  HF_TOKEN loaded from .env")
else:
    print("✗  HF_TOKEN missing — check your .env file")

print("\nChecking Groq key...")
groq_key = os.getenv("GROQ_API_KEY")
if groq_key and groq_key.startswith("gsk_"):
    print("✓  GROQ_API_KEY loaded from .env")
else:
    print("✗  GROQ_API_KEY missing — check your .env file")

print("\nAll checks done.")
print("CUDA available:", torch.cuda.is_available())
print("(CUDA=False is fine — you train on Colab, not locally)")