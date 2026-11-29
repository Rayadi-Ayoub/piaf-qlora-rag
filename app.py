"""
API + interface web de l'assistant QA français (Qwen2.5-1.5B + QLoRA + RAG).

Lancement (depuis le dossier projetML) :
    uvicorn app:app --port 8000

Puis ouvrir :
    http://localhost:8000          -> interface web
    http://localhost:8000/docs     -> documentation interactive de l'API
    POST http://localhost:8000/ask -> {"question": "...", "k": 3}

Le dossier "export" (dézippé depuis Kaggle) doit être à côté de ce fichier.
"""
import os
# Évite les plantages (segfault) sur macOS dus aux conflits OpenMP entre bibliothèques
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faulthandler
faulthandler.enable()
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_DIR = Path(__file__).parent
EXPORT_DIR = Path(os.environ.get("EXPORT_DIR", BASE_DIR / "export"))

# ---------- Chargement (une seule fois, au démarrage) ----------
cfg = json.loads((EXPORT_DIR / "config.json").read_text(encoding="utf-8"))
chunks = json.loads((EXPORT_DIR / "chunks.json").read_text(encoding="utf-8"))
emb_matrix = np.load(EXPORT_DIR / "embeddings.npy")   # (n_segments, dim), vecteurs normalisés

if torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
elif torch.backends.mps.is_available():          # Mac Apple Silicon (M1/M2/M3…)
    device, dtype = "mps", torch.float16
else:
    device, dtype = "cpu", torch.float32
torch.set_num_threads(1)
print(f"Appareil : {device}")

# Sur ce Mac, les calculs PyTorch sur CPU plantent : embeddings sur la puce Apple (mps) si disponible
embedder = SentenceTransformer(cfg["embedder"], device="mps" if device == "mps" else device)
tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=dtype).to(device)
# Fusion de l'adaptateur LoRA dans le modèle : inférence plus simple et plus rapide
model = PeftModel.from_pretrained(base, str(EXPORT_DIR / "adapter")).merge_and_unload().eval()
print("Modèle prêt : http://localhost:8000")


# ---------- RAG + génération ----------
def retrieve(question: str, k: int):
    q = embedder.encode([cfg["q_prefix"] + question], normalize_embeddings=True).astype("float32")
    sims = emb_matrix @ q[0]                      # similarité cosinus
    ids = np.argsort(-sims)[:k]
    return [{"texte": chunks[i], "score": round(float(sims[i]), 3)} for i in ids]


def find_sentence(answer: str, passages):
    """Retrouve la phrase complète du document qui contient la réponse."""
    if not answer:
        return None, None
    for i, p in enumerate(passages):
        text = p["texte"].split(" — ", 1)[-1]
        if answer.lower() in text.lower():
            for s in re.split(r"(?<=[.!?])\s+", text):
                if answer.lower() in s.lower():
                    return s.strip(), i + 1
    return None, None


def answer(question: str, k: int | None = None):
    t0 = time.time()
    k = max(1, min(int(k or cfg["k"]), 10))
    passages = retrieve(question, k)
    ctx = "\n\n".join(f"[{i + 1}] {p['texte']}" for i, p in enumerate(passages))
    messages = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": f"Contexte :\n{ctx}\n\nQuestion : {question}"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=64, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    raw = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    parsed = None
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError:
            parsed = None

    found = bool(parsed and parsed.get("trouve") and parsed.get("reponse"))
    rep = parsed.get("reponse") if found else None
    phrase, source_id = find_sentence(rep, passages) if found else (None, None)

    return {
        "question": question,
        "trouve": found,
        "reponse": rep,
        "message": None if found else
            "Cette information n'existe pas dans ma base de documents. "
            "Je préfère ne pas inventer de réponse.",
        "phrase_complete": phrase,     # phrase du document contenant la réponse
        "source_utilisee": source_id,  # numéro du passage où se trouve cette phrase
        "json_valide": parsed is not None,
        "sortie_brute": raw,
        "sources": passages,
        "temps_s": round(time.time() - t0, 2),
    }


# ---------- API ----------
app = FastAPI(title="PIAF-RAG — Assistant QA français",
              description="Projet 9 : petit LLM (Qwen2.5-1.5B) fine-tuné avec QLoRA + RAG. "
                          "Exercice pédagogique : les réponses peuvent être fausses.")


class Query(BaseModel):
    question: str
    k: int | None = None


@app.get("/health")
def health():
    return {"statut": "ok", "appareil": device, "modele": cfg["base_model"],
            "segments": len(chunks), "k_defaut": cfg["k"]}


@app.post("/ask")
def ask(q: Query):
    return answer(q.question, q.k)


@app.get("/exemples")
def exemples(n: int = 6):
    """Questions tirées du jeu de TEST (jamais vu à l'entraînement), avec la réponse attendue."""
    import random
    for p in (EXPORT_DIR / "test.jsonl", BASE_DIR / "test.jsonl"):
        if p.exists():
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            return [{"question": r["question"], "attendu": r["answer"]}
                    for r in random.sample(rows, min(n, len(rows)))]
    return []


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")
