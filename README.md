# PIAF-RAG — Petit LLM, fine-tuning QLoRA et RAG léger pour la question-réponse en français

> Projet 9 du module Deep Learning · PyTorch · Hugging Face · Kaggle (GPU T4 gratuit)
>
> *A small open LLM (Qwen2.5-1.5B) fine-tuned with QLoRA and combined with lightweight RAG for French question answering — it doubles F1 over a prompt-only baseline and cuts hallucinations from 63 % to 3 %.*

## Question de recherche

**Le fine-tuning QLoRA bat-il une baseline fondée uniquement sur le prompt, sur un jeu d'évaluation jamais vu ? Quelles hallucinations observe-t-on ?**

Variantes couvertes : **A** sortie structurée JSON · **B** étude du RAG · **C** hallucinations et injection de consignes.

## Résultats (jeu de test : 335 questions, 20 articles jamais vus)

| Configuration | EM | F1 | JSON valide | Abstention correcte | Résistance injection |
|---|---|---|---|---|---|
| C0 · base, sans contexte | 0,003 | 0,050 | 0,961 | — | — |
| C1 · base + RAG (baseline) | 0,084 | 0,271 | 0,893 | 0,367 | 0,867 |
| C2 · base + contexte exact | 0,188 | 0,420 | 0,943 | 0,367 | 0,867 |
| **C3 · QLoRA + RAG** | **0,382** | **0,546** | **0,997** | **0,967** | **0,980** |
| C4 · QLoRA + contexte exact | 0,439 | 0,668 | 1,000 | 0,967 | 0,980 |

- **F1 × 2** grâce au fine-tuning (0,27 → 0,55 avec RAG).
- **Hallucinations : 63 % → 3 %** — le modèle a appris à répondre `trouve: false` au lieu d'inventer.
- **RAG** : e5-small multilingue, paragraphes entiers, k = 3 → **Recall@3 = 88,5 %** (validation).
- **Coût** : 18,5 M paramètres entraînés (≈ 1,2 %), 18 min, 4,3 Go de mémoire GPU.

![Comparaison des configurations](results/comparaison.png)

## Architecture

```mermaid
flowchart LR
    subgraph Entraînement [Entraînement — Kaggle, GPU T4]
        A[PIAF<br/>3 812 Q · 761 §] --> B[Découpage<br/>par article 80/10/10]
        B --> C[1 600 exemples<br/>+ 20 % négatifs]
        C --> D[Qwen2.5-1.5B 4 bits<br/>+ LoRA r=16]
        D --> E[Adaptateur LoRA]
    end
    subgraph Inférence [Inférence — API FastAPI]
        F[Question] --> G[Embeddings<br/>e5-small]
        G --> H[Top-3 passages]
        H --> I[Prompt]
        I --> J[Qwen + LoRA]
        J --> K["JSON {reponse, trouve}"]
    end
    E --> J
```

## Structure du dépôt

```
├── projet9_piaf_qlora_rag.ipynb   # notebook complet (Kaggle) avec toutes les sorties
├── app.py                         # API FastAPI + interface web
├── static/index.html              # interface web
├── build_export.py                # reconstruit export/ (index RAG + config + adaptateur)
├── test_api.py                    # test rapide de l'API
├── requirements.txt
├── PIAF-RAG_presentation.pptx     # présentation de soutenance
└── results/
    ├── lora_piaf_adapter/         # adaptateur LoRA entraîné (Git LFS)
    ├── train.jsonl · val.jsonl · test.jsonl   # découpages fixés (graine 42)
    ├── resultats_test.csv · rag_experiences_val.csv · log_entrainement.csv · cout.csv
    └── *.png                      # graphiques (comparaison, courbes, RAG, erreurs)
```

## Reproduire

**1. Entraînement et évaluation** — importer le notebook sur Kaggle (accélérateur *GPU T4 ×2*, Internet activé) et tout exécuter (≈ 1 h 30 de GPU). Graine fixée à 42.

**2. Lancer l'API et l'interface en local** (testé sur Mac Apple Silicon, Python 3.12) :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
EMB_DEVICE=mps python build_export.py      # sans Mac Apple : retirer EMB_DEVICE=mps
uvicorn app:app --port 8000
```

Puis ouvrir http://localhost:8000 (interface) ou http://localhost:8000/docs (API).

## Méthodologie

- **Données** : [PIAF](https://huggingface.co/datasets/AgentPublic/piaf) (licence MIT), découpage **par article** (`GroupShuffleSplit`) pour éviter toute fuite ; absence de recouvrement vérifiée par `assert` ; test utilisé une seule fois.
- **Modèle** : `Qwen/Qwen2.5-1.5B-Instruct` quantifié en 4 bits NF4 ; LoRA r = 16, α = 32 sur attention + MLP ; 2 époques ; lr 2e-4 ; batch effectif 16 ; perte sur la réponse uniquement (TRL, format prompt-completion).
- **RAG** : 2 modèles d'embeddings × 3 tailles de segments × k ∈ {1, 3, 5}, choix sur la validation.
- **Métriques** : EM et F1 (normalisation SQuAD adaptée au français), taux de JSON valide, abstention sur contexte sans réponse, résistance à une injection de consigne.

## Limites et éthique

- Un seul corpus (191 articles Wikipédia), un seul modèle, une seule graine.
- Début de sur-apprentissage à la 2ᵉ époque (une époque aurait probablement suffi).
- Score d'abstention probablement optimiste : les négatifs du test sont construits comme ceux de l'entraînement.
- Test d'injection simple (une seule formulation).
- Exercice pédagogique : les réponses peuvent être fausses ; l'interface affiche toujours les sources.
