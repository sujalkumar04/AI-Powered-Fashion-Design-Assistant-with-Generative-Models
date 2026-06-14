# 👗 AI-Powered Fashion Design Assistant

![CI](https://github.com/sujalkumar04/AI-Powered-Fashion-Design-Assistant-with-Generative-Models/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end platform that helps designers **ideate, generate, refine, and
discover** fashion concepts using AI. It turns text prompts, hand-drawn
sketches, brand references, and natural-language briefs into garment designs —
with retrieval-augmented style recommendations, brand-specific fine-tuning, and
production-grade serving.

---

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Setup](#setup)
6. [Running Each Module](#running-each-module)
7. [API Documentation](#api-documentation)
8. [Deployment](#deployment)
9. [Caveats & Notes](#caveats--notes)

---

## Overview

| Capability | Module | What it does |
|---|---|---|
| **Text-to-image** | `pipelines/inference/sdxl_generator.py` | SDXL generation with a fashion prompt-template library |
| **Sketch-to-design** | `pipelines/inference/sketch_to_design.py` | ControlNet (sketch/pose/depth) → realistic garment |
| **Brand style LoRA** | `pipelines/training/train_lora_sdxl.py` | PEFT LoRA fine-tuning + runtime style switching |
| **Style RAG** | `pipelines/retrieval/style_index.py` | CLIP + ChromaDB top-k style recommendations |
| **Evaluation** | `pipelines/evaluation/evaluate_images.py` | FID + CLIP score quality reports |
| **Data prep** | `pipelines/preprocessing/prepare_deepfashion.py` | DeepFashion → structured metadata CSV |
| **UI** | `app/gradio_app.py` | Sketch2Design · StyleMixer · WardrobeGen tabs |
| **API** | `api/` | FastAPI + Celery/Redis async generation |
| **Showcase** | `scripts/generate_lookbook.py` | 20+ designs → HTML lookbook |

---

## Architecture

```
              +-------------------------------------------------------+
              |                       Clients                         |
              |     Gradio UI   ·   REST / cURL   ·   Web frontend    |
              +----------------------------+--------------------------+
                                           | HTTP (/api/v1)
                                  +--------v---------+
                                  |     FastAPI      |  rate-limit (Redis)
                                  |    (api.main)    |  NSFW prompt blocklist
                                  +----+--------+----+
                  sync / lightweight  |        |  async / heavy
              +---------------------- +        + --------------------+
              v                                                      v
     +------------------+                                  +------------------+
     | Retrieval (RAG)  |                                  |  Redis (broker)  |
     |  CLIP -> Chroma  |                                  +---------+--------+
     +------------------+                                            | task queue
                                                           +---------v--------+
                                                           |  Celery Worker   |  (GPU)
                                                           |  generate -> NSFW|
                                                           |  -> watermark    |
                                                           |  -> save         |
                                                           +---------+--------+
                                                                     |
        +------------------+------------------+---------------------+-----------+
        v                  v                  v                     v           v
   SDXL base          ControlNet         LoRA styles            CLIP score   Shared
   + prompt lib       sketch/pose/depth  (PEFT adapters)        (eval)       storage
                                          + style manifest                   (RWX vols)

   Offline pipelines:   DeepFashion -> metadata CSV -> [training]  -> LoRA adapters
                        reference images -> CLIP embeddings -> ChromaDB index
```

**Request flow.** Heavy generation (text-to-image, sketch-to-design) is enqueued
to Celery via Redis and returns a `task_id`; clients poll `/tasks/{id}` for
progress and results. Lightweight retrieval (style recommendation, wardrobe) runs
synchronously in the API. Generated images are NSFW-filtered and watermarked in
the worker, written to a shared volume, and served back by the API.

---

## Tech Stack

- **Generative models:** PyTorch · 🤗 Diffusers (SDXL, ControlNet) · PEFT (LoRA) · open_clip
- **Retrieval / RAG:** CLIP embeddings · ChromaDB (cosine HNSW)
- **Evaluation:** torchmetrics (FID / InceptionV3) · CLIPScore
- **Backend:** FastAPI · Celery · Redis · Pydantic v2
- **UI:** Gradio (multi-tab)
- **Data / training:** 🤗 Datasets · Accelerate · OpenCV · Pillow · DeepFashion
- **Experiment tracking:** Weights & Biases · MLflow
- **Deployment:** Docker · Docker Compose · Kubernetes (Kustomize) · NVIDIA GPU passthrough

---

## Project Structure

```
.
├── data/                      # raw / interim / processed / external (git-ignored)
├── models/
│   ├── checkpoints/           # trained LoRA adapters
│   └── registry/              # style_manifest.py (brand-style registry)
├── pipelines/
│   ├── preprocessing/         # prepare_deepfashion.py
│   ├── training/              # train_lora_sdxl.py
│   ├── inference/             # sdxl_generator, fashion_prompts,
│   │                          #   controlnet_generator, sketch_to_design, style_library
│   ├── retrieval/             # clip_embedder, style_metadata, style_index
│   └── evaluation/            # evaluate_images.py
├── api/                       # FastAPI app
│   ├── core/                  # config, rate_limit
│   ├── routes/                # generation, recommend, tasks
│   ├── services/              # nsfw, watermark, storage
│   ├── worker/                # celery_app, tasks
│   └── main.py
├── app/                       # Gradio UI (services.py, gradio_app.py)
├── scripts/                   # setup_env.sh/.bat, generate_lookbook.py
├── deployment/
│   ├── docker/                # Dockerfile
│   └── kubernetes/            # manifests + kustomization
├── docker-compose.yml         # + docker-compose.gpu.yml
├── requirements.txt
└── docs/                      # presentation_outline.md
```

---

## Setup

### 1. Environment

```bash
# CPU
./scripts/setup_env.sh            # Windows: scripts\setup_env.bat

# GPU (CUDA 12.1 / 11.8 torch wheels)
./scripts/setup_env.sh cu121
```

This creates `.venv`, installs the correct **torch** build first, then the rest
of `requirements.txt`, and seeds `.env` from `.env.example`.

> **Tip:** `pip install -e .` (uses `pyproject.toml`) puts the repo on your path
> so you can skip the `PYTHONPATH=.` prefix entirely. Run tests with `pytest`.

> Running scripts directly requires the repo root on `PYTHONPATH`
> (`PYTHONPATH=. python scripts/...`). Module invocations (`python -m ...`) work
> from the repo root as-is.

### 2. Configuration

Edit `.env` (copied from `.env.example`): Redis URL, model IDs, and tokens
(`HUGGINGFACE_TOKEN` for gated models, `WANDB_API_KEY`, etc.).

### 3. Data & model access

- **DeepFashion** is gated by CUHK's consent form — download the *Category and
  Attribute Prediction Benchmark* and unzip under `data/raw/deepfashion/`.
- **SDXL / ControlNet** weights download from Hugging Face on first run (accept
  the model licenses).

---

## Running Each Module

### Data preprocessing → metadata CSV
```bash
python -m pipelines.preprocessing.prepare_deepfashion build \
    --root data/raw/deepfashion \
    --out  data/processed/deepfashion_metadata.csv --extract-color
```

### Text-to-image
```bash
python -m pipelines.inference.sdxl_generator \
    --template dress --color "emerald green" --fabric "silk satin" \
    --steps 35 --seed 42 --out data/processed/outputs
```

### Sketch-to-design (ControlNet)
```bash
python -m pipelines.inference.sketch_to_design \
    --sketch sketches/gown.png --category dress \
    --color "emerald green" --sketch-scale 0.8 --steps 35 --save-control
```

### LoRA brand-style training + switching
```bash
accelerate launch -m pipelines.training.train_lora_sdxl \
    --instance-data-dir data/raw/brands/acme --brand-name acme \
    --trigger-token "<acme-style>" --output-dir models/checkpoints/acme \
    --rank 16 --max-train-steps 1200 --mixed-precision fp16
```
```python
from pipelines.inference.style_library import StyledSDXLGenerator
from pipelines.inference.sdxl_generator import GenerationConfig
gen = StyledSDXLGenerator()
gen.generate(GenerationConfig(prompt="a trench coat, <acme-style>", seed=1))  # auto-activates
gen.set_style({"acme": 0.6, "lux": 0.4})                                      # blend brands
```

### Style RAG index (build + query)
```bash
python -m pipelines.retrieval.style_index build \
    --csv data/processed/deepfashion_metadata.csv \
    --image-root data/raw/deepfashion --persist data/processed/chroma --extract-palette

python -m pipelines.retrieval.style_index query \
    --persist data/processed/chroma --text "elegant emerald evening gown" --k 5
```

### Evaluation (FID + CLIP)
```bash
python -m pipelines.evaluation.evaluate_images \
    --generated data/processed/outputs --reference data/raw/deepfashion/img \
    --out reports/eval_report.json
```

### Gradio UI
```bash
python -m app.gradio_app                 # http://127.0.0.1:7860
```

### Lookbook (20+ designs → HTML grid)
```bash
PYTHONPATH=. python scripts/generate_lookbook.py --out reports/lookbook
PYTHONPATH=. python scripts/generate_lookbook.py --mock --out reports/lookbook   # offline, no GPU
```

### API + worker (local)
```bash
redis-server
celery -A api.worker.celery_app:celery_app worker --loglevel=info --concurrency=1
uvicorn api.main:app --reload            # docs at http://127.0.0.1:8000/docs
```

---

## API Documentation

Base path: `/api/v1` · interactive docs at `/docs`.

| Method | Endpoint | Mode | Body | Returns |
|---|---|---|---|---|
| `POST` | `/generate/text2image` | **async** | JSON `{prompt, negative_prompt, num_inference_steps, guidance_scale, width, height, num_images, seed}` | `202` `{task_id, status, poll_url}` |
| `POST` | `/generate/sketch2design` | **async** | multipart: `sketch` file + form fields | `202` `{task_id, ...}` |
| `POST` | `/recommend/style` | sync | JSON `{query, k}` | `{query, count, results[]}` |
| `POST` | `/recommend/style/image` | sync | multipart: `image` + `k` | `{query, count, results[]}` |
| `POST` | `/wardrobe` | sync | JSON `{occasion, body_type, preferences, category, k}` | `{query, count, results[]}` |
| `GET` | `/tasks/{task_id}` | — | — | `{status, progress, stage, result, error}` |
| `GET` | `/tasks/{task_id}/image/{index}` | — | — | `image/png` |
| `GET` | `/health`, `/` | — | — | service status / endpoint index |

**Async flow:**
```bash
# 1. submit
curl -X POST localhost:8000/api/v1/generate/text2image \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a flowing red silk gown, editorial","num_inference_steps":30}'
# -> {"task_id":"abc...","poll_url":"/tasks/abc..."}

# 2. poll
curl localhost:8000/api/v1/tasks/abc...
# -> {"status":"PROGRESS","progress":35,"stage":"generating"}
# -> {"status":"SUCCESS","progress":100,"result":{"images":["abc.../text2image_0.png"],...}}

# 3. fetch image
curl -o design.png localhost:8000/api/v1/tasks/abc.../image/0
```

**Cross-cutting:** Redis fixed-window **rate limiting** (per IP), **NSFW**
prompt blocklist (API) + safety-checker (worker), **watermarking**, and
**progress tracking** via Celery `update_state`.

---

## Deployment

### Docker Compose
```bash
docker compose up --build                                    # CPU
TORCH_VARIANT=cu121 docker compose \
    -f docker-compose.yml -f docker-compose.gpu.yml up --build   # GPU
```
Services: `redis`, `api` (8000), `worker` (GPU), `gradio` (7860). Model weights
persist in the `hf-cache` volume.

### Kubernetes
```bash
cd deployment/kubernetes
kustomize edit set image fashion-assistant=<registry>/fashion-assistant:<tag>
kubectl apply -k .
```
Includes Deployments + Services, **GPU resource limits** on the worker
(`nvidia.com/gpu`), **HPA** on the API (CPU/memory, 2→10), shared **RWX** PVCs,
and an optional Ingress. Requires a RWX StorageClass, the NVIDIA device plugin,
and metrics-server.

---

## Caveats & Notes

- **Gated assets:** DeepFashion (consent form) and SDXL/ControlNet (HF licenses)
  must be obtained separately; no scriptable public download.
- **Gradio runs generation in-process** — for production, point its tabs at the
  API (`API_URL`) to avoid loading a second model copy / extra GPU.
- **Occasion tagging is heuristic** (keyword rules in `style_metadata.py`); tune
  `OCCASION_RULES` or supply an explicit `occasion` column.
- **FID** is biased for small samples (<2000); the evaluator warns accordingly.
- **`PYTHONPATH=.`** is needed for direct script runs (the repo isn't pip-installed).

## License
Released under the [MIT License](LICENSE).
