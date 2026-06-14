# AI-Powered Fashion Design Assistant — Presentation Outline

A slide-by-slide structure for the final presentation (~18 slides, ~20–25 min +
demo + Q&A). Each slide lists its title and the key talking points / visuals.

---

### Slide 1 — Title
- **AI-Powered Fashion Design Assistant**
- Subtitle: *Generative AI for ideation, design, and discovery in fashion*
- Team names, course/affiliation, date
- Visual: hero collage from the generated lookbook

### Slide 2 — The Problem
- Fashion ideation is slow, manual, and skill-gated (sketching, rendering, sampling)
- Designers struggle to explore variations and stay on-trend quickly
- Brands need consistent aesthetics across large design volumes
- **Goal:** compress concept → visual from days to seconds, with brand control

### Slide 3 — Objectives
- Generate realistic garment designs from text, sketches, and references
- Support brand-specific aesthetics via fine-tuning
- Recommend styles from a searchable reference library (RAG)
- Ship as a usable product: UI + API + scalable deployment
- Quantify quality with objective metrics

### Slide 4 — System Overview
- One diagram: Clients → FastAPI → (sync retrieval | async generation via Redis/Celery) → pipelines → storage
- Highlight the two paths: lightweight retrieval vs. heavy GPU generation
- Note safety + branding layers (NSFW, watermark, rate-limit)
- Visual: the ASCII architecture diagram (rendered cleanly)

### Slide 5 — Tech Stack
- Models: PyTorch, Diffusers (SDXL, ControlNet), PEFT (LoRA), open_clip
- Retrieval: CLIP + ChromaDB; Eval: torchmetrics (FID), CLIPScore
- Serving: FastAPI, Celery, Redis; UI: Gradio
- Infra: Docker, Kubernetes (GPU + HPA)
- Visual: logo grid grouped by layer

### Slide 6 — Data Pipeline
- Dataset: DeepFashion (Category & Attribute benchmark, ~289k images)
- Parsing: category, texture (attr type 1), silhouette (shape, attr type 3)
- Derived: color palette (k-means) + occasion (heuristics)
- Output: validated structured metadata CSV (with validation report)
- Visual: before (raw annotations) → after (tidy CSV row)

### Slide 7 — Generation Core (Text-to-Image)
- SDXL via Diffusers; reusable `GenerationConfig` (steps, guidance, seed, size)
- **Fashion prompt-template library**: 7 garment families with slots + tuned negatives
- Reproducible: seed control + JSON sidecars
- Visual: prompt template → generated dress, with the prompt shown

### Slide 8 — Sketch-to-Design (ControlNet)
- Structural conditioning: sketch (scribble), pose (OpenPose), depth
- Multi-control blending; graceful preprocessor fallbacks
- Workflow: hand sketch → control map → rendered garment
- Visual: sketch → control map → final design (3-panel)

### Slide 9 — Brand Styles (LoRA Fine-Tuning)
- PEFT LoRA on SDXL UNet (+ optional text encoders), bound to a trigger token
- **Runtime style switching**: load, swap, and *blend* multiple brand adapters
- Style manifest registry ties training → inference
- Visual: same prompt, base vs. Brand A vs. Brand B vs. A+B blend

### Slide 10 — Style Recommendation (RAG)
- CLIP embeds images + text into one space → cross-modal retrieval
- ChromaDB cosine index; query by **text or image**
- Returns top-k with palette, silhouette, occasion metadata
- Visual: query → 5 ranked results card row

### Slide 11 — Evaluation
- **FID** (InceptionV3) for realism; **CLIPScore** for prompt alignment
- Per-image scores + small-sample warnings; reproducible reports
- Show representative numbers from the lookbook run (avg CLIP score)
- Visual: metrics table / bar chart

### Slide 12 — User Interface (Gradio)
- Three tabs: **Sketch2Design**, **StyleMixer**, **WardrobeGen**
- Wired to the same backend pipelines; lazy model loading
- Visual: annotated UI screenshot per tab

### Slide 13 — Backend & Async Architecture
- FastAPI endpoints (text2image, sketch2design, recommend, wardrobe)
- Celery + Redis queue for heavy GPU tasks; **progress tracking** via polling
- Safety/ops: rate limiting, NSFW filtering, watermarking, safe file serving
- Visual: sequence diagram (submit → poll → fetch)

### Slide 14 — Deployment & Scaling
- Docker Compose (configurable GPU passthrough)
- Kubernetes: GPU resource limits on worker, **HPA** on API, RWX shared storage
- Model-cache volume so weights download once
- Visual: k8s topology (pods, services, PVCs, HPA)

### Slide 15 — Results: The Lookbook
- 20+ generated designs across casual, ethnic, streetwear, formal, bridal, etc.
- Each with prompt, palette, occasion, CLIP score → auto-generated HTML grid
- Visual: lookbook grid screenshot + a standout design close-up

### Slide 16 — Challenges & Learnings
- Gated datasets/models; SDXL conditioning math (time-ids, dual encoders)
- fp16 VAE instability; control-map polarity for hand sketches
- Heuristic vs. learned occasion tagging; FID small-sample bias
- Balancing in-process UI generation vs. API-served generation (VRAM)

### Slide 17 — Future Work
- IP-Adapter for true image-conditioned style transfer (StyleMixer)
- Closing the RAG loop: generate conditioned on retrieved styles
- Textual inversion for first-class trigger tokens
- KEDA queue-depth autoscaling for GPU workers; per-step progress bars
- Garment segmentation for cleaner palettes; trend-aware re-ranking

### Slide 18 — Live Demo + Q&A
- Demo script: (1) text-to-image, (2) sketch → design, (3) brand blend,
  (4) wardrobe recommendation, (5) lookbook
- Fallbacks: pre-recorded clips + `--mock` lookbook if GPU/network fails
- Thank-you + repo/contact links

---

## Appendix slides (optional / backup)
- A1 — Prompt template internals (slots, negatives, quality suffix)
- A2 — LoRA training config & curve (loss vs. steps)
- A3 — API schema reference (request/response models)
- A4 — Full architecture + data-flow diagram
- A5 — Cost/latency notes (generation time per image, GPU memory)

## Speaker tips
- Lead each technical slide with the *user outcome*, then the *how*.
- Keep one visual per slide; let the lookbook do the selling.
- Pre-warm models before the live demo (first call is slow).
- Have the `--mock` lookbook and screenshots ready as offline fallbacks.
