# Résumé Bullets — Campus Occupancy CV Project (role-tailored)

Copy the block for the role you're applying to. **All numbers are real and defensible** — be ready to explain
each in an interview. Add your GitHub link: `github.com/Rudhra-Ganesan/<repo>`.

> **Honesty guardrail:** keep the figures below (>100× detection gain, 0.84–0.91 confidence, ~340 cars, 17 tests,
> 2 models). Do **not** invent an overall accuracy % — you haven't formally measured mAP/MAE yet. If asked, say
> that formal evaluation on a labelled set (PKLot) is your next step. Mature > inflated.

---

## Title + tagline (use above any block)

**Real-Time Campus Occupancy Analytics — Computer Vision System**
*Full-stack CV system that counts people & vehicles from live camera feeds and surfaces real-time occupancy
analytics.*
`Python · YOLOv8 · OpenCV · PyTorch · FastAPI · SQLite · REST · Chart.js · pytest`

---

## 🤖 ML Engineer

- Built and deployed an **end-to-end ML pipeline** (ingest → inference → post-processing → storage → serving) for
  real-time people/vehicle counting with **YOLOv8**, running live on **CPU-only** hardware.
- Resolved a **domain-shift failure** in production footage — swapped a COCO-trained model for a **VisDrone-trained**
  one, lifting aerial detection from **1–3 → ~340 objects (>100×)** at **0.84–0.91 confidence**.
- Designed a **config-driven, multi-model architecture** (two deployment profiles, one codebase) with
  temporal median-smoothing and an offline retry buffer for fault tolerance.
- Optimized inference latency vs. accuracy (input resolution, `max_det`, confidence thresholds) and shipped
  **17 automated tests** for regression safety.
- Exposed the model via a **FastAPI REST service** with a time-series store, enabling clean separation of
  detectors and backend for horizontal scaling.

## 🧠 AI Engineer

- Engineered an **applied-AI system** that turns raw camera feeds into real-time occupancy intelligence, from
  model selection through API and UI.
- Integrated **two pretrained deep-learning models** behind one interface and solved a real **domain-shift**
  problem (**>100× detection improvement** on aerial video) via dataset-matched model selection.
- Built the full product surface: **FastAPI backend, REST API, SQLite time-series store, and a live analytics
  dashboard** (peak hours, trends, heatmaps).
- Applied **transfer learning** principles and real-world constraints (CPU inference, privacy-by-design — counts
  only, never raw video or faces) to ship a deployable system.
- Authored production-grade engineering practices: **17 tests**, modular backends (deep-learning + classic-CV
  fallbacks), and documented, reproducible configs.

## 📊 Data Scientist

- Transformed live video into a **time-series analytics product** — occupancy counts stored and analyzed to
  surface **peak hours, best-time-to-visit, busiest-day, and weekly demand heatmaps**.
- Built the computer-vision data source (**YOLOv8** detection) and the **analytics layer** (hourly/weekday
  aggregation, median-smoothed signals) end to end.
- Diagnosed a **data-distribution (domain) shift** that caused near-total model failure on aerial data and fixed
  it empirically — detections rose from **1–3 → ~340 (>100×)**.
- Designed **evaluation-aware** reasoning around the right metrics (detection confidence, counting error, mAP) and
  delivered **CSV export** for downstream analysis.
- Communicated insight through a **Chart.js dashboard** and clear documentation, backed by **17 automated tests**.

## 👁️ Computer Vision Engineer

- Built a **real-time object-detection pipeline** with **YOLOv8** counting vehicles and people across two camera
  viewpoints (ground CCTV + aerial drone).
- Demonstrated deep CV understanding by diagnosing **viewpoint domain shift** — COCO weights found **1–3 of ~340**
  aerial cars; a **VisDrone-trained** model recovered **~340 at 0.84–0.91 confidence**.
- Tuned detection internals for dense aerial scenes: **1920px inference** for small objects, raised **NMS/max-det**
  caps, and confidence thresholds; implemented **polygon zones** and per-bay occupancy logic.
- Implemented **classic-CV fallbacks** (HOG, Canny edge-density) with no ML dependency, and can articulate the
  deep-vs-classical trade-off.
- Hardened the system with temporal smoothing, snapshot annotation, and **17 automated tests**.

## ⚙️ MLOps / ML Platform Engineer

- Architected a **decoupled, scalable inference system**: edge-style detectors POST only counts (never video) to a
  **FastAPI** service, enabling independent scaling and privacy-by-design.
- Shipped a **config-driven multi-model deployment** (profiles for two models/viewpoints from one codebase) with
  fault tolerance (offline count buffering, stream reconnect).
- Built in **reliability and reproducibility**: **17 automated tests**, documented environments, and gitignored
  model/weight management.
- Tuned **CPU inference** for real-time throughput and documented the GPU/quantization path for scale-up.

---

## Short version (one bullet, any role)

> Built an end-to-end computer-vision system (**YOLOv8 → FastAPI → SQLite → dashboard**) for real-time occupancy
> counting; diagnosed and fixed a **domain-shift failure** by deploying a **VisDrone-trained** model, improving
> aerial detection **>100×** (1–3 → ~340 objects), with **17 automated tests**.

---

## Why this lands with any AI/ML interviewer

- **End-to-end ownership** (model → backend → data → UI) — rare in student projects.
- **A real failure, correctly diagnosed and fixed** — shows engineering judgment, not just tutorial-following.
- **The vocabulary that signals depth:** domain shift, transfer learning, inference optimization, NMS/max-det,
  time-series analytics, privacy-by-design.
- **Honest, quantified results** you can defend under follow-up questions.
