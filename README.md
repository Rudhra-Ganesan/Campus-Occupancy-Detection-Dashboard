# Campus Occupancy: crowd & parking counting with computer vision

Counts people in a library (or any room) and cars or free bays in a parking lot from a camera or video,
stores the counts over time in SQLite, and shows the live count, peak hours, the best time to go and a weekly
heatmap on a web dashboard.

```
 camera / video ──► detector (YOLO or OpenCV) ──HTTP──► FastAPI backend ──► SQLite
                     counts every frame,                 /api/...            counts(ts, count, slots)
                     reports the median every 30 s          │
                                                            └──► dashboard (Chart.js): live count,
                                                                 24 h line, hourly profile, heatmap
```

## Two versions (same project, two viewpoints)

The same pipeline runs in two configurations, defined in [`profiles.json`](profiles.json) and launched with
`python scripts/run_profile.py <name>`. They differ only in the camera viewpoint and the detection model —
which is the whole point: it shows that the viewpoint, not just the code, decides which model you need.

| | **Version A — Ground CCTV** | **Version B — Aerial Drone** |
|---|---|---|
| Profile | `ground-cctv` | `aerial-drone` |
| Camera | Eye-level security camera across a lot | Near-vertical drone over a large lot |
| Model | `yolov8n.pt` (COCO) | `yolov8s-visdrone.pt` (VisDrone) |
| Typical count | ~30 cars | ~340 cars |
| Inference size | 640 | 1920 (cars are tiny from above) |
| Max detections | 300 | 1000 (hundreds of cars in frame) |

```powershell
python scripts/run_profile.py ground-cctv     # Version A
python scripts/run_profile.py aerial-drone     # Version B
python scripts/run_profile.py                  # list both
```

Both post to the same dashboard as separate places — switch between them in the **Place** dropdown.

### Why two models? (the thing to talk about)

The standard YOLO model is trained on **COCO**, a dataset of everyday ground-level photos, so it knows what a
car looks like from the **side or front**. Point it at a **top-down drone** shot and it detects almost nothing —
a car seen from directly overhead is a shape it was never trained on. This is **domain shift / viewpoint
mismatch**, one of the most important ideas in applied computer vision:

- On the aerial clip, COCO YOLO found **1–3 cars out of ~340**, even at full resolution and low confidence.
- Swapping in a model trained on **VisDrone** (an aerial/drone dataset) found **~340**, at 0.84–0.91 confidence.
- The fix wasn't a bigger model or more tuning — it was **the right training data for the viewpoint**.

Two more aerial-specific lessons baked into Version B:
- **Small objects:** from above, each car is only a few pixels at the default 640 input, so detections collapse.
  Raising the inference size to 1920 makes them detectable.
- **Detection cap:** YOLO returns at most 300 boxes by default; a full lot has more, so `--max-det` is raised.

### The VisDrone model

`models/yolov8s-visdrone.pt` is **not** included (it's ~22 MB and gitignored). Download it once:

```powershell
Invoke-WebRequest "https://huggingface.co/mshamrai/yolov8s-visdrone/resolve/main/best.pt" -OutFile models/yolov8s-visdrone.pt
```

It's a community model from Hugging Face (`mshamrai/yolov8s-visdrone`), trained on the VisDrone dataset. Its
classes are `pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor`. Check the
model card for its license before using it in anything you publish. A `.pt` file runs code when loaded, so only
load weights from a source you trust.

## Project layout

| Path | What it does |
|---|---|
| `profiles.json` | The two versions (ground-cctv, aerial-drone): source, model, and settings for each |
| `scripts/run_profile.py` | Launches a version from `profiles.json`; `run_profile.py` with no name lists them |
| `detector/detect.py` | Main CV loop: reads the video, counts, smooths, and posts to the API (buffers counts if the API is down) |
| `detector/backends.py` | `yolo` (Ultralytics: people and vehicles), `hog` (OpenCV people detector, no ML install), `edge` (OpenCV per-bay edge density for parking, no ML) |
| `detector/zones.py` | Counting region and parking-bay polygons, point-in-polygon and box/bay overlap |
| `app/main.py` | FastAPI: ingest, analytics endpoints, snapshots, CSV export, and serving the dashboard |
| `app/analytics.py` | Hourly profile, weekday × hour heatmap, peak and quiet hours, busiest day, today's peak |
| `app/db.py` | SQLite schema and queries |
| `app/static/` | Dashboard (HTML/CSS/JS + Chart.js) |
| `scripts/make_zones.py` | Click to draw bays or a counting region on a frame of your video |
| `scripts/seed_demo.py` | 28 days of realistic fake history so the dashboard isn't empty |
| `scripts/make_demo_video.py` | Synthetic parking-lot video + zones for testing the whole pipeline without a camera |
| `tests/` | pytest: analytics, API, zones, edge detector |

## 1. Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

For YOLO (recommended for real footage):

```powershell
pip install -r requirements-yolo.txt
```

The `yolov8n.pt` weights download automatically on the first run. On an NVIDIA GPU, install the CUDA build of
PyTorch from pytorch.org first, then pass `--device 0`.

## 2. Try it in 2 minutes (no camera needed)

```powershell
python scripts/seed_demo.py --reset
```
```powershell
uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000. In a second terminal, run the real detector on the synthetic video:

```powershell
python scripts/make_demo_video.py
```
```powershell
python -m detector.detect --source samples/demo_lot.mp4 --loop --source-id demo-lot --name "Demo Lot" --kind parking --zones zones/demo-lot.json --backend edge --interval 10
```

Pick **Demo Lot** in the dashboard to see the annotated camera frame and which bays are taken.

## 3. Use real video

**Library or crowd (people count)**, from a webcam, file or IP camera:

```powershell
python -m detector.detect --source 0 --source-id library --name "Main Library" --kind crowd --capacity 250
```

- `--source` accepts `0` (webcam), `video.mp4`, or `rtsp://user:pass@cam-ip/stream`.
- To count only part of the frame (ignore a corridor, say), draw a region with
  `python scripts/make_zones.py --source video.mp4 --out zones/library.json`
  (press `r` for region mode, click the points, then `n` and `s`). Then pass `--zones zones/library.json`.

**Parking lot**, either per bay or as a total car count:

```powershell
python scripts/make_zones.py --source lot.mp4 --out zones/lot-a.json --prefix A
```
```powershell
python -m detector.detect --source lot.mp4 --loop --source-id lot-a --name "Lot A" --kind parking --zones zones/lot-a.json
```

- With `--zones`, each bay is occupied if a detected vehicle's centre is inside it, or the vehicle covers 35% or
  more of it. Capacity is the number of bays.
- Without `--zones`, it counts the vehicles in view; pass `--capacity`. This is the right choice for a
  **pan/tilt/zoom (PTZ) camera** whose view moves, since fixed bays wouldn't line up.
- With no YOLO install, `--backend edge` decides each bay from its edge density. Run with `--show` to see the
  density of each bay, then set `--edge-threshold` between the empty and occupied values (default 0.025).

**A published online camera (e.g. a YouTube live stream or demo clip).** Only use cameras whose owner put
them online on purpose — a city/traffic cam, a campus cam, a vendor's demo. Do **not** use sites that list
other people's unsecured cameras. Get the stream with `yt-dlp` (`pip install yt-dlp`):

```powershell
# a recorded clip: download it, then loop it as a live feed
yt-dlp -f "bestvideo[height<=720]/best[height<=720]" -o "samples/lot.mp4" "<youtube-url>"
python -m detector.detect --source samples/lot.mp4 --loop --source-id lot-cam --name "Lot Cam" --kind parking --backend yolo
```
```powershell
# a true live stream: feed its URL straight in (no download)
python -m detector.detect --source (yt-dlp -g "<live-url>") --source-id lot-cam --name "Lot Cam" --kind parking --backend yolo
```

Useful flags: `--show` (preview window), `--sample-fps 2` (frames analysed per second), `--interval 30` (seconds
between stored counts, each the median of that window), `--model yolov8s.pt` (bigger and more accurate),
`--conf 0.35`, `--dry-run` (print counts without posting them).

## 4. Configuration

| Env var | Default | Meaning |
|---|---|---|
| `OCC_DB` | `data/occupancy.db` | SQLite file |
| `OCC_TZ` | server local | Timezone for hour-of-day stats, e.g. `Asia/Kolkata` |
| `OCC_API_KEY` | unset | If set, every write needs the header `X-API-Key` (pass `--api-key` to the detector). Reads stay public. |

To let a detector on another machine post counts: `uvicorn app.main:app --host 0.0.0.0 --port 8000` and pass
`--api http://<server-ip>:8000`.

## 5. API

Interactive docs: http://127.0.0.1:8000/docs

| Method | Path | |
|---|---|---|
| POST | `/api/sources` | register or update `{id, name, kind: crowd\|parking, capacity}` |
| POST | `/api/counts`, `/api/counts/batch` | `{source_id, count, ts?, slots?}` |
| PUT/GET | `/api/sources/{id}/snapshot` | latest annotated JPEG |
| GET | `/api/sources` | all sources with their latest count and live status |
| GET | `/api/sources/{id}/latest` | current count, % full, slots |
| GET | `/api/sources/{id}/timeseries?hours=24&bucket=300` | downsampled series |
| GET | `/api/sources/{id}/hourly?days=28` | average and max for each hour of day |
| GET | `/api/sources/{id}/heatmap?days=28` | 7×24 averages |
| GET | `/api/sources/{id}/summary?days=28` | peak hours, quiet hours, busiest day, today's peak |
| GET | `/api/sources/{id}/export.csv?days=28` | raw counts |

## 6. Tests

```powershell
pytest -q
```

## Notes and limits

- **Privacy:** only counts and one annotated snapshot per source are stored. No video, no faces, no identities.
  Pass `--no-snapshot` to store counts only. Get permission from the library or parking office before you point
  a camera at people.
- **Accuracy:** YOLO under-counts in dense or heavily occluded crowds. A higher camera angle and `yolov8s/m.pt`
  help. HOG is a weak fallback and only works for standing, fully visible people.
- Each stored count is the median of a 30 s window, which hides one-frame misses and people walking past.
- Peak hours are averages over the chosen history window, so a quiet day off is outweighed by normal weeks.
