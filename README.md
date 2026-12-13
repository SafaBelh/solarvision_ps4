# ☀️ SolarVision: drone inspection of a solar farm

**Visual Tracking & Intelligent Applications · Projet Semestriel 4 · 2026–2027**
Team: **Safa · Yahia** · Supervisor: **Dr. Ing. Rihab LAAJILI**

A drone flies over a solar farm every 3 days along the same route. SolarVision:
- **detects** every row of panels;
- **tracks** each row while it crosses the image;
- gives each row a **permanent ID** (L01–L20 / R01–R20);
- **classifies its condition** (clean, dust, bird droppings, cracks…);
- turns it into a **maintenance action** and keeps the history of flights.

Everything runs on a **CPU** (no GPU).

| Document | Where |
|---|---|
| 📘 Technical report | [`docs/index.html`](docs/index.html) (home page of the website) |
| 🎬 Demo video | [`docs/SolarVision_demo.mp4`](docs/SolarVision_demo.mp4) |
| 🔀 Pipeline flow | [`docs/FLOW.html`](docs/FLOW.html) |
| 📄 Project framing | [`docs/solarvision_project_framing.html`](docs/solarvision_project_framing.html) |

---

## Contents
1. [Pipeline](#1-pipeline)
2. [Results](#2-results)
3. [Project structure](#3-project-structure)
4. [Installation and quick start](#4-installation-and-quick-start)
5. [Using the application](#5-using-the-application)
6. [How each file was produced (traceability)](#6-how-each-file-was-produced-traceability)
7. [Data and credits](#7-data-and-credits)
8. [Limitations](#8-limitations)

---

## 1. Pipeline

```
ONCE (preparation)
  original video ─► clean (ROI) ─► detection + tracking ─► REGISTRY: 40 panel rows with permanent IDs
  Kaggle images + aerial crops ─► transfer learning (MobileNetV2) ─► damage classifier

EVERY FRAME OF A NEW FLIGHT
  frame ─► HSV segmentation ─► bounding boxes (DETECTION)
        ─► ByteTrack IDs (TRACKING) ─► match to the registry by IoU ("this is L07")
        ─► crop ─► MobileNetV2 (CLASSIFICATION, every 5 frames)
        ─► average of all predictions of the panel (TEMPORAL VOTING)
        ─► OK / Cleaning needed / Repair needed / Manual check ─► app + history
```

| Step | Method | File |
|---|---|---|
| Detection | HSV colour segmentation, morphology, contours, geometric rules | `detector.py` |
| Tracking | ByteTrack (Kalman filter + IoU association) | `tracking.py` |
| Identification | Registry built once from the reference flight; matching by IoU at the same flight time | `registry.py`, `inspection.py` |
| Classification | MobileNetV2 pre-trained on ImageNet, fine-tuned on 6 classes, adapted to aerial views | `train_classifier.py`, `classifier.py` |
| Decision | Temporal voting (mean of softmax), damage with confidence < 0.75 becomes *Manual check* | `inspection.py` |

## 2. Results

| Measure | Result |
|---|---|
| Panel rows registered and tracked | **40** (20 left + 20 right) |
| Classifier test accuracy | **91.8 %** overall · **99.3 %** on drone crops · 83.5 % on Kaggle close-ups |
| Baseline (Kaggle only) on drone crops | 50.0 % → **99.3 %** after domain adaptation |
| Damaged panels found (days 3, 6, 9) | **18 / 18** |
| False maintenance alarms (4 flights) | **0** |
| Speed | ≈ 5–8 frames / second on CPU |

| Flight | Damaged (truth) | Found | False alarms | Exact state |
|---|---|---|---|---|
| Day 0 (reference) | 0 | – | 0 / 40 | 100 % |
| Day 3 | 4 | 4 / 4 | 0 / 36 | 97.5 % |
| Day 6 | 7 | 7 / 7 | 0 / 33 | 97.5 % |
| Day 9 (after maintenance) | 7 | 7 / 7 | 0 / 33 | 100 % |

## 3. Project structure

```
./  (repository root)
├── app.py                   # Streamlit application (3 tabs)
├── config.py                # all paths and parameters
├── detector.py              # 1. detection: HSV segmentation + geometric rules
├── tracking.py              # 2. tracking: ByteTrack wrapper + IoU
├── registry.py              # 3. registry: permanent panel IDs from the reference flight
├── make_aerial_dataset.py   # 4. aerial training crops (domain adaptation)
├── train_classifier.py      # 5. MobileNetV2 transfer learning (+ --baseline)
├── classifier.py            #    trained model + maintenance actions and colours
├── inspection.py            # 6. live inspection: tracking, matching, classification, voting
│
├── video_tools/             # everything that edits or generates videos
│   ├── clean_video.py       #    removes the outer panel columns (region of interest)
│   ├── damage_effects.py    #    realistic bird droppings, dust and cracks
│   ├── make_flights.py      #    simulated flights of day 3, 6, 9 + ground truth
│   └── annotate_video.py    #    draws the registry boxes and IDs on a flight
│
├── docs/                    # static website (report, flow, framing, demo video)
├── data/
│   ├── videos/                       # original, reference and annotated reference flight
│   ├── registry.json, thumbs/        # the 40 registered panels
│   ├── damage_classifier.pt          # trained model
│   ├── metrics.json, metrics_baseline.json, *.png   # evaluation
│   ├── aerial_dataset/               # aerial training crops
│   └── flights/                      # day 3, 6, 9 flights (+ annotated) and their ground truth
├── .streamlit/config.toml   # app theme
└── requirements.txt
```

## 4. Installation and quick start

Tested with Python 3.14 on Windows, CPU only.

**Step 1: get the project**
```bash
git clone <repository-url>
cd <repository-folder>
```

**Step 2: create a virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
```

**Step 3: install the dependencies (CPU version of PyTorch)**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Step 4: start the application**
```bash
streamlit run app.py
```
Everything the app needs is already in `data/`: the videos, the panel registry and the trained model. Nothing else needs to run.

## 5. Using the application

| Tab | What it shows |
|---|---|
| **Panel registry** | The 40 registered rows: farm map, thumbnails, table |
| **Live inspection** | Choose a flight → **Start inspection** → annotated video + live farm map → results, ground-truth comparison, alerts with the most damaged view of each panel |
| **Reports** | History of all inspections, changes between the last two flights (effect of maintenance), classifier evaluation |

**Demo scenario:**
1. Look at the farm in the **Panel registry** tab.
2. Inspect **Day 6**.
3. Inspect **Day 9**: the cleaned panels L04, R04 and L07 are back to OK, and new damage appears.
4. Open **Reports** to see the changes between the two flights.

**Status colours:**
- 🟢 **OK:** clean panel.
- 🟠 **Cleaning needed:** dust, bird droppings, snow.
- 🔴 **Repair needed:** broken panel or electrical damage.
- 🟣 **Manual check:** damage suspected, but with low confidence.
- ⚪ **Re-fly needed:** the panel was not seen during the flight.

## 6. How each file was produced (traceability)

All outputs below are already in the repository, so **you do not need to run these**. The commands are kept to show how each file was made, and to rebuild it if needed (run from the repository root, in this order):

| # | Command | Output | Time |
|---|---|---|---|
| 1 | `python -m video_tools.clean_video` | `data/videos/reference_flight.mp4` | ~1 min |
| 2 | `python registry.py` | `data/registry.json`, `data/thumbs/` (40 panels) | ~1 min |
| 3 | `python -m video_tools.make_flights` | `data/flights/day03/06/09.mp4` + ground truth | ~3 min |
| 4 | `python make_aerial_dataset.py` | `data/aerial_dataset/` | ~1 min |
| 5 | `python train_classifier.py --baseline` | `data/metrics_baseline.json` (Kaggle only) | ~8 min |
| 6 | `python train_classifier.py` | `data/damage_classifier.pt`, metrics, plots | ~10 min |
| 7 | `streamlit run app.py` | the application | – |

Optional:
```bash
python -m video_tools.annotate_video data/flights/day06.mp4   # boxes + IDs drawn on a flight
```

The Kaggle dataset is downloaded automatically by `kagglehub` during training.

## 7. Data and credits

- **Drone video:** "Slow motion aerial drone view flight over solar panels", free stock footage from Vecteezy (`data/videos/original_flight.mp4`).
- **Classification images:** Kaggle "Solar Panel Images Clean and Faulty" (`pythonafroz/solar-panel-images`), 885 images, 6 classes.
- **Simulated flights:** the damage of days 3, 6 and 9 is rendered by `video_tools/damage_effects.py` on the real reference flight. The ground truth of each flight is in `data/flights/dayXX_truth.json`.
- **Libraries:** OpenCV, PyTorch / torchvision, `trackers` (ByteTrack), supervision, Streamlit, scikit-learn.
- **References:**
  - Zhang et al., *ByteTrack*, ECCV 2022.
  - Sandler et al., *MobileNetV2*, CVPR 2018.

## 8. Limitations

- **Simulated damage:** the damage is simulated, because no second real flight of the same farm was available.
- **Detection by colour:** it relies on the blue colour of the panels. A panel completely hidden by dirt is recovered through the registry position.
- **Matching by trajectory:** it assumes the drone repeats the same route at the same speed. A new site needs one reference flight to build its registry.
- **Electrical damage:** it is hard to see in RGB images and normally needs a thermal camera.
