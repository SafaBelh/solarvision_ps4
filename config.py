"""Shared settings for the whole project (paths + parameters)."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"            # registry, trained model, demo videos
DATA_DIR.mkdir(exist_ok=True)

# Reference drone flight (the drone repeats the same trajectory every 3 days)
VIDEOS_DIR = DATA_DIR / "videos"
ORIGINAL_VIDEO = VIDEOS_DIR / "original_flight.mp4"          # source drone video (4 columns of panels)
REFERENCE_VIDEO = VIDEOS_DIR / "reference_flight.mp4"        # outer columns removed (video_tools/clean_video.py)
FLIGHTS_DIR = DATA_DIR / "flights"                          # simulated flights day 3/6/9 (video_tools/make_flights.py)

REGISTRY_FILE = DATA_DIR / "registry.json"     # list of panels + their boxes per frame
THUMBS_DIR = DATA_DIR / "thumbs"               # one picture per registered panel
MODEL_FILE = DATA_DIR / "damage_classifier.pt"
METRICS_FILE = DATA_DIR / "metrics.json"

# Every frame is resized to this size before processing (faster on CPU)
FRAME_W, FRAME_H = 1920, 1080   # full resolution: far rows are only a few pixels apart

# ---- Panel detection (classical CV: color segmentation in HSV) ----
BLUE_LOW = (95, 50, 40)       # H, S, V lower bound of the "panel blue"
BLUE_HIGH = (135, 255, 255)   # upper bound
MIN_AREA = 6000               # ignore small blobs (noise)
MIN_ASPECT = 2.5              # a panel row is much wider than tall
ZONE_TOP = 0.10               # inspection zone: everything below the big gap that ends our block of rows

# ---- Registry ----
MIN_TRACK_FRAMES = 8          # a track must live at least this long to be a real panel

# ---- Damage classifier ----
CLASSES = ["Bird-drop", "Clean", "Dusty", "Electrical-damage", "Physical-Damage", "Snow-Covered"]
IMG_SIZE = 224
CLASSIFY_EVERY = 5            # classify each tracked panel once every N frames (CPU friendly)
MIN_CONFIDENCE = 0.75         # a damage below this average confidence -> "Uncertain" (manual check)
