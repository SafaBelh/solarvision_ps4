"""Step 3 - PANEL REGISTRY: build the list of our panels from the reference drone flight.

Idea: the drone flies the SAME trajectory every 3 days. So we run detection + tracking
once on a reference video, and every track that lives long enough becomes a registered
panel (P01, P02, ...). For each panel we save:
  - a thumbnail (to show it in the app)
  - its box in every frame where it is visible  -> used later to recognise the same
    physical panel in a new inspection video (same frame index + box overlap = same panel).
"""
import json
from pathlib import Path

import cv2
import numpy as np

import config
from tracking import PanelTracker


def smooth_boxes(boxes):
    """The drone moves smoothly, so a panel's box must also change smoothly over time.
    The detector is sometimes wrong for one frame (box cut too short, ...). We fit a
    degree-3 polynomial to each coordinate (x1, y1, x2, y2) as a function of the frame
    index, ignoring outliers (2 passes: fit -> remove points far from the curve -> refit)."""
    frames = np.array(sorted(boxes))
    B = np.array([boxes[f] for f in frames], dtype=float)
    smooth = np.zeros_like(B)
    for k in range(4):
        keep = np.ones(len(frames), bool)
        for _ in range(3):
            coef = np.polyfit(frames[keep], B[keep, k], deg=3)
            residual = np.abs(np.polyval(coef, frames) - B[:, k])
            keep = residual < max(6.0, 2.5 * np.median(residual))
        smooth[:, k] = np.polyval(coef, frames)
    smooth[:, [0, 2]] = smooth[:, [0, 2]].clip(0, config.FRAME_W)
    smooth[:, [1, 3]] = smooth[:, [1, 3]].clip(0, config.FRAME_H)
    return {int(f): [int(round(v)) for v in b] for f, b in zip(frames, smooth)}


def build_registry(video_path=config.REFERENCE_VIDEO, progress=None):
    cap = cv2.VideoCapture(str(video_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracker = PanelTracker(fps=cap.get(cv2.CAP_PROP_FPS) or 30)

    tracks = {}          # track_id -> {"boxes": {frame: box}, "best_crop": img, "best_area": int}
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (config.FRAME_W, config.FRAME_H))
        boxes, ids = tracker.update(frame)
        for box, tid in zip(boxes, ids):
            t = tracks.setdefault(int(tid), {"boxes": {}, "best_crop": None, "best_area": 0})
            t["boxes"][frame_idx] = [int(v) for v in box]
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > t["best_area"]:                     # keep the biggest view as thumbnail
                t["best_area"] = area
                t["best_crop"] = frame[box[1]:box[3], box[0]:box[2]].copy()
        frame_idx += 1
        if progress:
            progress(frame_idx / n_frames)
    cap.release()

    # keep only long tracks (real panels), sorted by first appearance, renamed P01, P02...
    real = [t for t in tracks.values() if len(t["boxes"]) >= config.MIN_TRACK_FRAMES]
    for t in real:
        t["boxes"] = smooth_boxes(t["boxes"])
    # name the blocks by position: L = left column, R = right column,
    # numbered row by row in the order the drone flies over them (01 = first row at the bottom)
    for t in real:
        first = min(t["boxes"])
        x1, y1, x2, y2 = t["boxes"][first]
        t["side"] = "left" if x1 + x2 < config.FRAME_W else "right"
        t["order"] = (first, -y2)            # rows already visible: bottom first; then by arrival
    config.THUMBS_DIR.mkdir(exist_ok=True)
    for f in config.THUMBS_DIR.glob("*.jpg"):
        f.unlink()
    panels = []
    for side, letter in (("left", "L"), ("right", "R")):
        rows = sorted([t for t in real if t["side"] == side], key=lambda t: t["order"])
        for i, t in enumerate(rows, start=1):
            pid = f"{letter}{i:02d}"
            thumb = config.THUMBS_DIR / f"{pid}.jpg"
            cv2.imwrite(str(thumb), t["best_crop"])
            panels.append({
                "id": pid,
                "side": side,
                "first_frame": min(t["boxes"]),
                "last_frame": max(t["boxes"]),
                "thumb": f"thumbs/{pid}.jpg",                 # relative to data/
                "boxes": {str(k): v for k, v in t["boxes"].items()},
            })

    add_full_boxes(panels)
    registry = {"video": Path(video_path).name, "n_frames": frame_idx, "panels": panels}
    config.REGISTRY_FILE.write_text(json.dumps(registry))
    return registry


def _robust_fit(x, y, deg):
    """Polynomial fit that ignores outliers (fit -> drop far points -> refit)."""
    keep = np.ones(len(x), bool)
    for _ in range(5):
        coef = np.polyfit(x[keep], y[keep], deg)
        res = np.abs(y - np.polyval(coef, x))
        keep = res < max(8.0, 2.5 * np.median(res[keep]))
    return coef


def add_full_boxes(panels):
    """Box of the WHOLE panel, even the part that is outside the image.

    Near the bottom of the image a row is cut by the image border, so its detected box
    only covers the visible part. To attach things to the physical panel (damage in the
    demo flights) we need its full size. Perspective rule: the width of a row in the image
    grows linearly with its vertical position (w = a*y + b), and its height is a smooth
    function of its top edge. We fit both on the rows that are fully visible, then:
      left rows : right end (central aisle side) is always visible -> x1 = x2 - width
      right rows: left end  (central aisle side) is always visible -> x2 = x1 + width
    """
    W = config.FRAME_W
    for side in ("left", "right"):
        group = [p for p in panels if p["side"] == side]
        ys, ws, tops, hs = [], [], [], []
        for p in group:
            for x1, y1, x2, y2 in p["boxes"].values():
                if x1 > 4 and x2 < W - 4:                   # not cut by the image border
                    ys.append((y1 + y2) / 2)
                    ws.append(x2 - x1)
                if y2 < config.FRAME_H - 4:
                    tops.append(y1)
                    hs.append(y2 - y1)
        width_model = _robust_fit(np.array(ys), np.array(ws, float), 1)
        height_model = _robust_fit(np.array(tops, float), np.array(hs, float), 2)

        for p in group:
            # small correction per panel: median difference between its real size and the model
            dw = [(b[2] - b[0]) - np.polyval(width_model, (b[1] + b[3]) / 2)
                  for b in p["boxes"].values() if b[0] > 4 and b[2] < W - 4]
            dh = [(b[3] - b[1]) - np.polyval(height_model, b[1])
                  for b in p["boxes"].values() if b[3] < config.FRAME_H - 4]
            dw = float(np.median(dw)) if dw else 0.0
            dh = float(np.median(dh)) if dh else 0.0
            full = {}
            for f, (x1, y1, x2, y2) in p["boxes"].items():
                h = np.polyval(height_model, y1) + dh
                w = np.polyval(width_model, y1 + h / 2) + dw
                if side == "left":
                    full[f] = [int(round(x2 - w)), y1, x2, int(round(y1 + h))]
                else:
                    full[f] = [x1, y1, int(round(x1 + w)), int(round(y1 + h))]
            p["full_boxes"] = full


def load_registry():
    if not config.REGISTRY_FILE.exists():
        return None
    return json.loads(config.REGISTRY_FILE.read_text())


if __name__ == "__main__":
    reg = build_registry()
    print(f"{len(reg['panels'])} panels registered from {reg['n_frames']} frames")
    for p in reg["panels"]:
        print(p["id"], p["side"], "frames", p["first_frame"], "->", p["last_frame"])
