"""Step 5 - LIVE INSPECTION: what happens on every frame of a new drone flight.

  frame -> detect panels -> ByteTrack IDs -> match each track to a registered panel
        -> classify the panel crop (every N frames) -> accumulate the votes per panel
        -> final state of each panel = average of all its predictions (temporal voting)

Why tracking matters here:
  * one track = one physical panel -> we classify it MANY times while it crosses the
    image and average the results: much more reliable than a single frame;
  * a track is matched to the registry only once, then the ID is reused on every frame.
"""
import json
import time

import cv2
import numpy as np

import config
from classifier import ACTION, COLOR, DamageClassifier
from tracking import PanelTracker, iou


class Inspector:
    def __init__(self, registry, classifier=None, fps=30):
        self.registry = registry
        self.panels = {p["id"]: p for p in registry["panels"]}
        self.clf = classifier or DamageClassifier()
        self.tracker = PanelTracker(fps=fps)
        self.track_to_panel = {}                                  # ByteTrack ID -> registered panel ID
        self.votes = {pid: [] for pid in self.panels}             # list of probability vectors
        self.evidence = {}                                        # pid -> crop of the most damaged view
        self.visible = []                                         # panels on the current frame

    def match(self, box, frame_idx):
        """Find the registered panel that was at the same place at the same moment of the flight."""
        best, best_iou = None, 0.3                               # minimum overlap to accept a match
        for d in (0, -2, 2, -5, 5):                              # small tolerance on timing
            for pid, p in self.panels.items():
                ref = p["boxes"].get(str(frame_idx + d))
                if ref:
                    score = iou(box, ref)
                    if score > best_iou:
                        best, best_iou = pid, score
            if best:
                return best
        return None

    def state(self, pid):
        """Current state of a panel = average of its predictions."""
        if not self.votes[pid]:
            return None, 0.0
        mean = np.mean(self.votes[pid], axis=0)
        k = int(np.argmax(mean))
        label, conf = config.CLASSES[k], float(mean[k])
        if label != "Clean" and conf < config.MIN_CONFIDENCE:       # avoid false alarms
            label = "Uncertain"
        return label, conf

    def process(self, frame, frame_idx):
        boxes, ids = self.tracker.update(frame)
        out = frame.copy()
        fill = frame.copy()                                       # for the transparent colored boxes
        labels = []
        found = {}                                                # panel ID -> box on this frame
        for box, tid in zip(boxes, ids):
            if tid not in self.track_to_panel:
                self.track_to_panel[tid] = self.match(box, frame_idx)
            pid = self.track_to_panel[tid]
            if pid is None:                                       # not in the registry -> unknown
                cv2.rectangle(out, tuple(box[:2]), tuple(box[2:]), (200, 200, 200), 1)
                continue
            # crop = full extent of the panel known from the reference flight
            # (if dirt hides part of the blue surface, the detector box would be too small)
            found[pid] = self.panels[pid]["boxes"].get(str(frame_idx), list(box))
        self.visible = list(found)                                # panels tracked on this frame (for the app)

        # Registry fallback: heavy dust hides the blue color, so the detector can miss a panel.
        # The registry knows where every panel is at this moment of the flight -> we still look there.
        for pid, p in self.panels.items():
            ref = p["boxes"].get(str(frame_idx))
            if pid not in found and ref and ref[3] - ref[1] > 30:
                found[pid] = ref

        # classification every CLASSIFY_EVERY frames, all visible panels in one batch (faster on CPU)
        if frame_idx % config.CLASSIFY_EVERY == 0:
            crops = {pid: frame[y1:y2, x1:x2] for pid, (x1, y1, x2, y2) in found.items() if y2 - y1 > 30}
            if crops:
                clean = config.CLASSES.index("Clean")
                for (pid, crop), probs in zip(crops.items(), self.clf.predict_panels(list(crops.values()))):
                    self.votes[pid].append(probs)
                    if pid not in self.evidence or probs[clean] < self.evidence[pid][0]:
                        self.evidence[pid] = (probs[clean], crop.copy())   # keep the most damaged view

        for pid, (x1, y1, x2, y2) in found.items():
            label, conf = self.state(pid)
            color = COLOR[ACTION[label]] if label else (255, 255, 255)
            if label and label != "Clean":
                cv2.rectangle(fill, (x1, y1), (x2, y2), color, -1)   # damaged panel: colored filling
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            labels.append((f"{pid}  {label or '...'}" + (f" {conf:.0%}" if label else ""), x1, y1, color))

        out = cv2.addWeighted(fill, 0.25, out, 0.75, 0, dst=out) if labels else out
        for text, x, y, color in labels:                          # label = colored tag with black text
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            y = max(y, th + 12)
            cv2.rectangle(out, (x, y - th - 12), (x + tw + 12, y), color, -1)
            cv2.putText(out, text, (x + 6, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        # inspection zone line
        zy = int(config.ZONE_TOP * frame.shape[0])
        cv2.line(out, (0, zy), (frame.shape[1], zy), (255, 255, 0), 2)
        cv2.putText(out, "inspection zone", (12, zy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        return out

    def report(self):
        rows = []
        for pid in self.panels:
            label, conf = self.state(pid)
            rows.append({"panel": pid,
                         "state": label or "Not inspected",
                         "confidence": round(conf, 2),
                         "action": ACTION.get(label, "Re-fly needed"),
                         "n_observations": len(self.votes[pid])})
        return rows


def evaluate(rows, truth):
    """Compare the app's result with the ground truth of a simulated flight."""
    seen = [r for r in rows if r["n_observations"] > 0]
    damaged = [r for r in seen if truth[r["panel"]] != "Clean"]
    clean = [r for r in seen if truth[r["panel"]] == "Clean"]
    return {
        "accuracy": np.mean([r["state"] == truth[r["panel"]] for r in seen]) if seen else 0.0,
        "found": sum(r["action"] != "OK" for r in damaged), "n_damaged": len(damaged),
        "false_alarms": sum(r["action"] in ("Cleaning needed", "Repair needed") for r in clean),
        "n_clean": len(clean),
    }


def save_report(rows, flight):
    folder = config.DATA_DIR / "inspections"
    folder.mkdir(exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    (folder / f"{stamp}.json").write_text(json.dumps({"date": stamp, "video": flight, "panels": rows}, indent=1))
    return stamp


def load_history():
    folder = config.DATA_DIR / "inspections"
    if not folder.exists():
        return []
    return [json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))]
