"""Step 2 - TRACKING: give each detected panel an ID that stays the same across frames.

We use ByteTrack (same tracker as the "YOLO + ByteTrack" reference shown in class).
ByteTrack does not care where the boxes come from: here they come from our color detector.
"""
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

import detector


class PanelTracker:
    def __init__(self, fps=30):
        self.tracker = ByteTrackTracker(frame_rate=fps, lost_track_buffer=15,
                                        minimum_consecutive_frames=3, minimum_iou_threshold=0.2)

    def update(self, frame):
        """Detect panels in the frame and return (boxes, track_ids)."""
        boxes = detector.detect_panels(frame)
        dets = sv.Detections(xyxy=boxes,
                             confidence=np.ones(len(boxes)),          # color detector -> confidence 1
                             class_id=np.zeros(len(boxes), dtype=int))
        tracked = self.tracker.update(dets)
        ids = tracked.tracker_id if tracked.tracker_id is not None else []
        keep = [i for i, t in enumerate(ids) if t != -1]                  # -1 = not confirmed yet
        return tracked.xyxy[keep].astype(int), np.asarray(ids)[keep].astype(int)


def iou(a, b):
    """Intersection over Union of two boxes [x1, y1, x2, y2]."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
