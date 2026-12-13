"""Draw the tracked panel blocks (box + permanent ID) on a drone video.

Uses the boxes saved in the registry (detection + ByteTrack + smoothing), so the ID of
each block stays the same during the whole flight.

Usage:
  python -m video_tools.annotate_video                         # clean reference flight
  python -m video_tools.annotate_video data/flights/day06.mp4  # any flight of the same trajectory
"""
import sys
from pathlib import Path

import cv2

import config
from registry import load_registry

COLORS = {"left": (255, 200, 0), "right": (0, 200, 255)}      # BGR: left column cyan-blue, right column orange


def annotate(src, dst, size=(1920, 1080)):
    reg = load_registry()
    sx, sy = size[0] / config.FRAME_W, size[1] / config.FRAME_H
    cap = cv2.VideoCapture(str(src))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 30, size)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, size)
        visible = 0
        for p in reg["panels"]:
            box = p["boxes"].get(str(i))
            if not box:
                continue
            visible += 1
            x1, y1, x2, y2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
            color = COLORS[p["side"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            (tw, th), _ = cv2.getTextSize(p["id"], cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(frame, (x1, y1), (x1 + tw + 12, y1 + th + 12), color, -1)       # label background
            cv2.putText(frame, p["id"], (x1 + 6, y1 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        zone_y = int(config.ZONE_TOP * size[1])
        cv2.line(frame, (0, zone_y), (size[0], zone_y), (255, 255, 255), 1)
        cv2.putText(frame, "inspection zone", (10, zone_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Frame {i}   Tracked blocks visible: {visible}   Registered: {len(reg['panels'])}",
                    (20, size[1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        out.write(frame)
        i += 1
    out.release()
    print(f"{i} frames written to {dst}")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else config.REFERENCE_VIDEO
    annotate(src, src.with_name(src.stem + "_annotated.mp4"))
