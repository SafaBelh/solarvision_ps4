"""STEP 0 - PREPARE THE VIDEO: keep only the two middle columns of panels.

The drone video also shows the left and right outer columns (seen from the side,
partially cut by the image border). We only want to inspect the two middle columns,
so we black out everything outside them.

The border of the middle block is a slanted line on each side, and it moves slowly
while the drone flies forward. We measured the two lines on a few key frames
(in 960x540 coordinates) and interpolate them linearly for the frames in between.

Run once (from the project root):  python -m video_tools.clean_video   ->  data/videos/reference_flight.mp4
"""
import cv2
import numpy as np

import config

# frame index -> (left line x at top, left line x at bottom, right line x at top, right line x at bottom)
# coordinates measured on the 960x540 image (top = y 0, bottom = y 540)
KEYFRAMES = {
    0:   (260, -280, 697, 1237),
    291: (304, -123, 727, 1397),
    387: (318, -71, 765, 1467),
}


def borders(frame_idx):
    """Linear interpolation of the two border lines between the closest key frames."""
    keys = sorted(KEYFRAMES)
    frame_idx = min(max(frame_idx, keys[0]), keys[-1])
    for a, b in zip(keys, keys[1:]):
        if a <= frame_idx <= b:
            t = (frame_idx - a) / (b - a)
            return [KEYFRAMES[a][k] * (1 - t) + KEYFRAMES[b][k] * t for k in range(4)]
    return list(KEYFRAMES[keys[-1]])


def keep_mask(frame_idx, w, h):
    """White polygon = the middle block we keep, black = what we remove."""
    sx, sy = w / 960, h / 540
    l_top, l_bot, r_top, r_bot = borders(frame_idx)
    polygon = np.array([[l_top * sx, 0], [r_top * sx, 0], [r_bot * sx, 540 * sy], [l_bot * sx, 540 * sy]], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def main(src=config.ORIGINAL_VIDEO, dst=config.REFERENCE_VIDEO, size=(1920, 1080)):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, size)
        frame[keep_mask(i, *size) == 0] = 0          # black out the outer columns
        out.write(frame)
        i += 1
    out.release()
    print(f"{i} frames written to {dst}")


if __name__ == "__main__":
    main()
