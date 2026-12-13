"""Step 1 - DETECTION: find the panel blocks (rows) in a frame.

Method (classical computer vision, no training needed):
  1. convert the frame to HSV (color is easier to threshold than in BGR)
  2. keep only "blue" pixels -> binary mask
  3. morphology: CLOSE fills the white lines between cells, OPEN removes noise
  4. contours -> bounding boxes
  5. fix the boxes with 3 simple rules:
     a. a blob crossing the central aisle (left + right rows touching) is cut at the aisle
     b. a blob containing two rows (far rows almost touch) is cut at the horizontal line
        with the fewest blue pixels
     c. two pieces of the same row (a darker module breaks the row) are merged back
  6. keep only boxes with a panel-like size/shape inside the inspection zone
     (and not much thinner than a row should be at that height: perspective rule)
"""
import cv2
import numpy as np

import config


def raw_blue_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, config.BLUE_LOW, config.BLUE_HIGH)


def blue_mask(frame):
    mask = raw_blue_mask(frame)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    return mask


def aisle_x(mask, y1, y2):
    """x position of the central aisle around rows y1..y2.
    We look at a TALL band (several rows): the aisle is empty in every row, while a dark
    module only makes a hole in one row."""
    H, W = mask.shape
    h = y2 - y1
    band = mask[max(0, y1 - 2 * h):min(H, y2 + 2 * h), int(0.35 * W):int(0.75 * W)]
    blue_per_column = np.convolve(band.sum(axis=0), np.ones(9) / 9, mode="same")   # smooth
    return int(0.35 * W) + int(np.argmin(blue_per_column))


def split_at_aisle(mask, box):
    """Rule a: a box that goes over the aisle is cut in two at the aisle."""
    x1, y1, x2, y2 = box
    cut = aisle_x(mask, y1, y2)
    if x1 + 20 < cut < x2 - 20:
        return [[x1, y1, cut, y2], [cut, y1, x2, y2]]
    return [box]


def split_two_rows(mask, box):
    """Rule b: if a horizontal line in the middle of the box is almost empty of blue,
    the box contains two rows -> cut it there.
    (uses the RAW mask: the closing of step 3 partly fills the thin gap between far rows)"""
    x1, y1, x2, y2 = box
    h = y2 - y1
    if h < 20:
        return [box]
    blue_per_line = mask[y1:y2, x1:x2].mean(axis=1) / 255          # fraction of blue on each line
    lo, hi = int(0.25 * h), int(0.75 * h)
    k = lo + int(np.argmin(blue_per_line[lo:hi]))
    if blue_per_line[k] < 0.35 * np.median(blue_per_line):
        return split_two_rows(mask, [x1, y1, x2, y1 + k]) + split_two_rows(mask, [x1, y1 + k + 1, x2, y2])
    return [box]


def tighten(mask, box):
    """Shrink the box horizontally to the columns that really contain blue
    (after a cut, each piece still has the width of the old merged box)."""
    x1, y1, x2, y2 = box
    cols = np.where(mask[y1:y2, x1:x2].mean(axis=0) > 0.3 * 255)[0]
    if len(cols) == 0:
        return box
    return [x1 + int(cols[0]), y1, x1 + int(cols[-1]) + 1, y2]


def merge_same_row(mask, boxes):
    """Rule c: two pieces at the same height, on the same side of the aisle = one row."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a[3], b[3]) - max(a[1], b[1])
                if overlap < 0.6 * min(a[3] - a[1], b[3] - b[1]):
                    continue                                          # not the same row
                cut = aisle_x(mask, min(a[1], b[1]), max(a[3], b[3]))
                same_side = (max(a[2], b[2]) <= cut + 10) or (min(a[0], b[0]) >= cut - 10)
                if same_side:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def detect_panels(frame):
    """Return an array of boxes [x1, y1, x2, y2] (one per panel row)."""
    raw = raw_blue_mask(frame)
    mask = blue_mask(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < config.MIN_AREA / 2:                   # tiny blob: noise
            continue
        for piece in split_at_aisle(mask, [x, y, x + w, y + h]):
            boxes += [tighten(raw, b) for b in split_two_rows(raw, piece)]
    boxes = merge_same_row(mask, boxes)

    zone_top = config.ZONE_TOP * frame.shape[0]
    keep = []
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, max(1, y2 - y1)
        if w * h < config.MIN_AREA or w / h < config.MIN_ASPECT or y1 < zone_top:
            continue
        if h < 0.10 * y1:        # perspective: rows get taller lower in the image. Much thinner
            continue             # than expected = piece of a row cut by the image border

        keep.append([x1, y1, x2, y2])
    return np.array(keep, dtype=float).reshape(-1, 4)
