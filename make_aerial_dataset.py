"""DOMAIN ADAPTATION DATA - build a small dataset of AERIAL panel crops.

Problem found during testing: the Kaggle images are close-up photos taken from the
ground. Our drone crops (a whole row of panels seen from above) look very different,
so the baseline trained only on Kaggle got only 50 % right on our drone crops: it
missed most of the damage seen from the sky (= domain gap).

Fix: add images that look like our real input to the training set:
  * "Clean"  : real crops of panels from the reference flight (the farm is clean on day 0)
  * damaged  : the same crops with synthetic damage painted on them (video_tools/damage_effects.py)
               bird -> Bird-drop, dirt -> Dusty, crack -> Physical-Damage

To stay honest:
  * the panels damaged in the demo flights (video_tools/make_flights.py, SCENARIO) are NEVER used for damage
  * random patterns (seeds) are different from the demo ones
  * the split train/val/test is done BY PANEL (one panel is never in two splits)

Run once (after registry.py):  python make_aerial_dataset.py
"""
import shutil

import cv2
import numpy as np

import config
from video_tools.damage_effects import CLASS_OF, apply, make_damage
from detector import blue_mask
from video_tools.make_flights import SCENARIO
from registry import load_registry

OUT = config.DATA_DIR / "aerial_dataset"
EVERY = 12          # take one frame out of 12 (consecutive frames are almost identical)
DEMO_PANELS = {pid for plan in SCENARIO.values() for pid in plan}
AMOUNT = {"bird": (4, 16), "dirt": (0.3, 0.75), "crack": (1, 3)}


def split_of(pid):
    n = int(pid[1:])                                   # row number: L07 -> 7
    return "test" if n % 5 == 0 else "val" if n % 5 == 1 else "train"


def random_damage(rng):
    kind = str(rng.choice(list(AMOUNT)))
    lo, hi = AMOUNT[kind]
    amount = int(rng.integers(lo, hi + 1)) if kind != "dirt" else float(rng.uniform(lo, hi))
    return kind, make_damage(kind, int(rng.integers(10**6, 10**7)), amount)   # seeds never used in the demo


def main():
    reg = load_registry()
    if OUT.exists():
        shutil.rmtree(OUT)
    rng = np.random.default_rng(123)
    cap = cv2.VideoCapture(str(config.REFERENCE_VIDEO))
    i, count = 0, {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % EVERY == 0:
            frame = cv2.resize(frame, (config.FRAME_W, config.FRAME_H))
            surface = blue_mask(frame).astype(np.float32) / 255
            for p in reg["panels"]:
                box = p["boxes"].get(str(i))
                if not box or box[3] - box[1] < 30:
                    continue
                x1, y1, x2, y2 = box
                samples = [("Clean", frame[y1:y2, x1:x2].copy())] if (i // EVERY) % 2 == 0 else []
                if p["id"] not in DEMO_PANELS:                    # never the demo panels
                    kind, dmg = random_damage(rng)
                    damaged = frame.copy()
                    apply(damaged, p["full_boxes"][str(i)], dmg, surface)
                    samples.append((CLASS_OF[kind], damaged[y1:y2, x1:x2]))
                for cls, img in samples:
                    folder = OUT / split_of(p["id"]) / cls
                    folder.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(folder / f"{p['id']}_f{i}.jpg"), img)
                    count[cls] = count.get(cls, 0) + 1
        i += 1
    print("Aerial samples per class:", count)


if __name__ == "__main__":
    main()
