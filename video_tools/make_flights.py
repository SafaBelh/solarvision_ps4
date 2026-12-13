"""DEMO FLIGHTS - simulate the drone flights of day 3, day 6 and day 9.

The drone flies the same trajectory every 3 days. We only have one real video (day 0,
clean farm), so we create the next flights by adding realistic damage on some panels
(damage_effects.py). The damage follows each panel thanks to the FULL boxes of the registry
(whole panel, even the part outside the image -> the damage stays glued to the panel).

Story of the farm:
  day 3 : first bird droppings, light dust
  day 6 : more droppings, dust gets heavier, one panel is broken (hail / impact)
  day 9 : maintenance has cleaned L04, R04 and L07 ; the broken panel R08 got worse,
          a new panel is broken, new dust and droppings elsewhere

For every flight we also save the GROUND TRUTH (real state of each panel), used to
measure the accuracy of the app.

Run once (after registry.py, from the project root):  python -m video_tools.make_flights
"""
import json

import cv2
import numpy as np

import config
from video_tools.damage_effects import CLASS_OF, apply, make_damage
from detector import blue_mask
from registry import load_registry

# day -> {panel: (damage kind, amount)}   amount = number of droppings / dirt intensity / impacts
SCENARIO = {
    3: {"L04": ("bird", 5), "R11": ("bird", 8), "R04": ("dirt", 0.4), "L07": ("dirt", 0.35)},
    6: {"L04": ("bird", 12), "R11": ("bird", 14), "R05": ("bird", 6),
        "R04": ("dirt", 0.7), "L07": ("dirt", 0.6), "L09": ("dirt", 0.4), "R08": ("crack", 1)},
    9: {"R11": ("bird", 16), "R05": ("bird", 10), "L16": ("bird", 7),
        "L09": ("dirt", 0.7), "R13": ("dirt", 0.45), "R08": ("crack", 2), "L13": ("crack", 1)},
}
OUT_SIZE = (config.FRAME_W, config.FRAME_H)


def seed_of(pid, kind):
    """Same panel + same kind of damage -> same seed -> the damage persists and grows."""
    side = 0 if pid[0] == "L" else 5000
    return side + int(pid[1:]) * 100 + ["bird", "dirt", "crack"].index(kind)


def make_flight(day, plan, reg):
    panels = {p["id"]: p for p in reg["panels"]}
    damages = {pid: make_damage(kind, seed_of(pid, kind), amount) for pid, (kind, amount) in plan.items()}
    sx, sy = OUT_SIZE[0] / config.FRAME_W, OUT_SIZE[1] / config.FRAME_H

    cap = cv2.VideoCapture(str(config.REFERENCE_VIDEO))
    path = config.FLIGHTS_DIR / f"day{day:02d}.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 30, OUT_SIZE)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, OUT_SIZE)
        # panel surface (blue pixels) computed on the clean frame: damage never goes on the ground
        surface = cv2.resize(blue_mask(cv2.resize(frame, (config.FRAME_W, config.FRAME_H))), OUT_SIZE,
                             interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255
        for pid, dmg in damages.items():
            box = panels[pid]["full_boxes"].get(str(i))           # whole panel, even outside the image
            if box:
                full = [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]
                apply(frame, full, dmg, surface)
        out.write(frame)
        i += 1
    out.release()

    truth = {pid: "Clean" for pid in panels}
    truth.update({pid: CLASS_OF[kind] for pid, (kind, _) in plan.items()})
    (config.FLIGHTS_DIR / f"day{day:02d}_truth.json").write_text(json.dumps(truth, indent=1))
    print(f"day {day}: {path.name} ({i} frames), damaged panels: {plan}")


def main():
    config.FLIGHTS_DIR.mkdir(exist_ok=True)
    reg = load_registry()
    truth0 = {p["id"]: "Clean" for p in reg["panels"]}            # day 0 = reference, all clean
    (config.FLIGHTS_DIR / "day00_truth.json").write_text(json.dumps(truth0, indent=1))
    for day, plan in SCENARIO.items():
        make_flight(day, plan, reg)


if __name__ == "__main__":
    main()
