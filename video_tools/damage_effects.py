"""Realistic synthetic damage drawn on solar panels (used to create the demo flights).

Each damage is drawn ONCE on a flat "canvas" that represents one panel row
(CANVAS_W x CANVAS_H). In every video frame the canvas is resized to the panel's box,
so the damage follows the panel, grows with perspective and never flickers.

A damage = (color image, alpha image).  alpha = how much it covers the panel (0..1).
Same seed -> same damage, so a panel keeps the same bird droppings from one flight to
the next, and we can make them grow (more droppings, heavier dirt, more cracks).
"""
import cv2
import numpy as np

CANVAS_W, CANVAS_H = 1200, 180


def _smooth_noise(rng, cells_y, cells_x):
    """Random values on a coarse grid, enlarged with cubic interpolation = natural-looking patches."""
    small = rng.random((cells_y, cells_x)).astype(np.float32)
    return cv2.resize(small, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_CUBIC)


def dirt(seed, intensity):
    """Dust / soiling. intensity 0..1 (0.3 light dust, 0.7 very dirty)."""
    rng = np.random.default_rng(seed)
    field = 0.55 * _smooth_noise(rng, 3, 18) + 0.3 * _smooth_noise(rng, 8, 50) + 0.15 * _smooth_noise(rng, 30, 200)
    field = (field - field.min()) / (field.max() - field.min())
    rows = np.linspace(0, 1, CANVAS_H, dtype=np.float32)[:, None]
    gravity = 0.45 + 0.55 * rows ** 2                     # dirt slides down: more on the lower edge
    mud_line = np.exp(-(1 - rows) * CANVAS_H / 10)        # thin dark band along the bottom edge
    patches = np.clip((field - 0.35) / 0.4, 0, 1)        # dirty patches + cleaner zones
    alpha = np.clip(intensity * (0.35 + 1.3 * patches * gravity + 0.8 * mud_line), 0, 0.9)

    grain = rng.normal(0, 14, (CANVAS_H, CANVAS_W, 1)).astype(np.float32)
    tint = _smooth_noise(rng, 5, 30)[..., None] * np.float32([20, 30, 40])
    color = np.float32([95, 130, 165]) + grain + tint       # BGR: sandy brown dust
    return np.clip(color, 0, 255), alpha


def bird_drops(seed, count):
    """`count` bird droppings. Drop number k is always the same for a given seed,
    so going from 5 to 12 droppings keeps the first 5 and adds 7 new ones."""
    rng = np.random.default_rng(seed)
    blob = np.zeros((CANVAS_H, CANVAS_W), np.float32)
    core = np.zeros((CANVAS_H, CANVAS_W), np.float32)
    for _ in range(count):
        cx, cy = rng.uniform(0.03, 0.97) * CANVAS_W, rng.uniform(0.12, 0.88) * CANVAS_H
        r = rng.uniform(0.05, 0.11) * CANVAS_H
        for _ in range(rng.integers(3, 7)):                # irregular shape = overlapping ellipses
            ox, oy = rng.normal(0, r * 0.45, 2)
            axes = (max(2, int(r * rng.uniform(0.5, 1.0))), max(2, int(r * rng.uniform(0.35, 0.75))))
            cv2.ellipse(blob, (int(cx + ox), int(cy + oy)), axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        for _ in range(rng.integers(3, 9)):                # small splatter dots around
            d, a = r * rng.uniform(1.1, 2.4), rng.uniform(0, 2 * np.pi)
            cv2.circle(blob, (int(cx + d * np.cos(a)), int(cy + d * np.sin(a))),
                       max(1, int(r * rng.uniform(0.08, 0.22))), 1.0, -1)
        cv2.circle(core, (int(cx + rng.normal(0, r * 0.2)), int(cy + rng.normal(0, r * 0.2))),
                   max(1, int(r * rng.uniform(0.2, 0.4))), 1.0, -1)   # darker centre
    alpha = cv2.GaussianBlur(blob, (0, 0), 1.5) * 0.95
    core = cv2.GaussianBlur(core * blob, (0, 0), 1.5)[..., None]
    white = np.float32([222, 230, 232]) + rng.normal(0, 6, (CANVAS_H, CANVAS_W, 1)).astype(np.float32)
    color = white * (1 - 0.6 * core) + np.float32([120, 135, 140]) * 0.6 * core   # greyish centre
    return np.clip(color, 0, 255), np.clip(alpha, 0, 1)


def cracks(seed, impacts):
    """Broken glass: `impacts` impact points, each with branching radial cracks
    and a 'spider web' of rings around it."""
    rng = np.random.default_rng(seed)
    light = np.zeros((CANVAS_H, CANVAS_W), np.uint8)     # bright crack lines
    shadow = np.zeros((CANVAS_H, CANVAS_W), np.uint8)    # thin dark edge next to each line
    crushed = np.zeros((CANVAS_H, CANVAS_W), np.float32)
    burn = np.zeros((CANVAS_H, CANVAS_W), np.float32)

    def line(p, q, t=2):
        p, q = tuple(int(v) for v in p), tuple(int(v) for v in q)
        cv2.line(shadow, (p[0] + 2, p[1] + 2), (q[0] + 2, q[1] + 2), 255, t, cv2.LINE_AA)
        cv2.line(light, p, q, 255, t, cv2.LINE_AA)

    for _ in range(impacts):
        cx, cy = rng.uniform(0.1, 0.9) * CANVAS_W, rng.uniform(0.3, 0.7) * CANVAS_H
        n = int(rng.integers(12, 18))
        radials = []
        for k in range(n):                               # radial cracks = jittered random walks
            ang = 2 * np.pi * k / n + rng.normal(0, 0.2)
            length = CANVAS_H * rng.uniform(0.45, 1.3)
            pts, x, y = [(cx, cy)], cx, cy
            for _ in range(10):
                ang += rng.normal(0, 0.18)
                x, y = x + length / 10 * np.cos(ang), y + length / 10 * np.sin(ang)
                line(pts[-1], (x, y))
                pts.append((x, y))
                if rng.random() < 0.2:                   # small side branch
                    b = ang + rng.choice([-1, 1]) * rng.uniform(0.4, 1.0)
                    bl = length * rng.uniform(0.1, 0.25)
                    line((x, y), (x + bl * np.cos(b), y + bl * np.sin(b)), 1)
            radials.append(pts)
        for ring in (1, 2, 3, 5, 7):                           # concentric "spider web" segments
            for k in range(n):
                if rng.random() < 0.75:
                    line(radials[k][ring], radials[(k + 1) % n][ring], 1)
        cv2.circle(crushed, (int(cx), int(cy)), int(CANVAS_H * 0.09), 1.0, -1)   # crushed glass at impact
        cv2.ellipse(burn, (int(cx), int(cy)), (int(CANVAS_H * 0.9), int(CANVAS_H * 0.45)),
                    rng.uniform(-20, 20), 0, 360, 1.0, -1)                    # darkened broken cells

    light_a = light.astype(np.float32) / 255
    shadow_a = shadow.astype(np.float32) / 255 * (1 - light_a)
    crushed = cv2.GaussianBlur(crushed, (0, 0), 3)
    burn = cv2.GaussianBlur(burn, (0, 0), 12) * 0.35
    alpha = np.clip(0.9 * light_a + 0.45 * shadow_a + 0.7 * crushed + burn, 0, 1)
    bright = np.float32([225, 232, 235])
    dark = np.float32([40, 45, 55])
    w_light = (0.9 * light_a + 0.7 * crushed)[..., None]
    w_dark = (0.45 * shadow_a + burn)[..., None]
    color = (bright * w_light + dark * w_dark) / np.maximum(w_light + w_dark, 1e-6)
    return color.astype(np.float32), alpha


MAKERS = {"bird": bird_drops, "dirt": dirt, "crack": cracks}
CLASS_OF = {"bird": "Bird-drop", "dirt": "Dusty", "crack": "Physical-Damage"}


def make_damage(kind, seed, amount):
    return MAKERS[kind](seed, amount)


def apply(frame, full_box, damage, surface=None):
    """Blend a damage onto the panel whose FULL box (may go outside the image) is given.
    The canvas is stretched to the whole physical panel, then only the visible part is
    drawn: so the damage stays glued to the same place of the panel while it moves.
    surface = mask of the panel surface (1 = panel, 0 = ground): damage only goes on the panel."""
    color, alpha = damage
    X1, Y1, X2, Y2 = full_box
    if X2 - X1 < 3 or Y2 - Y1 < 3:
        return
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = max(X1, 0), max(Y1, 0), min(X2, W), min(Y2, H)       # visible part
    if x2 <= x1 or y2 <= y1:
        return
    c = cv2.resize(color, (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_AREA)[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    a = cv2.resize(alpha, (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_AREA)[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    if surface is not None:
        a = a * surface[y1:y2, x1:x2]
    a = a[..., None]
    roi = frame[y1:y2, x1:x2]
    roi[:] = np.clip(roi.astype(np.float32) * (1 - a) + c * a, 0, 255).astype(np.uint8)
