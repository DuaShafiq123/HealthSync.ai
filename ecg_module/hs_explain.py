"""
HealthSync ECG module - "Show where the AI looked" (Grad-CAM).

Grad-CAM (Selvaraju et al., 2017) in simple words:
  1. The model looks at the ECG strip and builds a small map of what it sees (EfficientNet-B0: 10 x 18 squares).
  2. We ask: "if this square changed, how much would the answer (abnormal or normal) change?"
  3. Squares that push the answer the most get a strong glow. The map is made bigger and laid over the ECG.
It uses the same 5 models as the result (H3), on the picture as it is (no TTA), and averages their maps.
It only explains the answer: it does not change the result.
"""
import cv2
import numpy as np
import torch

from ecg_predict import tta_transform


def heatmap(predictor, crop, target="abnormal"):
    """crop = 320x576 RGB uint8 (the ECG grid the AI read). Returns a 0..1 map of the same size."""
    x = tta_transform(0)(crop).unsqueeze(0).to(predictor.device)
    cls = 1 if target == "abnormal" else 0
    maps = []
    for model in predictor.models:
        feats = model.features(x)                           # (1, 1280, 10, 18)
        feats.retain_grad()
        z = torch.flatten(model.pool(feats), 1)
        score = model.head2(z)[0, cls]                     # the Normal / Abnormal answer (dropout is off in eval)
        model.zero_grad()
        score.backward()
        weights = feats.grad.mean(dim=(2, 3), keepdim=True)  # how much each feature matters
        cam = torch.relu((weights * feats).sum(dim=1))[0].detach().cpu().numpy()
        if cam.max() > 0:
            maps.append(cam / cam.max())
    if not maps:
        return np.zeros(crop.shape[:2], np.float32)
    cam = np.mean(maps, axis=0).astype(np.float32)
    cam = cv2.resize(cam, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = cv2.GaussianBlur(cam, (0, 0), 9)
    cam -= cam.min()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(crop, cam, strength=0.65):
    """Soft orange-red glow over the ECG where the map is strong; weak parts stay clear."""
    glow = np.clip((cam - 0.35) / 0.65, 0, 1)[..., None]        # only the top part of the map glows
    colour = np.zeros_like(crop, dtype=np.float32)
    colour[..., 0] = 229                                        # red-orange (RGB)
    colour[..., 1] = 72 + 90 * (1 - glow[..., 0])
    colour[..., 2] = 40
    out = crop.astype(np.float32) * (1 - strength * glow) + colour * (strength * glow)
    return np.clip(out, 0, 255).astype(np.uint8)


def explain(predictor, crop, result):
    """Picture for the app: the ECG with the glow. Normal results show what looked normal to the AI."""
    return explain_with_reason(predictor, crop, result)[0]


def explain_with_reason(predictor, crop, result):
    """Same picture as explain(), plus a short reason in simple words (see focus_reason below)."""
    torch.set_grad_enabled(True)
    cam = heatmap(predictor, crop, "normal" if result == "NORMAL" else "abnormal")
    return overlay(crop, cam), focus_reason(crop, cam, result)


# ------------------------------------------------------------------ "Why here?" (added 6 Dec 2026)
# Grad-CAM can only say WHERE the AI looked, not WHY. So the reason is built from facts we can check:
#   1. which heart line (row) and which part of it the glow is on,
#   2. on a standard 12-lead printout (3 rows of 4 leads + 1 long rhythm strip), which lead that part usually is,
#      and which side of the heart that lead looks at (textbook fact, the same for every ECG),
#   3. a focus check: is the glow on the heart lines, or on blank paper / writing (then the doctor should be careful).
# No sentence is made up by a model; every sentence comes from the table below.

LEAD_GRID = [["I", "aVR", "V1", "V4"],
             ["II", "aVL", "V2", "V5"],
             ["III", "aVF", "V3", "V6"]]
LEAD_VIEW = {
    "I": "the left side of the heart", "aVL": "the upper left side of the heart",
    "V5": "the left side of the heart", "V6": "the left side of the heart",
    "II": "the bottom of the heart", "III": "the bottom of the heart", "aVF": "the bottom of the heart",
    "V1": "the wall between the two sides of the heart", "V2": "the wall between the two sides of the heart",
    "V3": "the front of the heart", "V4": "the front of the heart",
    "aVR": "the upper right side of the heart",
}
PART_NAME = ["the start", "the first middle part", "the second middle part", "the end"]
HOT = 0.6                 # a square counts as "glowing" above this part of the strongest glow
ON_LINE_MIN = 0.5         # less than half of the glow on the heart lines -> warn the doctor


def heart_line_mask(crop):
    """White where the dark heart lines (and dark writing) are. Pink/red grid lines are left out."""
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    mask = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 30)
    red_minus_green = crop[..., 0].astype(int) - crop[..., 1].astype(int)
    mask[red_minus_green > 40] = 0
    return mask


def heart_rows(mask):
    """The heart lines run left to right, so each row of the printout is a band where dark pixels cover
    most of the width. Returns [(top, bottom), ...] from top to bottom (page edges left out)."""
    h = mask.shape[0]
    band = cv2.dilate(mask, np.ones((9, 1), np.uint8))
    cover = np.convolve((band > 0).mean(axis=1), np.ones(5) / 5, "same")
    rows, start = [], None
    for y, c in enumerate(cover):
        if c > 0.45 and start is None:
            start = y
        elif c <= 0.45 and start is not None:
            rows.append((start, y))
            start = None
    if start is not None:
        rows.append((start, h))
    edge = 0.035 * h
    rows = [(a, b) for a, b in rows if b - a >= 4 and a > edge and b < h - edge]
    # More than 4 rows: the extra ones are ruled lines or writing of the report header (top) or footer (bottom).
    # Heart lines have heartbeat spikes (tall, narrow up-down strokes), so drop the end row with the fewest spikes.
    while len(rows) > 4:
        spacing = float(np.median(np.diff([r[0] for r in rows])))
        first, last = spike_count(mask, rows[0], spacing), spike_count(mask, rows[-1], spacing)
        rows = rows[1:] if first <= last else rows[:-1]
    return rows


def spike_count(mask, row, spacing):
    """How many tall, narrow up-down strokes (heartbeats) a row has. Straight lines and writing have almost none."""
    top, bottom = row
    centre, half = (top + bottom) // 2, int(0.45 * spacing)
    window = mask[max(centre - half, 0):centre + half] > 0
    longest = np.zeros(window.shape[1], int)
    current = np.zeros(window.shape[1], int)
    for line in window:                                   # longest unbroken dark run in each column
        current = np.where(line, current + 1, 0)
        longest = np.maximum(longest, current)
    tall = (longest >= max(8, 0.22 * spacing)).astype(int)
    return int((np.diff(np.concatenate([[0], tall])) == 1).sum())


def _spot_text(row_no, n_rows, parts, standard):
    """One sentence about the glow on one heart line. parts = which quarters of the line glow (0-3)."""
    where = f"heart line {row_no + 1} of {n_rows} (from the top), " + " and ".join(PART_NAME[p] for p in parts)
    if not standard:
        return f"Mostly on {where}."
    if row_no == 3:
        return (f"Mostly on {where}. On a standard 12-lead printout this is the long rhythm strip (lead II): "
                "it shows how regular the heartbeat is over 10 seconds.")
    leads = [LEAD_GRID[row_no][p] for p in parts]
    views = []
    for lead in leads:
        if LEAD_VIEW[lead] not in views:
            views.append(LEAD_VIEW[lead])
    name = "lead " + leads[0] if len(leads) == 1 else "leads " + " and ".join(leads)
    verb = "looks" if len(leads) == 1 else "look"
    return (f"Mostly on {where}. On a standard 12-lead printout this is usually {name}, "
            f"which {verb} at {' and '.join(views)}.")


def focus_reason(crop, cam, result):
    """Returns {"lines": [simple sentences], "warning": text or "", "on_line": 0..1}."""
    mask = heart_line_mask(crop)
    hot = cam >= HOT
    if not hot.any():
        return {"lines": ["The AI did not focus on one clear part of this ECG."], "warning": "", "on_line": 0.0}
    rows = heart_rows(mask)
    standard = len(rows) == 4                      # 3 rows of 4 leads + the long rhythm strip
    cols = np.where((mask > 0).mean(axis=0) > 0.02)[0]
    x0, x1 = (int(cols.min()), int(cols.max())) if len(cols) else (0, crop.shape[1] - 1)

    # focus check: how much of the glow sits on the heart-line rows (not on the writing box, margins or shadow)
    in_rows = np.zeros(crop.shape[:2], bool)
    spacing = rows[1][0] - rows[0][0] if len(rows) > 1 else 60
    bands = []
    for top, bottom in rows:
        centre, half = (top + bottom) // 2, 0.45 * spacing
        y_a, y_b = int(max(0, centre - half)), int(min(crop.shape[0], centre + half))
        bands.append((y_a, y_b))
        in_rows[y_a:y_b, x0:x1 + 1] = True
    if not rows:                                  # no rows found: fall back to "near any dark line"
        in_rows = cv2.dilate(mask, np.ones((31, 31), np.uint8)) > 0
    on_line = float((cam * (hot & in_rows)).sum() / max((cam * hot).sum(), 1e-9))

    spots = []                                     # (strength, row, part) for each glowing part
    for r, (y_a, y_b) in enumerate(bands):
        for part in range(4):
            xa = int(x0 + part * (x1 - x0) / 4)
            xb = int(x0 + (part + 1) * (x1 - x0) / 4)
            strength = float((cam[y_a:y_b, xa:xb] * hot[y_a:y_b, xa:xb]).sum())
            if strength > 0:
                spots.append((strength, r, part))
    spots.sort(reverse=True)

    word = "looked normal to the AI" if result == "NORMAL" else "pushed the AI towards its answer"
    lines = [f"The glowing parts are the parts of the ECG that {word}."]
    if spots:
        best = spots[0][0]
        strong = [(r, part) for strength, r, part in spots[:3] if strength >= 0.5 * best]
        shown_rows = []
        for r, part in strong:                     # one sentence per heart line (next parts are joined)
            if r in shown_rows or len(shown_rows) == 2:
                continue
            shown_rows.append(r)
            parts = sorted(p for rr, p in strong if rr == r)
            lines.append(_spot_text(r, len(rows), parts, standard))
        if standard:
            lines.append("Lead names assume the photo was turned the right way (the writing reads normally).")
        else:
            lines.append("This photo does not show the standard 4-row layout, so lead names are not given.")
    else:
        lines.append("The glow is not on any heart line that could be found.")
    lines.append("This shows where the AI looked, not a medical reason. The doctor makes the decision.")

    warning = ""
    if on_line < ON_LINE_MIN:
        warning = ("Focus check: most of the glow is on blank paper, writing or shadow, not on the heart lines. "
                   "Treat this AI answer with extra care, or take a new photo.")
    return {"lines": lines, "warning": warning, "on_line": round(on_line, 2)}
