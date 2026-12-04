"""
HealthSync ECG photo module: run the trained model on phone photos of paper ECGs.

Same steps as the training notebooks (Part D/F/G/H):
    photo -> turn upright (phone rotation flag + optional extra turn) -> grid crop (D22)
    -> resize to 576 x 320 -> the 5 fold models -> average.

Decision rules (D10, D19, D25):
    - Abnormal if the averaged "abnormal" probability >= the cut-off chosen on VALIDATION data
      (results/partg_cutoff.json for Part G).
    - RETAKE if the ECG grid can not be found in the photo, or the ECG lines are not clear (blurry, D38).
    - NOT SURE if the abnormal probability is inside the not-sure zone (D28 file for the model in use, e.g.
      results/parth3_notsure_zone.json). Without that file, the old D10 rule is used (probability 0.40 to 0.60).
    - Several photos of the same ECG: the photos with a grid are averaged (D32).

This is a screening aid for a student project, NOT a diagnosis.

Command line:
    python ecg_module/ecg_predict.py photo1.jpg [photo2.jpg ...] [--rotate 90] [--fold 2] [--tta]
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageOps
from torchvision.models import efficientnet_b0

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_H, IMG_W = 320, 576
MAX_SIDE = 2600                 # the notebooks read big phone photos at about this size
CLASSES = ["Normal", "MI", "HB", "PMI"]
CLASS_NAMES = {"Normal": "Normal", "MI": "Myocardial Infarction", "HB": "Abnormal Heartbeat", "PMI": "History of MI"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RETAKE_BELOW = 0.60             # D10: less than 60% sure -> ask for a new photo
TTA_VERSIONS = 5
CLOSE_CALL = 0.05               # D27: top two abnormal groups closer than this -> name both


# ---------------------------------------------------------------- model (same as the notebooks)
class TwoAnswerNet(nn.Module):
    """EfficientNet-B0 with two outputs: 4 groups (Normal, MI, HB, PMI) and Normal/Abnormal."""
    def __init__(self):
        super().__init__()
        base = efficientnet_b0(weights=None)
        self.features, self.pool = base.features, base.avgpool
        n = base.classifier[1].in_features
        self.dropout = nn.Dropout(0.2)
        self.head4 = nn.Linear(n, len(CLASSES))
        self.head2 = nn.Linear(n, 2)

    def forward(self, x):
        z = self.dropout(torch.flatten(self.pool(self.features(x)), 1))
        return self.head4(z), self.head2(z)


# ---------------------------------------------------------------- grid crop (D22, same code as the notebooks)
def find_grid_box(img, work_width=1200):
    """Find the ECG grid in a picture. Returns (x0, y0, x1, y1) in the original picture, or None."""
    h0, w0 = img.shape[:2]
    s = work_width / w0
    small = cv2.resize(img, (work_width, max(1, int(h0 * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    H, W = gray.shape
    background = cv2.blur(gray, (31, 31))
    dark = ((background - gray) > 4).astype(np.uint8)
    thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    thin = dark & (1 - thick)
    h_joined = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    v_joined = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9)))
    h_joined = cv2.dilate(h_joined, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    v_joined = cv2.dilate(v_joined, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    horizontal = cv2.morphologyEx(h_joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (W // 20, 1)))
    vertical = cv2.morphologyEx(v_joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, H // 20)))
    near_h = cv2.dilate(horizontal, np.ones((15, 15), np.uint8))
    near_v = cv2.dilate(vertical, np.ones((15, 15), np.uint8))
    both = cv2.morphologyEx(near_h & near_v, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(both)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, :4]
    if w * h < 0.15 * W * H or w < 0.4 * W:
        return None
    grid = (near_h & near_v)[y:y + h, x:x + w]
    rows = np.where(grid.mean(1) > 0.5)[0]
    cols = np.where(grid.mean(0) > 0.5)[0]
    if len(rows) > 0.3 * h and len(cols) > 0.3 * w:
        y, h = y + rows[0], rows[-1] - rows[0] + 1
        x, w = x + cols[0], cols[-1] - cols[0] + 1
    return int(x / s), int(y / s), int((x + w) / s), int((y + h) / s)


def find_paper_box(img, work_width=800):
    """Find the white ECG paper on a darker table. Returns (x0, y0, x1, y1) or None.
    Returns None when the bright part is almost the whole picture (no table seen)."""
    h0, w0 = img.shape[:2]
    s = work_width / w0
    small = cv2.resize(img, (work_width, max(1, int(h0 * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    _, bright = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, :4]
    H, W = gray.shape
    if w * h < 0.25 * W * H or w * h > 0.97 * W * H:
        return None
    return int(x / s), int(y / s), int((x + w) / s), int((y + h) / s)


WHOLE_PHOTO = 0.92   # a grid box this big means the table/background was taken as grid too


def crop_grid(img):
    """Cut out the ECG grid. If it can not be found, return the whole picture (and found=False).

    Step 1 is the same grid finder as the notebooks (D22), so photos where it already worked
    give exactly the same crop as in training. Only when it fails (no box, or a box covering
    almost the whole photo, e.g. a white page on a dark table) do we first find the paper,
    then look for the grid inside the paper (D27)."""
    H, W = img.shape[:2]
    box = find_grid_box(img)
    if box is not None and (box[2] - box[0]) * (box[3] - box[1]) < WHOLE_PHOTO * W * H:
        x0, y0, x1, y1 = box
        return img[y0:y1, x0:x1], True
    paper = find_paper_box(img)
    if paper is None:
        if box is None:
            return img, False
        x0, y0, x1, y1 = box
        return img[y0:y1, x0:x1], True
    px0, py0, px1, py1 = paper
    sheet = img[py0:py1, px0:px1]
    inner = find_grid_box(sheet)
    if inner is None:
        return sheet, True
    x0, y0, x1, y1 = inner
    return sheet[y0:y1, x0:x1], True


# ---------------------------------------------------------------- preparing a photo
def load_photo(path_or_file, rotate=0):
    """Read a photo, apply the phone's rotation flag, then turn it `rotate` degrees clockwise."""
    im = ImageOps.exif_transpose(Image.open(path_or_file)).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    if rotate % 360:
        im = im.rotate(-rotate, expand=True)          # PIL turns anti-clockwise, so use minus for clockwise
    return np.asarray(im)


def looks_like_no_ecg(img_rgb):
    """D32 app-only check: the D22 grid box is missing or covers almost the whole photo AND no white paper is found.
    This happened for a random-noise picture but for none of 120 real ECG pictures (our 80 test photos, the raw
    iPhone photos, the doctor's photos, the WhatsApp photo and the Mendeley prints), so such a picture is sent back
    as RETAKE instead of being read by the model. crop_grid itself is unchanged (same as the notebooks)."""
    H, W = img_rgb.shape[:2]
    box = find_grid_box(img_rgb)
    whole = box is None or (box[2] - box[0]) * (box[3] - box[1]) >= WHOLE_PHOTO * W * H
    return whole and find_paper_box(img_rgb) is None


MIN_PAPER_SHARE = 0.20   # D33: lowest of 133 real ECG pictures 0.275 (a dark doctor photo); with D32 this stops 42 of 47 non-ECG pictures


def paper_share(crop_rgb):
    """D33: share of the cut-out grid that looks like ECG paper (light and not very colourful)."""
    hsv = cv2.cvtColor(cv2.resize(crop_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    return float(((hsv[..., 2] > 150) & (hsv[..., 1] < 90)).mean())


MIN_SHARPNESS = 150      # D38: lowest of 186 real ECG pictures 420 (a test photo); the blurry photo of a phone screen 38


def sharpness(crop_rgb):
    """D38: how sharp the ECG lines are (variance of the Laplacian on the 320x576 crop, grey).
    Blurry, far-away or faint pictures (e.g. a photo of a phone screen) get a low value."""
    grey = cv2.cvtColor(cv2.resize(crop_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey.astype(np.float32), cv2.CV_32F).var())


def photo_check(img_rgb):
    """Grid crop and resize, as in the notebooks, plus the app-only photo checks.
    Returns (crop 320x576 RGB, usable, problem) with problem "" (usable), "not_ecg" (D32, D34: not an ECG photo
    or no grid) or "blurry" (D38: the ECG lines are not clear). The model is never asked about an unusable photo."""
    grid, found = crop_grid(img_rgb)
    crop = cv2.resize(grid, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    if not found or looks_like_no_ecg(img_rgb) or paper_share(grid) < MIN_PAPER_SHARE:
        return crop, False, "not_ecg"
    if sharpness(crop) < MIN_SHARPNESS:
        return crop, False, "blurry"
    return crop, True, ""


def prepare(img_rgb):
    """Returns (crop 320x576 RGB, usable). usable is False when the picture does not look like an ECG photo
    (D32, D34) or its ECG lines are not clear (D38): then the app asks for a new photo instead of giving an answer."""
    crop, usable, _ = photo_check(img_rgb)
    return crop, usable


RETAKE_MESSAGES = {
    "not_ecg": "This does not look like a photo of a paper ECG, or the ECG grid was not found. "
               "Please take a new photo of the ECG paper: paper flat, good light, phone held sideways, "
               "the whole grid in the picture.",
    "blurry": "The ECG lines in this photo are not clear enough to read (the photo is blurry, taken from too far, "
              "or is a photo of a screen). Please take a new, sharp photo of the ECG paper itself: paper flat, "
              "good light, phone held steady and close, the whole grid in the picture.",
}


def tta_transform(version):
    """Same fixed small changes as the Part H notebook. Version 0 = the picture as it is."""
    def f(img):
        pil = T.functional.to_pil_image(img)
        if version == 1:
            pil = T.functional.affine(pil, angle=0, translate=(0, 0), scale=0.95, shear=0, fill=255)
        elif version == 2:
            pil = T.functional.affine(pil, angle=0, translate=(0, 0), scale=1.05, shear=0, fill=255)
        elif version == 3:
            pil = T.functional.affine(pil, angle=2, translate=(0, 0), scale=1.0, shear=0, fill=255)
        elif version == 4:
            pil = T.functional.adjust_brightness(pil, 0.85)
        return T.functional.normalize(T.functional.to_tensor(pil), MEAN, STD)
    return f


# ---------------------------------------------------------------- the predictor
def read_cutoff(path, model_name):
    """Works with the Part G file ({"Part F": x, "Part G": y}) and the Part H file
    ({"cutoff": {...}, "chosen_on_validation": name, "tta_versions": n})."""
    d = json.load(open(path))
    if "cutoff" in d:
        name = d.get("chosen_on_validation", model_name)
        return float(d["cutoff"][name]), int(d.get("tta_versions", 1)) > 1, name
    return float(d[model_name]), False, model_name


def read_zone(path, cutoff):
    """D28: the not-sure zone chosen on validation (notebook ecg_part_g_notsure_zone.ipynb).
    Returns (low, high), or None when the file is missing or belongs to another cut-off."""
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    if abs(float(d["cutoff"]) - cutoff) > 1e-6 or not (d["low"] <= cutoff <= d["high"]):
        print(f"WARNING: {path} does not match the cut-off {cutoff:.4f}; using the old 40%-60% rule.")
        return None
    return float(d["low"]), float(d["high"])


class ECGPredictor:
    # Final model: Part H3 + TTA (D36). Older models: prefix="ecg_parth2" + results/parth2_cutoff.json (H2, D30),
    # prefix="ecg_parth1" + results/parth1_cutoff.json (H1),
    # or prefix="ecg_partg" + results/partg_cutoff.json + model_name="Part G" (Part G).
    def __init__(self, models_dir=os.path.join(HERE, "models"), prefix="ecg_parth3",
                 cutoff_json=os.path.join(HERE, "results", "parth3_cutoff.json"), model_name="Part H + TTA",
                 folds=None, tta=None, device="cpu",
                 zone_json=os.path.join(HERE, "results", "parth3_notsure_zone.json")):
        self.cutoff, tta_from_file, self.model_name = read_cutoff(cutoff_json, model_name)
        self.tta = tta_from_file if tta is None else tta
        self.zone = read_zone(zone_json, self.cutoff)
        self.device = device
        files = sorted(glob.glob(os.path.join(models_dir, f"{prefix}_fold*.pt")))
        if folds is not None:
            files = [f for f in files if int(f.rsplit("fold", 1)[1].split(".")[0]) in folds]
        if not files:
            raise FileNotFoundError(f"No {prefix}_fold*.pt files in {models_dir}")
        self.model_files = files
        self.models = []
        for f in files:
            m = TwoAnswerNet()
            m.load_state_dict(torch.load(f, map_location="cpu"))
            self.models.append(m.to(device).eval())

    @torch.no_grad()
    def predict_crop(self, crop):
        """crop = 320x576 RGB uint8 (already grid-cropped). Returns (p_abnormal, p4 of the 4 groups)."""
        versions = range(TTA_VERSIONS) if self.tta else [0]
        x = torch.stack([tta_transform(v)(crop) for v in versions]).to(self.device)
        p2, p4 = [], []
        for m in self.models:                          # average over the fold models (and the TTA versions)
            o4, o2 = m(x)
            p2.append(torch.softmax(o2.float(), 1)[:, 1].mean().item())
            p4.append(torch.softmax(o4.float(), 1).mean(0).cpu().numpy())
        return float(np.mean(p2)), np.mean(p4, axis=0)

    def not_sure(self, p):
        """D28 zone from validation if the file is there, otherwise the old D10 rule (40% to 60%)."""
        if self.zone is not None:
            return self.zone[0] <= p < self.zone[1]
        return max(p, 1 - p) < RETAKE_BELOW

    def not_sure_text(self, p):
        if self.zone is not None:
            return f"chance of abnormal {p:.0%} is in the not-sure zone {self.zone[0]:.0%} to {self.zone[1]:.0%}"
        return f"model only {max(p, 1 - p):.0%} sure"

    def predict_photo(self, img_rgb):
        crop, found, problem = photo_check(img_rgb)
        p, p4 = self.predict_crop(crop)
        unsure = self.not_sure(p)
        retake = not found                          # a new photo is needed: not an ECG / no grid, or blurry (D38)
        reason = ({"not_ecg": "not an ECG photo, or ECG grid not found",
                   "blurry": "ECG lines not clear (blurry photo)"}[problem] if not found
                  else (self.not_sure_text(p) if unsure else ""))
        return {"p_abnormal": p, "p4": p4, "grid_found": found, "retake": retake, "unsure": unsure,
                "reason": reason, "problem": problem, "crop": crop}

    def decide(self, photo_results):
        """Combine one or more photos of the SAME ECG into one answer (D32).
        RETAKE: the ECG grid was not found in any photo. Otherwise the photos with a grid are averaged;
        NOT SURE: the average is in the not-sure zone (the numbers are still shown); else NORMAL or ABNORMAL."""
        good = [r for r in photo_results if r["grid_found"]]
        if not good:
            blurry = any(r.get("problem") == "blurry" for r in photo_results)
            return {"result": "RETAKE", "n_used": 0,
                    "message": RETAKE_MESSAGES["blurry" if blurry else "not_ecg"]}
        p = float(np.mean([r["p_abnormal"] for r in good]))
        p4 = np.mean([r["p4"] for r in good], axis=0)
        groups = {CLASS_NAMES[c]: float(v) for c, v in zip(CLASSES, p4)}
        if self.not_sure(p):
            return {"result": "NOT SURE", "p_abnormal": p, "cutoff": self.cutoff, "n_used": len(good), "groups": groups,
                    "message": "The model is not sure about this ECG. Please show it to a doctor. "
                               "A second, clearer photo of the same ECG may also help."}
        abnormal = p >= (self.zone[1] if self.zone is not None else self.cutoff)
        out = {"result": "ABNORMAL" if abnormal else "NORMAL", "p_abnormal": p, "cutoff": self.cutoff,
               "n_used": len(good), "groups": groups}
        if abnormal:
            order = 1 + np.argsort(p4[1:])[::-1]       # MI / HB / PMI, most likely first
            first, second = CLASS_NAMES[CLASSES[order[0]]], CLASS_NAMES[CLASSES[order[1]]]
            out["close_call"] = bool(p4[order[0]] - p4[order[1]] < CLOSE_CALL)
            out["likely_group"] = f"{first} or {second} (too close to tell)" if out["close_call"] else first
            out["message"] = "Signs of a possible heart problem. Please show this ECG to a doctor."
        else:
            out["message"] = "No clear sign of a problem was found. This is not a diagnosis."
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+", help="one or more photos of the SAME ECG")
    ap.add_argument("--rotate", type=int, default=0, help="extra clockwise turn in degrees: 0, 90, 180 or 270")
    ap.add_argument("--fold", type=int, default=None, help="use only this fold model (fair test of Mendeley prints)")
    ap.add_argument("--tta", action="store_true", help="average 5 slightly changed versions of each photo")
    args = ap.parse_args()
    pred = ECGPredictor(folds=None if args.fold is None else [args.fold], tta=args.tta or None)
    print(f"Models: {[os.path.basename(f) for f in pred.model_files]} | cut-off {pred.cutoff:.3f} | TTA {pred.tta}")
    results = []
    for path in args.photos:
        r = pred.predict_photo(load_photo(path, args.rotate))
        results.append(r)
        print(f"{os.path.basename(path)}: abnormal {r['p_abnormal']:.2f} | grid found {r['grid_found']}"
              + (f" | RETAKE: {r['reason']}" if r["retake"] else ""))
    d = pred.decide(results)
    print("\nRESULT:", d["result"], "-", d["message"])
    if "groups" in d:
        print("Groups:", {k: round(v, 2) for k, v in d["groups"].items()})


if __name__ == "__main__":
    main()
