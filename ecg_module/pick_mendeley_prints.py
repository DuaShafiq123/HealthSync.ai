"""
Pick Mendeley ECG images to print, photograph with phones, and test the Part F model.

Why this is needed:
    Mendeley has no separate test folder. Parts A, C and F use 5-fold cross-validation,
    so every Mendeley image was used to train 4 of the 5 fold models.
    The app averages all 5 fold models, so NO Mendeley image is new to the app.

    Fair test: test each printed image ONLY with the one fold model that never saw it.
    This script rebuilds the exact same folds as ecg_part_f.ipynb and writes, for each
    picked image, which model file to use (column "model_to_use").

Same steps as the notebook:
    1. read the 4 class folders, sort by path
    2. remove exact duplicate files (md5); drop files that appear in two classes
    3. StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
Check: the notebook printed 491 images (Normal 142, MI 30, HB 233, PMI 86)
and fold sizes [99, 98, 98, 98, 98]. The script stops if its numbers differ.

Needs: pip install scikit-learn pandas

Run from the project folder:
    python ecg_module/pick_mendeley_prints.py
"""
import argparse
import hashlib
import os
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

FOLD_SEED = 42           # must match SEED in ecg_part_f.ipynb
N_FOLDS = 5
CLASSES = ["Normal", "MI", "HB", "PMI"]
CLASS_NAMES = {"Normal": "Normal", "MI": "Myocardial Infarction",
               "HB": "Abnormal Heartbeat", "PMI": "History of MI"}
EXPECTED_COUNTS = {"Normal": 142, "MI": 30, "HB": 233, "PMI": 86}
EXPECTED_FOLD_SIZES = [99, 98, 98, 98, 98]


def class_from_folder(folder_name):
    # Same rule as the notebook
    name = folder_name.lower()
    if "history" in name:
        return "PMI"
    if "myocardial" in name:
        return "MI"
    if "abnormal" in name:
        return "HB"
    if "normal" in name:
        return "Normal"
    return None


def file_md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def build_mendeley_table(data_dir):
    rows = []
    for root, dirs, files in os.walk(data_dir):
        if "__MACOSX" in root:
            continue
        label = class_from_folder(os.path.basename(root))
        if label is None:
            continue
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append({"path": os.path.join(root, f), "file": f, "label": label})
    men = pd.DataFrame(rows)
    if len(men) == 0:
        raise SystemExit(f"No Mendeley images found in {data_dir}")
    men = men.sort_values("path").reset_index(drop=True)
    men["md5"] = men["path"].apply(file_md5)
    conflict = men.groupby("md5")["label"].nunique()
    men = men[~men["md5"].isin(conflict[conflict > 1].index)].drop_duplicates("md5").reset_index(drop=True)
    return men


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="ecg_module/data", help="Folder with the 4 Mendeley class folders")
    parser.add_argument("--out_dir", default="ecg_module/test_photos/mendeley_prints", help="Where to put the picked images")
    parser.add_argument("--per_class", type=int, default=5, help="How many images to pick from each class")
    parser.add_argument("--pick_seed", type=int, default=2026, help="Seed for picking (fixed, so the same list comes out)")
    args = parser.parse_args()

    men = build_mendeley_table(args.data_dir)

    # Check that we got the same images as the notebook
    counts = men["label"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()
    print("Different images:", len(men), counts)
    if counts != EXPECTED_COUNTS:
        raise SystemExit(f"Counts differ from the notebook {EXPECTED_COUNTS}. Folds would not match. Stopping.")

    # Rebuild the folds exactly as in the notebook
    y4 = men["label"].map({c: i for i, c in enumerate(CLASSES)}).values.astype(int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    men["fold"] = -1
    for fold, (_, test_idx) in enumerate(skf.split(np.zeros(len(y4)), y4)):
        men.loc[test_idx, "fold"] = fold
    fold_sizes = men["fold"].value_counts().sort_index().tolist()
    print("Fold sizes:", fold_sizes)
    if fold_sizes != EXPECTED_FOLD_SIZES:
        raise SystemExit(f"Fold sizes differ from the notebook {EXPECTED_FOLD_SIZES}. Stopping.")

    # Pick the same number from each class, at random with a fixed seed
    os.makedirs(args.out_dir, exist_ok=True)
    out_rows = []
    for cls in CLASSES:
        group = men[men["label"] == cls]
        picked = group.sample(n=min(args.per_class, len(group)), random_state=args.pick_seed)
        for i, (_, r) in enumerate(picked.iterrows(), start=1):
            print_id = f"{cls}_{i:02d}"
            ext = os.path.splitext(r["file"])[1].lower()
            shutil.copy2(r["path"], os.path.join(args.out_dir, print_id + ext))
            out_rows.append({
                "print_id": print_id,
                "class": cls,
                "class_name": CLASS_NAMES[cls],
                "binary": "normal" if cls == "Normal" else "abnormal",
                "original_file": r["file"],
                "fold": int(r["fold"]),
                "model_to_use": f"ecg_partf_fold{int(r['fold'])}.pt",
                "copied_as": print_id + ext,
            })
        print(f"{cls}: picked {len(picked)}")

    out = pd.DataFrame(out_rows)
    out.to_csv(os.path.join(args.out_dir, "print_list.csv"), index=False)
    print(f"Done: {len(out)} images in {args.out_dir} (list in print_list.csv)")
    print("Images per fold model:", out["fold"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
