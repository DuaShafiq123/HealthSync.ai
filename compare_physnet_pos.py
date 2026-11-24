"""
Fair comparison of PhysNet and POS (open question O-10, decision D-28).

The toolbox scores PhysNet with ONE heart rate per whole test video (FFT, about 0.9 BPM steps).
POS was scored per 30-second window, by counting beats, against our cleaned reference (D-14, D-16).
Those two numbers can not be compared. This script scores PhysNet EXACTLY like POS:

    same windows    : the POS windows in outputs/frozen_cleaned/windows_cleaned.csv
                      (30 s long, start at 3 s, move 1 s), only where PhysNet has a signal
    same HR method  : rppg_frozen.bandpass (0.7-4 Hz) and rppg_frozen.peak_rate (prominence 0.6)
    same reference  : wave_hr_cleanmean (MAIN, cleaned) and old_wave_hr (original, for O-01)
    same subjects   : the 10 PhysNet test subjects (D-24)

PhysNet's output is the CHANGE of the pulse wave (DiffNormalized), so it is added up (cumulative sum)
first, as the toolbox itself does before it measures heart rate.

Timing check: PhysNet's own true pulse (the labels in the pickle, from the 30 fps copy) is scored in the
same windows. Its heart rate must be close to our reference; if not, the windows do not line up.

Input: PhysNet's saved test outputs, either
    - the .pickle from the toolbox (needs PyTorch to open), or
    - the same numbers as a plain NumPy file (.npz, no PyTorch needed), made with --make-npz.
Run (in the project folder):
    python compare_physnet_pos.py --npz outputs/physnet/HealthSync_UBFC_physnet_outputs.npz
Make the .npz once, on a computer with PyTorch (for example Kaggle):
    python compare_physnet_pos.py --pickle HealthSync_UBFC_physnet_outputs.pickle --make-npz out.npz
Results go to outputs/physnet/comparison/.
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd

from rppg_frozen import CONFIG, bandpass, peak_rate

FS = 30  # PhysNet works on the 30 fps copy (D-20)
TEST_SUBJECTS = [14, 15, 25, 30, 32, 33, 41, 42, 45, 47]   # D-24
PASS_MAE = 5.0                                              # same threshold as clean_references.py (O-04)


def to_signal(chunks):
    """Join the 128-frame pieces of one subject in order and turn them into one array."""
    keys = sorted(chunks, key=lambda k: int(k))
    parts = []
    for k in keys:
        x = chunks[k]
        x = x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
        parts.append(x.reshape(-1))
    return np.concatenate(parts)


def load_pickle(path):
    """Read the toolbox pickle and join each subject's pieces into one signal (needs PyTorch)."""
    try:
        import torch  # noqa: F401  (the pickle holds PyTorch tensors)
    except ImportError:
        raise SystemExit("Opening the .pickle needs PyTorch. Use the .npz version instead (--npz).")
    with open(path, "rb") as f:
        data = pickle.load(f)
    if data.get("label_type") != "DiffNormalized" or int(data.get("fs", 0)) != FS:
        raise SystemExit("Unexpected pickle: label_type or fs is not what the D-24 config produces.")
    signals = {}
    for name in data["predictions"]:
        signals[name] = (to_signal(data["predictions"][name]), to_signal(data["labels"][name]))
    return signals


def load_npz(path):
    """Read the plain NumPy version: subjectX_pred and subjectX_label for every test subject."""
    z = np.load(path)
    if str(z["label_type"]) != "DiffNormalized" or int(z["fs"]) != FS:
        raise SystemExit("Unexpected .npz: label_type or fs is not what the D-24 config produces.")
    names = sorted({k[:-5] for k in z.files if k.endswith("_pred")})
    return {n: (z[n + "_pred"], z[n + "_label"]) for n in names}


def score(errors):
    e = np.asarray(errors, dtype=float)
    e = e[~np.isnan(e)]
    return np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Score PhysNet like POS on the same windows.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pickle", help="HealthSync_UBFC_physnet_outputs.pickle from Kaggle (needs PyTorch)")
    src.add_argument("--npz", help="the same outputs as a plain NumPy file (no PyTorch needed)")
    ap.add_argument("--make-npz", help="only with --pickle: save the outputs as this .npz file and stop")
    ap.add_argument("--windows", default=os.path.join(here, "outputs", "frozen_cleaned", "windows_cleaned.csv"))
    ap.add_argument("--out", default=os.path.join(here, "outputs", "physnet", "comparison"))
    args = ap.parse_args()

    signals = load_pickle(args.pickle) if args.pickle else load_npz(args.npz)
    if args.make_npz:
        if not args.pickle:
            raise SystemExit("--make-npz needs --pickle.")
        arrays = {"fs": np.array(FS), "label_type": np.array("DiffNormalized")}
        for name, (pred, lab) in signals.items():
            arrays[name + "_pred"] = pred.astype(np.float32)
            arrays[name + "_label"] = lab.astype(np.float32)
        np.savez_compressed(args.make_npz, **arrays)
        print("Saved", args.make_npz, "with", len(signals), "subjects")
        return

    win = pd.read_csv(args.windows)
    rows = []
    for s in TEST_SUBJECTS:
        name = "subject%d" % s
        if name not in signals:
            raise SystemExit("Test subject missing in PhysNet's outputs: " + name)
        pred, lab = signals[name]
        # DiffNormalized -> pulse wave (cumulative sum), then the same filter as POS
        p = bandpass(np.cumsum(pred), FS)
        l = bandpass(np.cumsum(lab), FS)
        t = np.arange(len(p)) / FS
        end_s = len(p) / FS

        w = win[win["subject"] == name]
        for _, r in w.iterrows():
            a = float(r["start_s"])
            if a + CONFIG["win_sec"] > end_s:      # PhysNet has no signal for the end of the video
                continue
            m = (t >= a) & (t < a + CONFIG["win_sec"])
            rows.append({
                "subject": name,
                "start_s": a,
                "ref_clean": r["wave_hr_cleanmean"],
                "ref_original": r["old_wave_hr"],
                "pos_hr": r["video_hr"],
                "physnet_hr": peak_rate(p[m], FS, CONFIG["peak_prominence"]),
                "physnet_label_hr": peak_rate(l[m], FS, CONFIG["reference_prominence"]),
            })

    df = pd.DataFrame(rows)
    # Use only windows where every number exists, so both methods are scored on the same windows
    need = ["ref_clean", "ref_original", "pos_hr", "physnet_hr"]
    used = df.dropna(subset=need).copy()
    for m in ["pos", "physnet"]:
        used[m + "_err_clean"] = used[m + "_hr"] - used["ref_clean"]
        used[m + "_err_original"] = used[m + "_hr"] - used["ref_original"]
    used["timing_check_diff"] = used["physnet_label_hr"] - used["ref_clean"]

    per = []
    for name, g in used.groupby("subject", sort=False):
        row = {"subject": name, "windows": len(g)}
        for m in ["pos", "physnet"]:
            row[m + "_MAE_clean"] = np.mean(np.abs(g[m + "_err_clean"]))
        row["timing_check_MAE"] = np.nanmean(np.abs(g["timing_check_diff"]))
        per.append(row)
    per = pd.DataFrame(per)

    overall = []
    for ref in ["clean", "original"]:
        for m in ["pos", "physnet"]:
            e = used[m + "_err_" + ref]
            mae, rmse = score(e)
            r = np.corrcoef(used[m + "_hr"], used["ref_" + ref])[0, 1]
            per_subj = used.groupby("subject")[m + "_err_" + ref].apply(lambda x: np.mean(np.abs(x)))
            overall.append({
                "reference": "cleaned wave (MAIN)" if ref == "clean" else "original wave",
                "method": "POS" if m == "pos" else "PhysNet",
                "subjects": used["subject"].nunique(),
                "windows": len(used),
                "MAE_all_windows": round(mae, 3),
                "RMSE_all_windows": round(rmse, 3),
                "Pearson_r": round(r, 3),
                "mean_MAE_per_subject": round(per_subj.mean(), 3),
                "subjects_MAE_le_%g" % PASS_MAE: int((per_subj <= PASS_MAE).sum()),
            })
    overall = pd.DataFrame(overall)

    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "windows_physnet_vs_pos.csv"), index=False)
    per.round(3).to_csv(os.path.join(args.out, "per_subject_physnet_vs_pos.csv"), index=False)
    overall.to_csv(os.path.join(args.out, "overall_physnet_vs_pos.csv"), index=False)

    pd.set_option("display.width", 200)
    print("Windows: %d in total, %d used (both methods and both references have a value)"
          % (len(df), len(used)))
    print("\nTiming check (PhysNet's own true pulse vs our cleaned reference, same windows):")
    print("  mean difference %.2f BPM; it must be small, otherwise the windows do not line up"
          % np.nanmean(np.abs(used["timing_check_diff"])))
    print("\nPer subject (MAE in BPM, cleaned reference):")
    print(per.round(2).to_string(index=False))
    print("\nOverall:")
    print(overall.to_string(index=False))
    print("\nSaved to:", args.out)


if __name__ == "__main__":
    main()
