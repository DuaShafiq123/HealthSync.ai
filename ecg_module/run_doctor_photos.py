"""Run the ECG model on the doctor's real photos (Part E, D21) and save one results file.

Usage (from the ecg_module folder, with the ECG venv):
    python run_doctor_photos.py --model h2
    python run_doctor_photos.py --model h3      # once ecg_parth3_fold*.pt and results/parth3_cutoff.json exist

It reads test_photos/doctor_photos/labels.csv, turns each photo upright using its `rotation` column,
and writes test_photos/doctor_photos/results_<model>.csv. labels.csv itself is NOT changed.
The results stay inside test_photos/ (never pushed to GitHub).
"""
import argparse
import csv
import os

from ecg_predict import ECGPredictor, load_photo

HERE = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(HERE, "test_photos", "doctor_photos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="h2", help="h2 or h3")
    args = ap.parse_args()
    name = args.model.lower()

    pred = ECGPredictor(
        prefix=f"ecg_part{name}",
        cutoff_json=os.path.join(HERE, "results", f"part{name}_cutoff.json"),
        model_name="Part H + TTA",
        zone_json=os.path.join(HERE, "results", f"part{name}_notsure_zone.json"),
    )
    print(f"Model {name.upper()}: {len(pred.model_files)} fold models | cut-off {pred.cutoff:.3f} | "
          f"TTA {pred.tta} | not-sure zone {pred.zone}")

    rows = list(csv.DictReader(open(os.path.join(DOC_DIR, "labels.csv"), encoding="utf-8")))
    out_rows = []
    for r in rows:
        if r["use_in_test"].strip().lower() != "yes":
            continue
        path = os.path.join(DOC_DIR, "photos", f"{r['photo_id']}.jpg")
        rot = int(r["rotation"] or 0)
        res = pred.predict_photo(load_photo(path, rot))
        d = pred.decide([res])
        out_rows.append({
            "photo_id": r["photo_id"],
            "format_group": r["format_group"],
            "test_note": r["test_note"],
            "rotation_used": rot,
            "grid_found": res["grid_found"],
            "p_abnormal": round(res["p_abnormal"], 4),
            "model_answer": d["result"],
            "likely_group": d.get("likely_group", ""),
            "machine_binary": r["machine_binary"],
            "doctor_binary": r["doctor_binary"],
            "doctor_4class": r["doctor_4class"],
        })
        print(f"{r['photo_id']}: {d['result']:8s} abnormal {res['p_abnormal']:.2f} | grid {res['grid_found']}"
              f" | {r['format_group']}")

    out_path = os.path.join(DOC_DIR, f"results_{name}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print(f"\nSaved {len(out_rows)} rows to {out_path}")
    for g in sorted({o["format_group"] for o in out_rows}):
        sub = [o for o in out_rows if o["format_group"] == g]
        counts = {a: sum(o["model_answer"] == a for o in sub) for a in ("NORMAL", "ABNORMAL", "RETAKE", "NOT SURE")}
        print(f"{g}: {len(sub)} photos | {counts}")
    print("Reminder: this is a smoke test (17 ECGs). Scoring needs the doctor's labels (doctor_binary).")


if __name__ == "__main__":
    main()
