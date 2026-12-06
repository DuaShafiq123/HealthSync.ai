# Vendored modules (do not edit here)

Copied unchanged from branch `jury-fixes` (commit 7dcf067) of this repository, so the scribe's staff
screens run the same code as the team's own apps. To update, run `scribe/scripts/sync_modules.sh`.

| File | From | Owner |
|---|---|---|
| hr_engine.py | hr_module/hr_engine.py | Abeera (heart rate from the face, POS) |
| ecg_predict.py | ecg_module/ecg_predict.py | Dua (ECG photo, Part H3, 5 folds + TTA) |
| ecg_results/parth3_cutoff.json, parth3_notsure_zone.json | ecg_module/results/ | Dua |

The 5 ECG weight files (ecg_parth3_fold0-4.pt, about 80 MB) are not in git: put them in
`scribe/models/ecg/` (mounted at /finetuned/ecg, setting SCRIBE_ECG_MODELS).
