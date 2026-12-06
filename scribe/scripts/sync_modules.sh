#!/bin/sh
# Copy the heart-rate and ECG engines from a team branch into scribe/app/modules (unchanged).
#   scribe/scripts/sync_modules.sh [branch]     default: origin/jury-fixes
set -e
REF=${1:-origin/jury-fixes}
cd "$(git rev-parse --show-toplevel)"
git fetch -q origin
D=scribe/app/modules
git show "$REF:hr_module/hr_engine.py" > $D/hr_engine.py
git show "$REF:ecg_module/ecg_predict.py" > $D/ecg_predict.py
for f in parth3_cutoff.json parth3_notsure_zone.json; do git show "$REF:ecg_module/results/$f" > $D/ecg_results/$f; done
echo "Copied from $REF ($(git rev-parse --short "$REF")). Update the commit in $D/SOURCE.md and run the tests."
