# How to run the HealthSync ECG app (Windows)

The code is on GitHub (branch `ecg-module`). Two things are NOT on GitHub and must be copied by hand:
the **5 model files** (too big for GitHub) and nothing else. The database (`app_data/`) is made automatically.

## 1. Get the code

```powershell
git clone https://github.com/DuaShafiq123/HealthSync.ai.git
cd HealthSync.ai
git checkout ecg-module
cd ecg_module
```

## 2. Put the 5 model files in `ecg_module\models\`

Ask Dua for `healthsync_models_h3.zip` (about 80 MB). It holds a `models` folder: unzip it **inside `ecg_module`** so these files are there:

```
ecg_module\models\ecg_parth3_fold0.pt
ecg_module\models\ecg_parth3_fold1.pt
ecg_module\models\ecg_parth3_fold2.pt
ecg_module\models\ecg_parth3_fold3.pt
ecg_module\models\ecg_parth3_fold4.pt
```

The cut-off and the not-sure zone (`results\parth3_cutoff.json`, `results\parth3_notsure_zone.json`) are already on GitHub.

## 3. Make the Python environment (once)

Python 3.11 or newer (64-bit); tested on 3.14 and 3.11. In `ecg_module`:

```powershell
python -m venv .venv-ecg
.\.venv-ecg\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements_app.txt
```

The environment must be called `.venv-ecg` and be inside `ecg_module`, because `HealthSync.bat` uses that name.

## 4. Start the app

- Double-click **`HealthSync.bat`** (opens the app in its own Edge window after about 8 seconds), or
- in PowerShell, with `.venv-ecg` active: `python -m streamlit run healthsync_app.py`, then open http://localhost:8501

## 5. Log in

Demo accounts (FAKE people) are made automatically on the first start: see `demo_prep\demo_accounts.md`
(all passwords `Demo@1234`). Demo photos are not on GitHub (`test_photos\` is private); ask Dua for
`test_photos\demo_photos\` if you need them.

## If something goes wrong

- `No ecg_parth3_fold*.pt files in ...models`: step 2 was not done.
- `streamlit is not recognized`: the environment is not active (`.\.venv-ecg\Scripts\Activate.ps1`).
- The app is slow the first time: it loads 5 models (a few seconds), then about 1.5 s per photo.
