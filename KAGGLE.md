# Training PhysNet on Kaggle: step by step

This trains PhysNet (rPPG-Toolbox, commit b7500b8) on our prepared UBFC data with our own split.
Decisions: D-21 (PhysNet, our face box), D-23 (the prepared data), D-24 (the split), D-26 (Kaggle).

**You need:** `PreprocessedData_PhysNet.zip` (5.0 GB, made by `preprocess_for_physnet.py --out D:\pp --zip`)
and a Kaggle account with a **verified phone number** (Kaggle allows GPU and Internet only after phone verification:
Settings → Phone verification).

The data contains real faces (D-02): the dataset and the notebook must stay **Private**.

---

## 1. Upload the data as a private dataset (once)

1. kaggle.com → **Datasets** → **+ New Dataset**.
2. Drag in `D:\PreprocessedData_PhysNet.zip`. Keep the tab open until the upload finishes
   (5 GB: about 15 min at 50 Mbps upload, about 70 min at 10 Mbps).
3. Title: `healthsync-ubfc-physnet`. Visibility: **Private**.
4. Click **Create**. Kaggle may unzip it or keep the zip: the notebook handles both.

## 2. Make the notebook

1. kaggle.com → **Code** → **+ New Notebook**.
2. **File → Import Notebook** → choose `kaggle_train_physnet.ipynb` from our repo folder.
3. Right side panel, **Session options / Settings**:
   - **Accelerator: GPU T4 x2**
   - **Internet: On** (the notebook downloads the toolbox and our scripts from GitHub)
4. Right side panel → **+ Add Input** → **Your Datasets** → `healthsync-ubfc-physnet`.
5. Make sure the notebook is **Private** (it is by default).

## 3. Quick check (2 minutes)

Run only the first two code cells (click each, then the ▶ button):

- Cell 1 must show `GPU available: True` and `GPU: Tesla T4`.
- Cell 2 must show `Data found at: /kaggle/input/...`, then `Data folder: /tmp/healthsync/data_link/...`
  and `.npy files: 1266 (expected 1266 )`.

If both are right, click **Stop session** (top bar) so it does not use GPU hours while idle.

## 4. Run everything (about 1.5–2.5 hours)

Top right: **Save Version** → **Save & Run All (Commit)** → **Save**.

This runs the whole notebook on Kaggle's side, so you can close the browser.
Watch it under **View Active Events** (bottom left) or in the notebook's **Versions**.

What the log should show:
- `train: 27 subjects, ...  valid: 5 subjects, ...  test: 10 subjects, ...  total: 42 subjects, 633 pieces`
- `====Training Epoch: 0====` up to `29`, each followed by `validation loss`
- `best trained epoch: X`
- `===Testing===`, then `FFT MAE`, `FFT RMSE`, `FFT MAPE`, `FFT Pearson`, `FFT SNR` (our test result)
- `Finished in ... minutes, exit code 0`

Kaggle limits: 12 hours per run, and a weekly GPU allowance (shown on your Kaggle profile). One run uses about 2 hours.

## 5. Download the results

Open the finished version → **Output** tab → download:

- `train_log.txt` — the whole log, including the test numbers
- `config_used.yaml` — the exact config used
- `DataFileLists/split_summary.txt` — the split that was used
- `runs/healthsync_physnet/...`:
  - `PreTrainedModels/` — one model file per epoch (3 MB each); the test used `Epoch<best>.pth`
  - `plots/` — training and validation loss
  - `bland_altman_plots/` — test plots
  - `saved_test_outputs/*.pickle` — PhysNet's predicted pulse for each test subject (needed for O-10)

Keep them on the laptop in `outputs/physnet/`. Do not commit the `.pth` model files for now (about 90 MB together).
Then write the result in `decision.md`.

## If something goes wrong

The notebook stops with a clear message if the GPU is off, the data is missing, or the number of files is wrong.
For any other error, copy the **last 30 lines** of the log and send them.

## Tested

On 23 Nov 2026 the whole notebook ran from start to end on fake data in exactly our file format
(42 subjects, 2 epochs, CPU), both with the data unzipped and as a zip.

The first real Kaggle run (24 Nov) failed at the start of training: the toolbox changes the word
"input" to "label" in the whole path, and Kaggle's data is in `/kaggle/input/...` (D-27). Fixed: the
notebook now reads the data through a link at `/tmp/healthsync/data_link/`. On 24 Nov the fixed notebook
ran from start to end on fake data placed at the same path as on Kaggle (read-only).
