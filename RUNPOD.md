# Training PhysNet on RunPod: step by step

This trains PhysNet (rPPG-Toolbox, commit b7500b8) on our prepared UBFC data with our own split.
Decisions: D-21 (PhysNet, our face box), D-22 (RunPod), D-23 (the prepared data), D-24 (the split), D-25 (no mamba).

**Before you start:** have `PreprocessedData_PhysNet.zip` (5.0 GB) on your laptop, and make sure the RunPod balance
is not $0.00 (switch to the team account that has the credits).

**Two money rules:** stop the pod whenever it is not working. Use **Stop**, never **Terminate**
(Terminate deletes `/workspace` and everything in it).

---

## 1. Make the pod

- GPU: any **RTX A6000, A5000, A4500, A4000, 3090, 4090, L4, L40, L40S or A40**.
  Do **not** use RTX 5090 / 5080 / RTX PRO 6000 / B200: PyTorch 2.1.2 does not support them.
- Template: RunPod PyTorch (any version: we install our own PyTorch inside the toolbox folder).
- **Add volume: 40 GB at `/workspace`.** The yellow "Nothing mounted" warning must disappear.
- Deploy, then **Connect → Jupyter Lab → Terminal**.

## 2. Install the toolbox (pod terminal, about 20–30 min)

```bash
cd /workspace
git clone https://github.com/ubicomplab/rPPG-Toolbox.git
cd rPPG-Toolbox
git checkout b7500b8

apt-get update && apt-get install -y libgl1 libglib2.0-0 unzip

pip install uv
uv venv --python 3.8
source .venv/bin/activate
uv pip install setuptools wheel
uv pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 torchaudio==2.1.2+cu121 --index-url https://download.pytorch.org/whl/cu121

# Everything except mamba (D-25)
grep -v -E "mamba-ssm|causal-conv1d" requirements.txt > requirements_physnet.txt
uv pip install -r requirements_physnet.txt
sed -i '/PhysMambaTrainer/d' neural_methods/trainer/__init__.py

# Check: must print True
python -c "import torch; print(torch.cuda.is_available())"
```

Every new terminal: `cd /workspace/rPPG-Toolbox && source .venv/bin/activate`

## 3. Send the data (start this while step 2 is running)

**Laptop (PowerShell):**

```powershell
cd D:\
Invoke-WebRequest -Uri https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-windows-amd64.exe -OutFile runpodctl.exe
.\runpodctl.exe send D:\PreprocessedData_PhysNet.zip
```

Keep this window open. It prints a code, for example `8338-galileo-collect-fidel`.

**Pod (a second terminal):**

```bash
mkdir -p /workspace/data && cd /workspace/data
runpodctl receive 8338-galileo-collect-fidel        # your own code
unzip -q PreprocessedData_PhysNet.zip -d PreprocessedData
ls PreprocessedData                                  # the long UBFC-rPPG_SizeW72_... folder + preprocess_report.csv
ls PreprocessedData/UBFC-rPPG_*/ | wc -l             # must print 1266
rm PreprocessedData_PhysNet.zip                      # free 5 GB (the laptop still has it)
```

## 4. Get our scripts and make the split lists

```bash
cd /workspace
git clone https://github.com/DuaShafiq123/HealthSync.ai.git
cd /workspace/rPPG-Toolbox && source .venv/bin/activate
python /workspace/HealthSync.ai/make_split_lists.py \
    --cached /workspace/data/PreprocessedData/UBFC-rPPG_SizeW72_SizeH72_ClipLength128_DataTypeDiffNormalized_DataAugNone_LabelTypeDiffNormalized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len32_Median_face_boxFalse \
    --out /workspace/data/DataFileLists
```

Expected: train 27 subjects, valid 5 subjects, test 10 subjects, **total 42 subjects, 633 pieces**.

## 5. Train and test (about 30–60 min on an A6000)

```bash
cd /workspace/rPPG-Toolbox && source .venv/bin/activate
python main.py --config_file /workspace/HealthSync.ai/configs/physnet_ubfc_healthsync.yaml 2>&1 | tee /workspace/runs_train_log.txt
```

What you should see:
- `train Preprocessed Dataset Length: ...`, `valid ...`, `test ...` (the number of pieces in each list)
- `====Training Epoch: 0====` up to `29`, each followed by `validation loss`
- `best trained epoch: X`
- `===Testing===` and then `FFT MAE`, `FFT RMSE`, `FFT Pearson`, ... (the test result on our 10 subjects)

If the Jupyter tab closes, training stops. To be safe, run it inside `tmux`:
`apt-get install -y tmux`, then `tmux new -s train`, run the command, and leave with `Ctrl+B` then `D`.
Come back with `tmux attach -t train`.

## 6. Bring the results home, then STOP the pod

**Pod:**

```bash
cd /workspace
cp runs_train_log.txt runs/healthsync_physnet/
cp data/DataFileLists/split_summary.txt runs/healthsync_physnet/
tar -czf physnet_results.tar.gz runs/healthsync_physnet
runpodctl send physnet_results.tar.gz
```

**Laptop (PowerShell, in D:\):** `.\runpodctl.exe receive <code>`

The results (about 100 MB) contain:
- `PreTrainedModels/` — one model file per epoch (3 MB each); the test used `Epoch<best>.pth`
- `plots/` — training and validation loss
- `bland_altman_plots/` — test plots
- `saved_test_outputs/*.pickle` — PhysNet's predicted pulse for each test subject (needed for O-10)
- `runs_train_log.txt` — the whole log, including the test numbers

Then **Stop** the pod. Delete the pod only after the results are safe on the laptop.

## Tested

On 23 Nov 2026 the real toolbox `main.py` (commit b7500b8, mamba line removed) was run with this config
on fake data in exactly our file format (42 subjects, 2 epochs, CPU): it read our three lists
(27 / 6 / 11 pieces), trained, saved each epoch, chose the best epoch on the validation list,
tested, and saved the predictions for exactly our 10 test subjects.
Not tested: the Python 3.8 install on a RunPod GPU (steps 2 and 3).
