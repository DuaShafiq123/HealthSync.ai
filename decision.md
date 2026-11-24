# Decision Log: HealthSync.ai, Module A (Camera Heart Rate / rPPG)

This file lists the **important decisions** we made and **why** we made them.
It does not list every small change. Git history already has that.

**Rules for this file**
- Add a decision only if it changes **what** we measure, **how** we measure it, **which data** we use, or **what we report**.
- Never delete an old decision. If we change our mind, mark the old one `REPLACED by D-xx` and add a new one.
- Always write the **reason** and the **evidence** (a number, a file or a plot).
- Status: `ACTIVE` = we follow it now · `REPLACED` = no longer used · `OPEN` = not decided yet.

**Template for a new decision** (copy this):
```
### D-xx: <short title>
- Date / who:
- Decision:
- Why:
- Evidence:
- Status:
```

---

## Part 1: Project setup

### D-01: Start with the camera heart-rate module, on the UBFC-rPPG dataset
- **Date / who:** early Nov 2026, team
- **Decision:** Build the face-video heart-rate module (Module A) first. Develop and test it on **UBFC-rPPG DATASET_2**. PURE, MMPD and our own phone recordings come later.
- **Why:** UBFC is public and widely used. Each subject has a webcam face video plus a finger pulse sensor (oximeter) recorded at the same time, so we have a "true" heart rate to compare against.
- **Status:** ACTIVE

### D-02: Never put the dataset or any face image on GitHub
- **Date / who:** 9 Nov 2026 (`.gitignore`), confirmed 13 Nov (Abeera, `inspect_failures.py` images not committed)
- **Decision:** `DATASET_2/`, all videos (`*.avi`, `*.mp4`) and every picture that shows a face stay on our laptops only.
- **Why:** These are real people's faces, and the dataset agreement does not let us share them. Extra rule from the UBFC readme and `Agreement.xlsx`: the faces of **subjects 21 and 27 must not appear in any report, presentation or publication**.
- **How:** `.gitignore` ignores `DATASET_2`, videos, and the folders where scripts save face pictures (`outputs/failures/`, `outputs/subject1/`). Notebook outputs are cleared before committing.
- **Status:** ACTIVE. ⚠️ **Partly fixed (17 Nov):** `explore.ipynb` had 5 face images saved inside it (subjects 1, 3, 8, 13, 22). The outputs were cleared on branch `cleanup/repo-tidy`, but the images are **still in old commits** (see O-09).

---

## Part 2: How the video method was built (on debug subjects only)

All tests below were done in `explore.ipynb` on the debug subjects (see D-10).

### D-03: Find the face with the OpenCV Haar detector; keep OpenCV below version 5
- **Date / who:** 9 Nov 2026, Dua
- **Decision:** Use OpenCV's Haar cascade face detector. `requirements.txt` has `opencv-python<5`.
- **Why:** Simple, fast, needs no extra model files. OpenCV 5.0.0 did not include `CascadeClassifier`, so the code broke on version 5.
- **Status:** ACTIVE

### D-04: Take skin colour from the forehead and both cheeks
- **Date / who:** 9 Nov 2026, Dua
- **Decision:** Average the R, G and B values inside three boxes (forehead, left cheek, right cheek) in every frame.
- **Why:** These areas have a lot of visible skin and blood flow, with little hair or eyes.
- **Status:** ACTIVE. (Known weak point: the forehead box can land on hair (subject 38) and cheek boxes on glasses (subject 41).)

### D-05: Keep the face box FIXED instead of following the face
- **Date / who:** 9–10 Nov 2026, Dua
- **Decision:** Detect the face in the first 30 frames, take the median box, and keep that box for the whole video.
- **Why:** When the box followed the face frame by frame, small detector jumps caused big sudden drops in the colour signal (notebook plot "old (smoothed box)": the signal jumps by about 60 units). With a fixed box the signal changed by only about 2 units. The jumps looked like fake beats.
- **Evidence:** `explore.ipynb` cells 2 and 7 (fixed vs gated/smoothed box).
- **Trade-off:** If the person moves a lot, the fixed box drifts off the face (subjects 38 and 41).
- **Status:** ACTIVE (frozen)

### D-06: Skip the first 3 seconds of every video
- **Date / who:** 10 Nov 2026, Dua
- **Decision:** Ignore the first 3 s.
- **Why:** At the start the camera is still adjusting its brightness, which adds a fake trend.
- **Evidence:** Subject 8, green channel: error went from 3.19 to 1.43 BPM when the first 3 s were skipped.
- **Status:** ACTIVE (frozen)

### D-07: Count beats (peaks) instead of using FFT
- **Date / who:** 10 Nov 2026, Dua
- **Decision:** Get heart rate by counting peaks in the signal, not by finding the strongest frequency (FFT).
- **Why:** Counting was much more accurate.
- **Evidence:** 3 subjects, 30 s windows, average error vs oximeter wave: **peaks 0.76 BPM vs FFT 2.95 BPM**.
- **Status:** ACTIVE (frozen)

### D-08: Use 30-second windows that move 1 second at a time
- **Date / who:** 10 Nov 2026, Dua
- **Decision:** Window length 30 s (not 15 s), step 1 s.
- **Why:** Longer windows contain more beats, so one missed or extra beat changes the result less.
- **Evidence:** Peak counting vs file HR: subject 1, 2.24 BPM (15 s) vs 1.34 (30 s); subject 8, 1.51 vs 1.10.
- **Trade-off:** We get one heart-rate value per 30 s, so fast changes are smoothed out.
- **Status:** ACTIVE (frozen)

### D-09: Check against TWO references: the oximeter wave and the file HR numbers
- **Date / who:** 10 Nov 2026, Dua
- **Decision:** Report error against (1) beats counted in the oximeter's pulse **wave** and (2) the **HR numbers** stored in `ground_truth.txt`.
- **Why:** The two did not agree. On subject 3 the wave and the file differed by about 10 BPM. If we used only one and it was wrong, we could not tell.
- **Evidence:** `explore.ipynb` cell 11 ("oximeter wave vs hr numbers": subject 3 = 10.01 BPM).
- **Status:** ACTIVE. (The way each reference is calculated was later changed, see D-14 and D-15.)

### D-10: Build the method on 5 "debug" subjects only, then FREEZE it
- **Date / who:** 10 Nov 2026, Dua
- **Decision:** Subjects **1, 3, 8, 13, 22** are debug subjects. All method choices were made on them. After that, the settings in `CONFIG` (`rppg_frozen.py`) are frozen and must not change because of results on other subjects.
- **Why:** For a fair test. The other subjects are the "exam paper". If we changed the method after seeing their results, our error numbers would look better than they really are.
- **Note:** Debug subjects are always reported separately and never mixed into the main result.
- **Status:** ACTIVE

### D-11: Use POS (not the green channel) with peak prominence 0.6
- **Date / who:** 10 Nov 2026, Dua
- **Decision:** Combine R, G and B with **POS** (1.6 s window), band-pass 0.7–4 Hz, and count a peak only if it is at least **0.6 × std** tall.
- **Why:** Subjects 13 and 22 failed badly with the green channel (the video found about 12–16% too many beats). POS fixed them. A prominence of 0.6 was the best of the values we tried.
- **Evidence (average error vs wave over the 5 debug subjects):**
  - green, peaks 0.3: 6.15 BPM → **POS, peaks 0.6: 0.89 BPM**
  - prominence sweep with POS: 0.3 = 2.51, 0.4 = 2.09, 0.5 = 1.87, **0.6 = 0.89**, 0.8 = 1.80, 1.0 = 2.48
  - band-pass to 3 Hz instead of 4 Hz made it worse (6.63)
- **Note:** CHROM was planned as a second method but has **not been tested** yet.
- **Status:** ACTIVE (frozen)

---

## Part 3: Running the test

### D-12: Run the frozen method once on all subjects; put everything in one results file
- **Date / who:** 13 Nov 2026, Abeera (run); 17 Nov 2026, Abeera (merge)
- **Decision:** Run `rppg_frozen.py` once on 41 subjects (`outputs/frozen/`). Subject 4 was run separately with the **same settings** (`outputs/frozen_subject4/`). Both are joined by `merge_frozen_runs.py` into **`outputs/frozen_all/` (42 subjects)**, and every later script should read this file.
- **Why:** One run with fixed settings is the fair test. One merged file means every script uses the same data. The merge script stops if the two runs used different settings or a subject appears twice.
- **Status:** ACTIVE. The raw frozen folders are never edited.

### D-13: Result tables must always split DEBUG and UNSEEN subjects
- **Date / who:** 13 Nov 2026 (Abeera, `analyze_frozen.py`), kept in `clean_references.py`
- **Decision:** The main result is for the **37 unseen subjects**. The 5 debug subjects are shown separately.
- **Why:** The debug subjects were used to build the method, so including them would make the result look better (debug error 0.90 vs unseen 3.62).
- **Status:** ACTIVE

---

## Part 4: Fixing the reference ("answer key")

### D-14: Fix how beats are counted in the oximeter wave
- **Date / who:** 17 Nov 2026, Dua (found and tested); Abeera applied it to all subjects (`clean_references.py`)
- **Decision:**
  - **Old rule** (in the frozen `CONFIG`, `reference_prominence = 0.3`): band-pass the wave 0.7–4 Hz, peak must be 0.3 × **std** tall, gap at least 0.3 s.
  - **New rule:** use the **raw** wave, peak must be 0.3 × **(95th − 5th percentile range)** tall, gap at least **0.33 s** (max 180 BPM).
- **Why:** After each real heartbeat the pulse wave has a small second bump (the dicrotic notch). The old rule often counted this bump as another beat, so the "true" heart rate came out too high. Our video was marked wrong when it was actually right.
- **Evidence:** Subject 5: old wave 122 BPM, new wave 99.8, file 99.9. Subject 39: video error vs old wave 20.15, vs new wave 5.16. Plots: `subject5_wave_peaks.png`, `subject39_check.png`.
- **Honesty note:** we found this bug by looking at subjects where the video looked bad, and we will say so in the report. To keep it fair: the bug is visible in the sensor wave alone, the new rule is used for **all 42 subjects**, and old and new results are both reported.
- **Status:** ACTIVE. ⚠️ **Supervisor approval still pending** (see O-01).

### D-15: Main wave heart rate = "clean mean"; fixed count only as a check
- **Date / who:** 17 Nov 2026, Dua (compared 4 ways in `compare_wave_methods.py`); used by Abeera in `clean_references.py`
- **Decision:** After finding the beats (D-14), remove beat gaps that are strange (shorter than 0.6× or longer than 1.6× the median gap), then heart rate = 60 / average gap. The simple "count the beats" result is also saved as a sensitivity check.
- **Why:** One missed or extra beat at a sensor glitch can pull a simple count off. Removing strange gaps protects against that. The two ways give almost the same overall result (unseen: 2.86 vs 2.75 BPM), so the choice does not change our conclusion.
- **Evidence:** `outputs/reference_check/wave_methods_summary.csv`, `outputs/frozen_cleaned/overall_cleaned.csv`.
- **Status:** ACTIVE. *(Please add here if there was another reason for choosing clean mean over median.)*

### D-16: Remove impossible values from the file HR
- **Date / who:** 17 Nov 2026, Dua (`check_subject.py`); Abeera (`clean_references.py`)
- **Decision:** File HR below **40** or above **180** BPM is treated as bad. A 30 s window uses the file reference only if **at least 80%** of its values are good. Otherwise that window has no file reference.
- **Why:** When the finger clip loses contact, the file stores impossible numbers (for example HR = 1.0 on subjects 11, 18, 20, 24). These made the error look like 34–91 BPM on those subjects.
- **Replaces:** the older rule in `analyze_frozen.py` (40–220 BPM, keep a window if it has even one good value).
- **Status:** ACTIVE in `clean_references.py`, `check_subject.py`, `compare_wave_methods.py`. ⚠️ `analyze_frozen.py` still uses the old rule (see O-03).

### D-17: Never overwrite frozen results; report old and cleaned results side by side
- **Date / who:** 17 Nov 2026, team (written in `reference_check_findings.md`)
- **Decision:** Cleaned results go to a new folder (`outputs/frozen_cleaned/`). The video heart-rate numbers are never recalculated. The report shows both:
  - unseen, original wave reference: **MAE 3.62 BPM**, r = 0.93
  - unseen, cleaned wave reference: **MAE 2.86 BPM**, r = 0.96 (main result)
  - unseen, cleaned file reference: MAE 3.40 BPM, r = 0.95
- **Why:** The reader can see exactly how much of the improvement comes from fixing the reference, and that the method itself did not change. Video HR in cleaned vs frozen results differs by at most 0.0005 BPM (rounding only).
- **Status:** ACTIVE

### D-18: Fix exact library versions in `requirements.txt`
- **Date / who:** 17 Nov 2026, Dua
- **Decision:** `requirements.txt` lists exact versions (`==`): opencv-python 4.14.0.94, numpy 2.5.4, pandas 3.1.1, matplotlib 3.11.2, scipy 1.18.1, tested with Python 3.14.3 on Windows.
- **Why:** Without versions, each person gets whatever is newest on the day they install, so results could change later without anyone noticing. With exact versions, the supervisor, examiners and teammates get the same libraries.
- **Evidence:** Mehroz reproduced all 415 windows exactly with different versions (Python 3.15, pandas 3.1, macOS), so the current results do not depend on these exact versions. This is a safety measure for the future.
- **Status:** REPLACED by D-19 (17 Nov 2026).

### D-19: Use version ranges in `requirements.txt`, and write down the tested versions
- **Date / who:** 17 Nov 2026, Dua and Abeera
- **Decision:** `requirements.txt` uses ranges (`>=` lowest tested version, `<` next major version) instead of exact versions. The exact versions each person tested are written as comments at the top of the file.
- **Why:** The exact versions from D-18 did not install on Abeera's laptop: `numpy 2.5.4` needs Python 3.12 or newer, and Abeera has Python 3.11.9. Ranges let pip choose a version that works with each person's Python.
- **Evidence:** Abeera's frozen run and cleaned results were made with numpy 2.4.6 and scipy 1.17.1 (Python 3.11.9). On 17 Nov she re-ran `clean_references.py` and `compare_wave_methods.py` on branch `cleanup/repo-tidy`, and every CSV and JSON file was byte-for-byte identical. Mehroz also reproduced the results with Python 3.15. So the results do not depend on these exact versions.
- **Status:** ACTIVE

---

## Part 5: Model training

### D-20: Resample every subject to exactly 30 fps before training
- **Date / who:** 20 Nov 2026, Dua (`resample_to_30fps.py`)
- **Decision:** Before training with rPPG-Toolbox, make a 30 fps copy of all 42 subjects in `DATASET_2_30fps/`. Video frames are blended from the two nearest frames, the PPG wave is interpolated, and the HR line takes the nearest value. The video is saved lossless (FFV1). The original `DATASET_2` is not changed.
- **Why:** The toolbox assumes every UBFC video is 30 fps. Our videos are 28.7–30.0 fps, and subjects 25, 26 and 27 are about 23.2–23.4 fps. With the wrong fps the toolbox gets the heart rate wrong (about 29% too high for the 23 fps subjects), and its 45–150 BPM filter can cut out the real beat. The same rule is used for all subjects, so it is fair.
- **Evidence:** `outputs/frozen_run_log.txt` (real fps of every subject; frames = ground-truth samples for all 41 logged subjects). Test on a fake 23.3 fps video with a 90 BPM pulse: without the fix it reads 115.4 BPM, after the fix 90.2 BPM.
- **Repeated times:** The time line in `ground_truth.txt` is saved in milliseconds, so in 9 subjects two frames sometimes have the **same** time: subjects 1, 4, 5, 9, 10, 18, 37, 49 (once each; in subject 10 it is the last sample) and subject 46 (3 times). No time goes backwards. The script moves the repeated value to halfway before the next time (or one normal step ahead if it is the last sample). Subjects without repeats are not changed. Found with `check_time_line.py`; the count per subject is in `resample_report.csv` (`repeated_times_fixed`).
- **Note:** Our frozen POS results (D-12 to D-17) are **not** affected, because `rppg_frozen.py` reads the real fps of each video.
- **Result (20 Nov 2026, Dua's laptop):** all 42 subjects resampled; every subject has fps 30.0, frames = ground-truth samples, lossless check passed; about 20 GB in total. Frame counts before resampling match `outputs/frozen_run_log.txt`.
- **Status:** ACTIVE

### D-21: Train PhysNet, and prepare the videos with our own copy of the toolbox code
- **Date / who:** 21 Nov 2026, team (`preprocess_for_kaggle.py`, renamed `preprocess_for_physnet.py` in D-22; `check_face_box.py`)
- **Decision:** The deep model is PhysNet (rPPG-Toolbox), with the settings of the toolbox config `UBFC-rPPG_UBFC-rPPG_PURE_PHYSNET_BASIC.yaml` (DiffNormalized, 128-frame chunks, one fixed face box made 1.5x larger, 72x72). The videos are prepared on our laptop with `preprocess_for_kaggle.py`, then uploaded to Kaggle as one zip. *(Kaggle part REPLACED by D-22: we train on RunPod. Then back to Kaggle in D-26.)*
- **Why:** PhysNet is simple, works well on UBFC and makes the smallest files (about 5 GB). The toolbox itself needs Python 3.8 and mamba, which do not install on Windows, so the script copies the toolbox's preparation code exactly (commit b7500b8).
- **One change from the toolbox, the face box:** The toolbox runs a loose Haar detector on the first frame only and keeps the biggest box. On subject 1 it found 2 "faces" and picked the wrong one (chin, neck and chest). So the script uses the face rule of our POS pipeline instead (D-03, D-05): grey image, minNeighbors 5, faces at least 80 x 80, biggest face in each of the first 30 frames, median box. The script compares every box with the box in `outputs/frozen_run_log.txt` (the box that gave our POS results) and lists subjects that differ by more than 20 px, or have no POS box (subject 4), to check by picture with `check_face_box.py`. Pictures stay in `PreprocessedData/face_check/` and are never committed or shared.
- **Evidence:** On test videos, with the same face box, the script and the real toolbox made byte-for-byte identical files (10 of 10). Subject 1: toolbox box was on the chin and neck; the POS box `[286, 184, 147, 147]` is on the face, and POS got 0.32 BPM error on subject 1.
- **Status:** ACTIVE (where we train: see D-26)

### D-22: Train PhysNet on RunPod, not Kaggle
- **Date / who:** 23 Nov 2026, team
- **Decision:** PhysNet is trained on a RunPod GPU machine instead of Kaggle. The videos are still prepared on our laptop (D-21) and uploaded to RunPod as one zip. On RunPod we install the real rPPG-Toolbox at commit b7500b8 (the same version our preparation code copies) and train with `DO_PREPROCESS: False`, so it uses our prepared files. `preprocess_for_kaggle.py` is renamed to `preprocess_for_physnet.py`; the code and the files it makes did not change.
- **Why:** A friend of the team has RunPod credits. RunPod is a normal Linux machine, so the toolbox (Python 3.8 and mamba) installs there, and we can run its own training code directly.
- **Rule:** Keep data and results in `/workspace` (the part of the pod that is kept when the pod stops), and stop the pod when it is not training, because it uses credits every hour it runs.
- **Status:** REPLACED by D-26 (23 Nov 2026: we train on Kaggle after all)

### D-23: Preparation result: all 42 subjects ready, face box check passed
- **Date / who:** 23 Nov 2026, Dua (`preprocess_for_physnet.py --out D:\pp --zip`)
- **Decision:** Use this run as the training data: 42 subjects, 0 failed, **633 pieces** of 128 frames (1266 `.npy` files, 5.0 GB), zipped as `PreprocessedData_PhysNet.zip`.
- **Face box check:** 41 subjects have the same box as the POS run (0–1 px apart; subject 27 is 5 px apart, under the 20 px limit). Subject 4 has no POS box, so it was checked by picture with `check_face_box.py`: one face found, the green box covers the whole face. Subjects 1, 31, 33, 39, 41, 44 and 47 had a second "face" in some frames, but the biggest-face rule still picked the same box as POS.
- **Output folder must be short on Windows:** the toolbox's folder name is about 190 characters, so inside the project folder the file paths were longer than Windows' 260-character limit and saving failed (`[Errno 2] No such file or directory`). Fix: `--out D:\pp`. The folder name itself is not changed, because the toolbox looks for that exact name.
- **Evidence:** `D:\pp\preprocess_report.csv` (not committed: it is next to the face data).
- **Status:** ACTIVE

### D-24: PhysNet split: 5 validation, 10 test, 27 training subjects
- **Date / who:** 23 Nov 2026, Dua (`make_split_lists.py`, `configs/physnet_ubfc_healthsync.yaml`)
- **Decision:**
  - **Validation (5):** the POS debug subjects 1, 3, 8, 13, 22. They are used only to choose the best epoch (`USE_LAST_EPOCH: False`).
  - **Test (10):** 14, 15, 25, 30, 32, 33, 41, 42, 45, 47. Drawn once at random (Python `random.Random(2026).sample`) from the 37 unseen subjects, **before** any PhysNet result existed. The draw is final: it must not be repeated to get "nicer" subjects.
  - **Training (27):** all other subjects: 4, 5, 9, 10, 11, 12, 16, 17, 18, 20, 23, 24, 26, 27, 31, 34, 35, 36, 37, 38, 39, 40, 43, 44, 46, 48, 49.
  - The split is by **subject**: all pieces of one subject are in the same list, so the model is never tested on a face it trained on.
- **Why:** Same idea as D-10: the test subjects are the exam paper. The debug subjects were already used to build POS, so they are not a fair test, but they are fine for choosing the epoch. A random draw with a written seed means nobody picked easy or hard subjects by hand.
- **How:** The toolbox normally splits by position in a list (BEGIN / END). Instead, `make_split_lists.py` writes `train.csv`, `valid.csv` and `test.csv`, and the config points `FILE_LIST_PATH` to them. The toolbox reads exactly the files listed there when `DO_PREPROCESS` is False (`BaseLoader.load_preprocessed_data`, commit b7500b8).
- **Note on the test set:** it contains 3 subjects where POS failed (25, 41, 45; cleaned wave MAE 14.31, 6.58, 6.25 BPM), so it is not an easy test. POS must be scored on the same 10 subjects in the same way before the two are compared (see O-10).
- **Other settings:** the same as the toolbox file `UBFC-rPPG_UBFC-rPPG_PURE_PHYSNET_BASIC.yaml` (30 epochs, batch 4, learning rate 9e-3), except the test dataset is UBFC (the toolbox file tests on PURE).
- **Status:** ACTIVE

### D-25: On RunPod, install the toolbox without "mamba"
- **Date / who:** 23 Nov 2026, Dua
- **Decision:** Install the toolbox's requirements without `mamba-ssm` and `causal-conv1d`, and delete the one line `import neural_methods.trainer.PhysMambaTrainer` in `neural_methods/trainer/__init__.py`. Everything else is the toolbox at commit b7500b8.
- **Why:** mamba is only used by a different model (PhysMamba). But `main.py` loads every trainer when it starts, so without mamba the toolbox does not start. Building mamba needs a long CUDA compile that often fails. PhysNet does not use mamba at all, so removing it does not change PhysNet.
- **Evidence:** `neural_methods/model/PhysMamba.py` is the only toolbox file that imports `mamba_ssm`. On 23 Nov 2026 the toolbox `main.py` with this line removed ran our config from start to end on fake data in our exact file format (2 epochs, CPU): it read our 3 lists, trained, chose the best epoch on validation, tested, and saved predictions for exactly our 10 test subjects. See `RUNPOD.md`.
- **Status:** REPLACED by D-26. The mamba line is still removed on Kaggle; the rest of this RunPod install is no longer used.


### D-26: Train PhysNet on Kaggle after all (replaces D-22 and D-25)
- **Date / who:** 23 Nov 2026, team
- **Decision:** PhysNet is trained on Kaggle, not RunPod. Everything else stays the same: the prepared data (D-23), the split (D-24), and the toolbox at commit b7500b8.
  - `PreprocessedData_PhysNet.zip` is uploaded as a **private** Kaggle dataset.
  - `kaggle_train_physnet.ipynb` does everything: it finds the data, gets the toolbox, makes our lists, fills in our config, trains, tests and saves the results. Steps are in `KAGGLE.md`.
  - GPU: T4 (the toolbox trains on one GPU).
- **Changes needed for Kaggle, and why each one does not change PhysNet:**
  - **Kaggle's own Python and libraries** (PyTorch, NumPy, SciPy, OpenCV) instead of the toolbox's old Python 3.8 versions, which do not install on Kaggle's newer Python. Only the missing packages are installed: `yacs mat73 neurokit2 thop tensorboardX`.
  - **The mamba line is removed** from `neural_methods/trainer/__init__.py` (same reason as D-25: PhysNet does not use mamba).
  - **2 data-loading helper processes instead of 16** (`num_workers` in `main.py`). Kaggle has only 4 CPUs, and our test machine ran out of memory with 16. This changes only how fast files are read, not which data is used or its order.
  - **Config paths:** the data folder is filled in by the notebook, because Kaggle decides where an uploaded dataset appears.
- **Why:** Team decision. Kaggle is free and needs no credits. Training on a T4 is slower than on RunPod (estimated about 1–2 hours instead of 30–60 minutes), which is fine.
- **Rules:**
  - The Kaggle dataset and notebook stay **Private**: the data contains faces (D-02).
  - The notebook keeps the face data in `/tmp`, which Kaggle does not save. Only results go to `/kaggle/working` (the notebook output).
  - Delete the Kaggle dataset when the project no longer needs it.
- **Evidence:** On 23 Nov 2026 the whole notebook ran from start to end on fake data in our exact file format (2 epochs, CPU). It found the data both unzipped and as a zip, made the lists (27 / 5 / 10 subjects), trained, chose the best epoch on validation, tested, and saved predictions for exactly our 10 test subjects. Not tested: the real run on a Kaggle GPU.
- **Status:** ACTIVE

### D-27: On Kaggle, read the data through a link whose path has no word "input"
- **Date / who:** 24 Nov 2026, Dua
- **What went wrong:** The first real Kaggle run (version 1, 24 Nov) loaded our 3 lists correctly (409 / 72 / 152 pieces) and then failed at the start of epoch 0 with `FileNotFoundError: /kaggle/label/datasets/.../subject36_label9.npy`.
- **Why:** The toolbox finds each label file by replacing the word `input` with `label` in the **whole** path (`BaseLoader.py` line 594, commit b7500b8), not only in the file name. Kaggle keeps datasets in `/kaggle/input/...`, so the folder name was changed too, to `/kaggle/label/...`, which does not exist. Our fake-data test did not catch this because its folder path had no word "input".
- **Decision:**
  - The notebook makes a link (shortcut) to the data folder at `/tmp/healthsync/data_link/<folder name>` and the toolbox reads the data through it. No data is copied or changed.
  - `make_split_lists.py` now checks every label file exactly the way the toolbox finds it, and stops with a clear message if the data path contains the word "input". So this problem now stops in cell 5, before training.
- **Evidence:** On 24 Nov 2026 the fixed notebook ran from start to end on fake data placed at the same path as on Kaggle (`.../kaggle/input/datasets/k230825duashafiq/healthsync-ubfc-physnet/...`, read-only): lists 27 / 6 / 11 pieces, 2 epochs trained, best epoch chosen, test done, predictions saved. The old version fails on the same path.
- **Status:** ACTIVE

---

## Part 6: PhysNet results

### D-28: PhysNet result, scored the same way as POS
- **Date / who:** 24 Nov 2026, Dua (Kaggle run in an interactive session, T4 GPU; `compare_physnet_pos.py`)
- **Training:** 30 epochs in 35 minutes. Validation loss fell from 0.33 to **0.102 (best epoch 23)** and stayed about flat to the end (0.108), so the best epoch was not a lucky single point. Training loss kept falling (0.03 at the end): the model fits the training faces better than new faces, but validation did not rise. Plot: `outputs/physnet/HealthSync_UBFC_physnet_losses.pdf`.
- **The toolbox's own test score is NOT our result:** it says MAE 0.0, Pearson 1.0. We checked the saved predictions: they are real and differ from the true pulse (wave match 0.26–0.95 per subject). The toolbox gives one heart rate per whole video, in steps of about 0.9 BPM (FFT), and all 10 test subjects landed in the right step, so it rounds to 0. This number must not be quoted.
- **Input file:** the toolbox's `HealthSync_UBFC_physnet_outputs.pickle` needs PyTorch to open, so its numbers were also saved as `HealthSync_UBFC_physnet_outputs.npz` (plain NumPy, `--make-npz`). Both give exactly the same result; our laptops use the `.npz`.
- **Fair comparison (answers O-10):** `compare_physnet_pos.py` scores PhysNet exactly like POS: the same 30-second POS windows, the same filter and beat counting (`rppg_frozen.bandpass`, `peak_rate`), the same references, only the 10 test subjects (D-24), only windows where both have a value. Timing check: PhysNet's own true pulse in the same windows is on average 0.67 BPM from our cleaned reference, so the windows line up.

| Reference | Method | Windows | MAE (BPM) | RMSE | Pearson r | Subjects ≤ 5 BPM |
|---|---|---|---|---|---|---|
| Cleaned wave (MAIN) | POS | 327 | 3.16 | 5.29 | 0.902 | 7 / 10 |
| Cleaned wave (MAIN) | **PhysNet** | 327 | **0.86** | 1.59 | 0.993 | 10 / 10 |
| Original wave | POS | 327 | 3.67 | 6.02 | 0.871 | 7 / 10 |
| Original wave | **PhysNet** | 327 | **1.78** | 4.20 | 0.942 | 9 / 10 |

- **Per subject (cleaned reference, MAE in BPM):** PhysNet is much better on the 3 subjects where POS failed: 25 (13.91 → 0.22), 41 (6.58 → 1.99), 45 (6.12 → 0.09). POS is slightly better on 32 (0.40 vs 1.45) and 33 (0.50 vs 1.79). File: `outputs/physnet/comparison/per_subject_physnet_vs_pos.csv`.
- **Limits (must be said with the result):**
  - Only **10 test subjects** (about 5 minutes of video in total).
  - **Same dataset:** PhysNet was trained on 27 other UBFC subjects with the same camera, room and light. POS was not trained at all. A good UBFC result does not show that PhysNet works on other cameras or people; PURE / MMPD and our own recordings must test that (O-06).
  - The cleaned reference still needs the supervisor's approval (O-01), so the original-reference row is shown next to it.
  - On these 10 subjects POS has 3.16 BPM, higher than its 2.86 BPM on all 37 unseen subjects, because 3 of its failures are in this test set.
- **Decision:** PhysNet (epoch 23) is our deep model for UBFC. Report it with the table above and its limits, never with the toolbox's 0.0. Model file `HealthSync_UBFC_physnet_Epoch23.pth` stays on our laptops (not in Git, D-26).
- **Status:** ACTIVE
---

## Open decisions (not decided yet)

| ID | Question | Notes |
|---|---|---|
| O-01 | Does the **supervisor** agree with the reference fixes (D-14, D-16)? | Must be asked **before** we use 2.86 BPM as the main number. |
| O-02 | Turn on the **extra file rule** (also drop value 127 and 10 s after a dropout)? | Exists in `clean_references.py` as `EXTRA_FILE_RULE = False`. Team has not agreed. |
| O-03 | Use **one file-HR rule everywhere**? | `analyze_frozen.py` still uses 40–220. For now the README marks `outputs/analysis/` as history only and quotes `outputs/frozen_cleaned/`. Decide whether to also update `analyze_frozen.py`. |
| O-04 | **"Pass" threshold**: is 5 BPM error the line between pass and fail? | `PASS_MAE = 5.0` in `clean_references.py`, comment says "agree this with the team". |
| O-05 | Why do **group (c)** subjects fail (26, 25, 18, 38, 41, 45, 39)? | 25 and 26 were recorded at about 23 fps (others about 30). 38 = slow drift and hair, 41 = movement and glasses. The method can **not** be changed on these subjects (D-10). Any new method must be built on another dataset first. |
| O-06 | Test **CHROM** and a second dataset (**PURE**) | Planned in D-01 and D-11, not started. |
| O-07 | **Reference sensor** for our own phone recordings | Polar H10 (about PKR 40,000) or finger oximeter (about PKR 4,000). |
| O-08 | **Subject 24** gives 4.19 on Mehroz's laptop vs 4.03 in our CSV | On 17 Nov Abeera's laptop also gave 4.03 (same as Dua's), so Mehroz's local `subject24/ground_truth.txt` probably differs. Mehroz should compare his file with Abeera's. Subject 24 also changed the most after cleaning (1.34 → 2.58 BPM), together with subject 46 (0.48 → 2.22). |
| O-09 | **Remove the face images from old Git history** | Needs `git filter-repo` and a force push; everyone must clone again afterwards. Team must agree first. |
| O-10 | ~~How to compare PhysNet with POS fairly~~ | **Answered in D-28** (`compare_physnet_pos.py`: same windows, same beat counting, same references, same 10 test subjects). |