# ECG Photo Module - Decisions Log

Only the important decisions, and why each one was taken. Newest at the bottom.

---

### D1 - Work on the ECG photo module for the 7 Dec presentation (1 Dec 2026)
- **Decision:** Build the ECG photo module now.
- **Why:** The rPPG heart-rate module is waiting on datasets (PURE, MMPD) and the oximeter. The ECG module can be finished by 7 Dec with a free, ready dataset.
- **Note:** Proposal v4 lists ECG as a stretch module, so we must explain this change.

### D2 - Dataset: Mendeley "ECG Images dataset of Cardiac Patients", Version 2 (1 Dec 2026)
- **Decision:** Use Version 2 only (929 images, 4 groups: Normal 284, MI 240, Abnormal Heartbeat 233, History of MI 172).
- **Why:**
  - Real ECG reports from Pakistani patients (Ch. Pervaiz Elahi Institute of Cardiology, Multan).
  - Already images, which is what our module takes.
  - Has a published paper (Data in Brief, 2021), labels checked by doctors.
  - Free, downloads at once, no waiting for approval.
- **Not Version 1:** it also has COVID-19 images, which we do not need.
- **Link:** https://data.mendeley.com/datasets/gwbz3fsgp8/2

### D3 - Not using PTB-XL based datasets for now (1 Dec 2026)
- **Decision:** Leave PTB-XL, ECG-Image-Database, PTB-XL-Image-17K and PMcardio for later.
- **Why:** Their labels do not match our 4 groups, they are very large, and most images are computer-made. Not possible to do well before 7 Dec.
- **Plan:** Use them in FYP-2 for more training data and outside testing.
- **Update (2 Dec 2026):** Changed. PTB-XL signals are now used in Part B and Part C, drawn as images inside Kaggle (see D16 and D18). PMcardio is planned as a phone-photo test (D20).

### D4 - Part A first, Part B only if time is left (1 Dec 2026)
- **Part A (must do):** 4-group model on Mendeley, 5-fold results, Grad-CAM, demo.
- **Part B (bonus):** Normal vs Abnormal model, trained with some PTB-XL-Image-17K images, tested on PMcardio phone photos.
- **Rule:** Start Part B only if Part A is done by the end of 4 Dec. Stop Part B by the evening of 5 Dec if it is not finished.
- **Why:** Part A alone is a complete module. Part B has more things that can go wrong.

### D5 - Model: EfficientNet-B0, pre-trained on ImageNet (1 Dec 2026)
- **Decision:** One model only, using transfer learning.
- **Why:**
  - Small dataset (929 images), so a pre-trained model is needed to avoid memorising.
  - Light and fast: trains quickly on a Kaggle GPU and can later run on a phone.
  - Other papers have used CNN models on this same dataset, so results can be compared.

### D6 - Testing method (1 Dec 2026, changed 2 Dec 2026)
- **Decision:** 5-fold cross-validation on all 491 different images. Every image is tested exactly once, by a model that did not train on it. No separate test set.
- **Metrics:** Accuracy and macro F1 (mean +- std over folds), confusion matrix on all images, and a Normal vs Abnormal result (sensitivity and specificity).
- **Why changed:** After removing copies (D9), MI has only 30 images. A separate 15% test set would have only 4-5 MI images, which gives an unreliable score.

### D7 - Augmentation, no flipping (1 Dec 2026)
- **Decision:** Small tilt, shift, light and contrast change, blur, perspective change, and some grayscale.
- **Why:** The dataset images are clean scans. Users will send phone photos. Augmentation makes the training images look more like phone photos.
- **No flip:** a flipped ECG is not a real ECG.

### D8 - Cut the header and footer, keep only the ECG grid (1 Dec 2026)
- **Decision:** Cut the top 20% and the bottom 4% of each image.
- **Why:** The header has an ID number and the footer has the date, time and a heart-rate number. If one group was printed on the same day, the model could learn the date or ID instead of the heart waves (a shortcut).
- **Checked:** One image from each group (Normal, MI, HB, PMI) was opened. All 4 have the same header layout, so the layout itself is not a shortcut.

### D9 - Remove exact copies of images (1 Dec 2026, finding confirmed 2 Dec 2026)
- **Decision:** Find exact copies by file content (MD5). Keep one copy. If the same image is in two different groups, remove it completely.
- **Finding:** The dataset has 928 files but only **491 different images**:

  | Group | Files | Different images | Copies |
  |---|---|---|---|
  | Normal | 284 | 142 | each image 2 times (e.g. Normal(5) = Normal(147)) |
  | MI | 239 | 30 | each image 8 times (one 7 times), e.g. MI(12) = MI(102) = MI(132) |
  | HB | 233 | 233 | no copies |
  | PMI | 172 | 86 | each image 2 times (e.g. PMI(30) = PMI(116)) |

- **Checked:** Opened MI(12) and MI(102) side by side: same patient ID (177052), same date and time, same waves.
- **Why:** If a copy is in both training and testing, the model just remembers it and the score looks much better than it really is. Very high scores reported on this dataset may be affected by this.
- **Saved as proof:** `duplicate_copies.csv` and `image_counts.csv` in the results.

### D10 - Trust rule: "Retake photo" (1 Dec 2026)
- **Decision:** Ask the user to retake the photo if the model is less than 60% sure, the photo is too blurry, or the photo is too dark.
- **Why:** Same idea as the trust score in the other HealthSync modules. A bad photo should not give a result.

### D11 - Train on Kaggle (1 Dec 2026)
- **Decision:** Train on Kaggle with a GPU T4.
- **Why:** Free GPU, same platform the team already uses for the rPPG model.

### D12 - Class weights (2 Dec 2026)
- **Decision:** Give each group a weight in the loss: groups with fewer images count more (MI the most).
- **Why:** After removing copies, MI has 30 images and HB has 233. Without weights the model could ignore MI.

### D13 - Fixed number of epochs, keep the last model (2 Dec 2026)
- **Decision:** Train every fold for 20 epochs and keep the final model. The validation score is only watched, not used to pick the "best" epoch.
- **Why:** With no separate test set (D6), picking the best epoch on the validation part would make the score look slightly better than it really is.

### D14 - Also report Normal vs Abnormal (2 Dec 2026)
- **Decision:** From the same 4-group model, also report Normal vs Abnormal (MI, HB and PMI together): accuracy, sensitivity, specificity.
- **Why:** This is the main screening question ("should this person see a doctor?"), and it has more data per group (142 vs 349), so the result is more stable.

### D15 - Team will try to finish Part B too (2 Dec 2026)
- **Decision:** Aim to finish Part A and Part B before 7 Dec.
- **Rule kept from D4:** Part A comes first. Start Part B only when Part A is fully done (results, Grad-CAM, demo).
- **Change to the Part B plan:** PMcardio is one 33.9 GB zip file, too big to download and upload in time. New plan: download the PTB-XL signals directly inside Kaggle (no laptop download), draw ECG images from them in the same layout as our dataset, and take labels from the PTB-XL label file. Final Part B dataset choice to be confirmed before starting.

## Part A results (2 Dec 2026, first full run on Kaggle)
- **Data:** 491 different images, 5-fold cross-validation, 20 epochs per fold, about 7 s per epoch on GPU T4.
- **4 groups:** accuracy **0.933 +- 0.023**, macro F1 **0.904 +- 0.012** (mean +- std over folds). On all 491 images together: accuracy 0.933, macro F1 0.907.

  | Group | Recall | Precision | F1 |
  |---|---|---|---|
  | Normal | 0.993 (141/142) | 0.953 | 0.972 |
  | MI | 0.867 (26/30) | 0.812 | 0.839 |
  | Abnormal Heartbeat | 0.918 (214/233) | 0.968 | 0.943 |
  | History of MI | 0.895 (77/86) | 0.856 | 0.875 |

- **Normal vs Abnormal:** accuracy **0.984**, sensitivity **0.983** (6 of 349 abnormal missed), specificity **0.986** (2 of 142 normal wrongly flagged).
- **Most common mistake:** Abnormal Heartbeat and History of MI mixed up (16 images).
- **Shortcut checks:**
  - Grad-CAM: red areas are on the heart waves (mostly the chest leads V1-V6, and lead III), not on text or empty grid.
  - Covering the left 5% of every image (calibration marks and lead names) did not change the score (accuracy 0.933 -> 0.933; 2 of 491 predictions changed).
- **Limits:** One hospital, one ECG machine, clean scans. MI has only 30 images, so its score is less reliable. Labels were not checked by us.

### D16 - Part B design: PTB-XL drawn as ECG images, Normal vs Abnormal (2 Dec 2026)
- **Why Part B:** A teammate pointed out that 491 ECGs from one hospital is very little data. The real question is not size in GB but how many different patients and places the data comes from.
- **Data:** PTB-XL (Germany, 21,799 ECGs from 18,869 patients, labels by cardiologists). PTB-XL gives signals, so we draw them as ECG report images in the same layout as Mendeley (3 x 4 leads + long lead II, pink grid, 25 mm/s, 10 mm/mV).
- **Labels:** Normal = only NORM. Abnormal = MI, STTC, CD or HYP without NORM. ECGs with no diagnosis, or NORM mixed with something else, are left out.
- **Split:** PTB-XL's own folds keep each patient in one fold: train from folds 1-8 (3,000 Normal + 3,000 Abnormal), watch fold 9, test on fold 10 (500 + 500).
- **Two tests:** (1) Part A model on PTB-XL test ECGs, (2) new Part B model on all 491 Mendeley ECGs. This shows, with data, how much the bigger dataset helps on ECGs from another country.
- **Download:** inside Kaggle (no laptop download). If the full zip fails, only the needed ECG files are downloaded.

## Part B results (2 Dec 2026, notebook `ecg_part_b.ipynb`)
- **Training:** 6,000 drawn PTB-XL ECGs, 8 epochs (about 97 s per epoch on GPU T4). Watch set (fold 9): accuracy 0.874, AUC 0.951 at the last epoch, no sign of memorising.
- **Normal vs Abnormal, 4 tests** (AUC: 0.5 = guessing, 1.0 = perfect):

  | Model | Tested on | Accuracy | Sensitivity | Specificity | AUC |
  |---|---|---|---|---|---|
  | Part A (491 Mendeley) | Mendeley (5-fold, same hospital) | 0.984 | 0.983 | 0.986 | - |
  | Part A (491 Mendeley) | PTB-XL test (1,000, other country) | **0.670** | 0.744 | 0.596 | 0.749 |
  | Part B (6,000 PTB-XL) | PTB-XL test (1,000, same country) | 0.868 | 0.820 | 0.916 | 0.940 |
  | Part B (6,000 PTB-XL) | Mendeley (491, other country) | **0.764** | 0.768 | 0.754 | 0.848 |

- **Part B on Mendeley, share called Abnormal by group:** History of MI 0.977, MI 0.833, Abnormal Heartbeat **0.682**, Normal 0.246 (35 of 142 false alarms).
- **What this shows:** Each model works well on the kind of data it learned from, and much worse on ECGs from another country. 491 ECGs from one hospital are not enough for a real app.
- **Likely reasons:**
  - PTB-XL "Abnormal" also has problems that Mendeley does not have (ST/T changes, conduction problems, thick heart muscle), and Mendeley "Abnormal Heartbeat" is mostly rhythm problems, which Part B labels did not include.
  - Different hospitals, machines and patients.
  - Drawn images are a bit cleaner than real scans.

### D17 - Checked which lead is the long bottom lead in Mendeley (2 Dec 2026)
- **Why:** Part B always drew lead II at the bottom. One Mendeley image looked like lead III, so we checked all of them. If one group always had lead III, the model could use that as a shortcut.
- **How:** Read the printed label of the bottom lead in all 491 different images by code (counting the letters "II" vs "III"), and checked 12 images by eye.
- **Finding:**

  | Group | Lead II | Lead III | Unclear | Share with III |
  |---|---|---|---|---|
  | Normal | 92 | 45 | 5 | 33% |
  | MI | 23 | 7 | 0 | 23% |
  | Abnormal Heartbeat | 149 | 69 | 15 | 32% |
  | History of MI | 60 | 25 | 1 | 29% |

  "Unclear" = the wave runs over the label, so the code could not read it.
- **Result:** About 2 of 3 ECGs show lead II and 1 of 3 lead III, with the same mix in every group. **Not a shortcut.** Part B (always lead II) matched most of Mendeley, so this was not the main reason for its 76%.
- **Used in Part C:** the drawn ECGs show lead III in 31% of images, like Mendeley.
- **Saved as proof:** `results/rhythm_lead_counts.csv` (one line per image).

### D18 - Part C design: one model trained on Mendeley + PTB-XL together (2 Dec 2026)
- **Why:** Part B showed that each model only works well on its own kind of data. Training on both should give a model that works on more than one hospital and country.
- **Model:** Same EfficientNet-B0 (D5), but with **two outputs**:
  - 4 groups (Normal, MI, HB, PMI): learned from Mendeley only, because PTB-XL has no such labels.
  - Normal vs Abnormal: learned from Mendeley and PTB-XL.
- **New PTB-XL labels (rhythm problems added):**
  - Normal = diagnosis only NORM, normal sinus rhythm (SR), and no rhythm problem or extra beats.
  - Abnormal = a heart problem (MI, STTC, CD, HYP) without NORM, **or** any rhythm problem / extra beats (AFIB, AFLT, SVTAC, PSVT, SVARR, BIGU, TRIGU, PACE, PVC, PRC(S)).
  - Everything else is left out. 20,267 ECGs have a clear label (7,712 Normal, 12,555 Abnormal; 3,028 of the Abnormal have a rhythm problem).
  - Why: Part B caught only 68% of Mendeley "Abnormal Heartbeat", probably because it never learned rhythm problems.
- **Better drawing, measured from real Mendeley images:** row positions, column line positions and height (tall lines from row 1 to row 3), grid size (about 7.9 px per mm), dotted and solid grids, thin lead labels, bottom lead II or III (D17).
- **Data:** PTB-XL train 8,000 ECGs (4,000 + 4,000, folds 1-8), test 1,000 ECGs (500 + 500, fold 10). No patient is in both.
- **Training:** 10 epochs. Each epoch uses 1,000 Mendeley images (from the training folds only, repeated with augmentation) and 3,000 PTB-XL images, so the small Mendeley set is not drowned out.
- **Fair comparison in the same run:** two models on exactly the same 5 Mendeley folds and the same PTB-XL test set:
  - **A-only:** Mendeley only (Part A recipe)
  - **Combined:** Mendeley + PTB-XL

  The only difference is the PTB-XL data.
- **Saved for Part D:** `partc_ptbxl_train_ids.csv` and `partc_ptbxl_test_ids.csv` (which PTB-XL ECGs were used), so the phone-photo test can skip ECGs the model has already seen.

## Part C results (2 Dec 2026, notebook `ecg_part_c.ipynb`)

| Test | A-only | **Combined** |
|---|---|---|
| Mendeley 4 groups, accuracy (mean +- std over folds) | 0.945 +- 0.018 | **0.951 +- 0.011** |
| Mendeley 4 groups, macro F1 | 0.925 | **0.926** |
| Mendeley Normal vs Abnormal, accuracy | 0.986 | 0.980 |
| Mendeley sensitivity / specificity | 0.983 / 0.993 | 0.980 / 0.979 |
| **PTB-XL Normal vs Abnormal, accuracy** | 0.725 | **0.864** |
| PTB-XL sensitivity / specificity | 0.622 / 0.828 | **0.774 / 0.954** |
| PTB-XL AUC | 0.807 | **0.942** |

- **Mendeley:** both models are about equal. The differences are 3 images out of 491, which is too small to count. Adding PTB-XL did **not** hurt the Pakistani results.
- **PTB-XL:** the Combined model is much better: accuracy 0.725 -> 0.864, false alarms 86 -> 23 of 500, missed abnormal 189 -> 113 of 500.
- **Combined model, Mendeley 4 groups (recall):** Normal 140/142, Abnormal Heartbeat 223/233, History of MI 81/86, MI 23/30.
- **Combined model on PTB-XL, share of abnormal caught by kind:** heart problem + rhythm 0.943, heart problem only 0.742, rhythm problem only 0.679.
- **Grad-CAM:** in all 8 examples (4 PTB-XL, 4 Mendeley) the red areas are on the heart waves, not on text, labels or empty grid.
- **Note:** A-only here (0.945) is a bit higher than Part A (0.933) because the recipe is slightly different (10 epochs with sampled images, two outputs, different fold order). Both are 5-fold results on the same 491 images.
- **Limits:**
  - Still misses 23% of abnormal PTB-XL ECGs (rhythm-only problems are the hardest).
  - All tests so far use clean scans or drawn images, not phone photos.
  - MI has only 30 images, so its score changes by about 3% per image.

### D19 - Final model: Part C "Combined" (2 Dec 2026; replaced by D24)
- **Decision:** The app uses the Part C Combined model: all 5 fold models (`models/ecg_partc_combined_fold0.pt` to `fold4.pt`), with their answers averaged.
- **Why:** It keeps the Mendeley result (0.951 for 4 groups, 0.980 for Normal vs Abnormal) and is much better on ECGs from another country (0.864 vs 0.725). Averaging 5 models is usually more stable than one.
- **Not decided yet:** whether to make the model say "Abnormal" more easily (a lower cut-off than 50%), to miss fewer sick patients. This must be chosen on data that is not used for the final test, so the score stays honest.

### D20 - Part D plan: phone-photo test with PMcardio (2 Dec 2026)
- **What PMcardio is:** 6,000 images of only **100 PTB-XL ECGs**: photos from different phones, bent and crumpled paper, scans, and photos of screens. One 33.9 GB zip, with no diagnosis labels.
- **Decision:** Use it only for **testing**, not training. It adds only 100 new ECGs, but it is the only real phone-photo data we have.
- **Plan:**
  - Read `metadata.csv` and a sample of photos from the zip without downloading all 33.9 GB.
  - Get each photo's label from PTB-XL using its ECG number (same rules as D18).
  - **Skip every ECG used in Part C training** (`partc_ptbxl_train_ids.csv`).
  - Expected: about 50-60 safe ECGs, 6-10 photos each, about 400-600 photos.
- **Report honestly:** count ECGs, not photos (60 photos of one ECG are still one patient). With about 55 ECGs the result is a yes/no check, roughly +- 10%.
- **Update (3 Dec 2026):** PMcardio has 6,600 pictures of 100 PTB-XL ECGs in 60 folders. Only 7 folders are real camera pictures (`photos_iphone`, `photos_samsung`, `photos_doogee`, `photos_bents`, `photos_crumbles`, `photos_scans`, `photos_screens`); the other 53 are computer-made changes (blur, brightness, JPEG, rotation, noise). The ECGs are printed in 6 layouts: 6x2, 3x4+1R (like Mendeley), 3x4, 12x1, 3x4+3R, 6x2+1R.

### D21 - Part E: real photos from a doctor, for testing only (2 Dec 2026)
- **Status:** A doctor has been asked for ECG photos. She may send photos only, without a diagnosis.
- **Rules:**
  - Test only, never train on them (the fairest test we will have: a new hospital and real phone photos).
  - Hide the patient name and ID before saving.
  - Keep them out of Git (`ecg_module/test_photos/` must be added to `.gitignore`).
- **Labels:** Needed to measure accuracy. Options:
  - the diagnosis printed by the ECG machine (say so in the report, because it is not always right)
  - ask the doctor only "which ones are normal?"
  - ask another doctor
- **Without labels:** use the photos only to check that the app works, the "Retake photo" rule, and Grad-CAM. No accuracy.

---

## Part D results (3 Dec 2026, notebook `ecg_part_d.ipynb`)
- **Bug found and fixed first:** the first two runs used the wrong column ("Image ID" = the number printed on the paper, 1-100) as the PTB-XL ECG number. The labels and the "skip trained ECGs" list were wrong, so **those results were thrown away**. The fixed notebook reads the number from "ECG ID" (e.g. `LPAE_11666_hr` = PTB-XL ECG 11666) and checks it against the PTB-XL file names (100% match).
- **Test set:** 100 PMcardio ECGs. Skipped: 20 used in Part C training, 8 from a patient used in training, 6 with an unclear label. **66 safe ECGs (7 Normal, 59 Abnormal)**, 4 photos each = 264 photos (1.21 GB read instead of 33.9 GB).
- **Results, Normal vs Abnormal, per ECG** (main number; 5 Part C models averaged):

  | How the photo was prepared | Accuracy | Sensitivity | Specificity | AUC |
  |---|---|---|---|---|
  | whole photo, stretched | 0.894 | 1.000 | **0.000** | 0.729 |
  | whole photo, white borders | 0.894 | 1.000 | **0.000** | 0.465 |
  | Part A crop (top 20%, bottom 4%) | 0.894 | 1.000 | **0.000** | 0.729 |
  | **grid crop (D22)** | 0.894 | 1.000 | 0.000 | **0.864** |
  | grid crop, grey | 0.909 | 1.000 | 0.143 | 0.801 |

  Per photo, normal photos called Normal: 0 of 28 for the first three, 3 of 28 (grid crop), 4 of 28 (grid crop, grey). The model asked for a retake on only about 4-5% of photos.
- **What this shows:**
  - **The model does not work on real phone photos yet.** It calls almost every photo "Abnormal", including all 7 normal ECGs, and it is 70-85% sure, so the retake rule (D10) almost never triggers.
  - **The accuracy of 0.89 is misleading:** 59 of the 66 ECGs are abnormal, so a model that always says "Abnormal" also gets 0.89. This is why we always report sensitivity and specificity.
  - **Cutting out the grid helps the model see the difference:** AUC per ECG goes from 0.73 to 0.86. Abnormal ECGs get higher scores than normal ones much more often, but all scores are pushed up (normal photos about 77-81%, abnormal about 78-84%), so the 50% cut-off is in the wrong place.
- **Not done on purpose:** moving the cut-off (for example to 82%) on this same test. That would be fitting the test and would not hold on new photos. A cut-off must be chosen on separate data (D19).
- **Limits:** only 7 normal ECGs, so each one changes specificity by about 14%. The pattern is clear, the exact numbers are rough. **None of the 264 photos came from the 7 real camera folders:** the code used the same random order for every ECG, so all photos came from the same 8 computer-made folders (mostly JPEG compression 11% and 90%, lower resolution, noise). These are photos of printed paper with digital changes, so the finding stands, but real camera photos are tested in Part F.

### D22 - Find the ECG grid in a photo and cut it out (3 Dec 2026)
- **Why:** The model only learned from the ECG grid area. A photo also shows the table, paper edges, a QR code and text, which the model never saw.
- **How:** The grid is the only part of a photo with many long, thin, straight lines in both directions. The code:
  - keeps thin dark lines (not thick dark areas like the table or the QR code)
  - joins dotted grid lines and allows a tilt of about 5 degrees
  - takes the area where horizontal and vertical lines cross, then tightens the box
  - uses the whole picture if no grid is found

  It works for any grid colour.
- **Checks:**
  - 12 Mendeley scans: grid found in all 12, and the model gives the same correct answers as with the Part A crop.
  - 6 made-up photos (paper on a table, tilted 2-4 degrees, shadow): box on the grid in all 6.
  - **264 real PMcardio photos: grid found in 100%**, and the boxes were checked by eye on 12 examples.
- **Decision:** Photos are prepared with the grid crop from now on (it is in `ecg_part_d.ipynb`).
- **Not decided yet:** colour or grey (colour had the higher AUC, 0.864 vs 0.801; grey had slightly fewer false alarms).

### D23 - Part F: teach the model real phone photos (3 Dec 2026)
- **Why:** Part D showed that the Part C model calls almost every phone photo "Abnormal". The grid crop (D22) helped it see the difference, but it had never learned what photos look like.
- **How:** Continue training the 5 Part C fold models (not from zero) for 6 more epochs, learning rate 1e-4 (Part C: 3e-4). Each epoch mixes:
  - 1,000 Mendeley images (training folds only, as before)
  - 2,000 drawn PTB-XL ECGs (same 8,000 training ECGs as Part C): half in the Mendeley style, half in **new styles** (pink, green, blue, grey, yellow grids; 3x4+1R, 3x4, 6x2, 6x2+1R and 12x1 layouts)
  - 400 **real PMcardio photos**, only of the 28 PMcardio ECGs whose patient was already in Part C training (so they could never be used for testing). 20 photos per ECG, all 7 real camera folders first, all grid-cropped (D22). Normal and Abnormal photos are picked equally often.
  - Stronger photo-like changes during training: shadows on one side, bigger colour changes, more grey pictures, more tilt and perspective.
- **Only 1 of the 28 PMcardio training ECGs is normal**, so all real "normal photos" came from one patient. That is why only 400 photos per epoch were used: with 1,000, that one ECG would be repeated far too often.
- **Fair test, same pictures for Part C and Part F:** the 66 safe PMcardio ECGs (7 Normal, 59 Abnormal; no patient in any training), 10 photos each = 660 photos, of which 468 are real camera photos; the same 5 Mendeley folds; the same 1,000 PTB-XL test ECGs.
- **Practical problems solved on the way:**
  - The PMcardio server (Zenodo) blocks computers that send too many requests. Downloads now use 1 request per photo, at most 1 per second, and wait when the server is busy.
  - The first results step gave "NaN" because testing used the GPU's half-precision mode. Testing now runs in full precision (`ecg_part_f_results.ipynb`); the trained models were not affected.
  - `ecg_pmcardio_download.ipynb` (CPU only) can download and save the test photos once, so a slow server does not waste GPU hours.

## Part F results (3 Dec 2026, notebooks `ecg_part_f.ipynb` and `ecg_part_f_results.ipynb`)
- **Training:** about 46 s per epoch. Last epoch, Mendeley test fold: 4 groups 0.959-0.980, Normal vs Abnormal 0.969-0.990 in all 5 folds, so the model did not forget the Mendeley ECGs.
- **Part C vs Part F on exactly the same pictures** (cut-off 50%):

  | Test | Part C | **Part F** |
  |---|---|---|
  | Mendeley 4 groups, accuracy / macro F1 | 0.951 / 0.926 | **0.967 / 0.949** |
  | Mendeley Normal vs Abnormal, accuracy | 0.980 | 0.982 |
  | PTB-XL test (1,000), accuracy | 0.864 | **0.876** |
  | PTB-XL sensitivity / specificity | 0.774 / 0.954 | 0.802 / 0.950 |
  | PMcardio photos per ECG (66): specificity | **0/7 = 0.000** | **3/7 = 0.429** |
  | PMcardio photos per ECG: sensitivity | 59/59 = 1.000 | 59/59 = 1.000 |
  | PMcardio photos per photo (660): specificity / sensitivity | 0.071 / 0.988 | **0.386** / 0.986 |
  | PMcardio photos per photo: AUC | 0.765 | **0.841** |
  | Real camera photos per photo (468): specificity / sensitivity | 3/49 = 0.061 / 0.995 | **18/49 = 0.367** / 0.981 |
  | Real camera photos per photo: AUC | 0.754 | **0.831** |
  | Photos where the model asks for a retake (D10) | 4.1% | 2.7% |

- **Real camera folders, normal photos called Normal (out of 7) - Part C -> Part F:** bent paper 2 -> 3, crumpled 0 -> 3, Doogee 1 -> 4, iPhone 0 -> 2, Samsung 0 -> 3, scans 0 -> 3, **screens 0 -> 0**. Abnormal photos caught stayed 56-61 of 57-61 in every folder, except crumpled paper (59 -> 53 of 59).
- **What this shows:**
  - Training with photos helps: on real camera photos, normal photos called Normal went from 6% to 37%, and the AUC from 0.75 to 0.83, while almost all abnormal photos are still caught.
  - Nothing got worse on scans and drawn ECGs: Mendeley and PTB-XL are equal or slightly better.
- **Limits:**
  - **Still not good enough for real phone use:** about 6 of 10 normal photos are still called "Abnormal", and the retake rule almost never triggers (the model is too sure of itself).
  - Only 7 normal ECGs in the photo test, so 3/7 is a rough number.
  - Only 1 normal ECG for photo training. More photos of normal ECGs are the clearest next step (for example printed and photographed Mendeley ECGs: 142 are normal).
  - Photos of computer screens still fail completely.
  - PMcardio printouts are German-style; Pakistani phone photos (Part E) are still untested.

### D24 - Final model: Part F (3 Dec 2026, replaces D19)
- **Decision:** The app uses the **Part F** model: all 5 fold models (`models/ecg_partf_fold0.pt` to `fold4.pt`), with their answers averaged. Photos are prepared with the grid crop (D22).
- **Why:** Part F is equal or better than Part C on every test, on exactly the same pictures:
  - Mendeley 4 groups 0.967 (Part C 0.951), Normal vs Abnormal 0.982 (0.980)
  - PTB-XL 0.876 (0.864)
  - real camera photos: normal photos called Normal 37% (6%), AUC 0.83 (0.75), while abnormal photos are still caught (98%)
- **Still true:** on phone photos it is not good enough yet (see the Part F limits). The Part C models stay saved for comparison.

## Part G results (3 Dec 2026, notebook `ecg_part_g.ipynb`)
- Continued the 5 Part F models with ECG-Image-Database (PhysioNet): real printed ECGs, scanned and photographed
  with phones, 50% Normal / 50% Abnormal per epoch. Split fixed before training (D0 folds 1-8 / 9 / 10, D1 70/10/20).
- Same test pictures for Part F and Part G (per ECG, AUC):
  - ECG-Image test, phone photos of paper: Part F 0.68 -> Part G 0.94 (specificity at the validation cut-off 0.09 -> 0.71)
  - ECG-Image test, scans: 0.87 -> 0.96; photos of a screen: 0.70 -> 0.92
  - PMcardio 66 safe ECGs, real camera: 0.84 -> 1.00, 0/59 abnormal missed
  - Mendeley 4 groups (5-fold): 0.967 -> 0.963 (no loss)
- Limits:
  - Part G trained on the ECG-Image train split, so that test is easier for Part G than for Part F.
    PMcardio is the fairer test of new pictures, but it has only 7 Normal ECGs.
  - At the validation cut-off (0.379), 4 of the 7 PMcardio Normal ECGs were called Abnormal.
  - Retake rate (less than 60% sure) went up from 1.3% to 11%.
  - D1 (Emory) labels come from GE software, and D1 has no patient numbers.
  - The target (sensitivity >= 95% and specificity >= 80% on photos) is still NOT met.

### D25 - Final model: Part G (3 Dec 2026, replaces D24)
- **Decision:** The app uses the **Part G** model (`models/ecg_partg_fold0.pt` to `fold4.pt`, answers averaged),
  with the grid crop (D22) and the cut-off in `results/partg_cutoff.json`.
- **Why:** much better than Part F on every photo test, and no loss on Mendeley (see Part G results).

### D26 - Part H plan: longer training, TTA, then our own photos of printed Mendeley ECGs (3 Dec 2026)
- **H1** (`ecg_part_h.ipynb`, `USE_MENDELEY_PHOTOS = False`): continue the 5 Part G models for 8 more epochs
  (learning rate 5e-5, 2,400 ECG-Image pictures per epoch). At test time each picture is checked 5 times with
  small changes and the answers are averaged (TTA). Same split as Part G.
- **H2** (same notebook, `USE_MENDELEY_PHOTOS = True`): H1 + our own phone photos of 40 printed Mendeley ECGs
  (pages P01-P40: 20 Normal, 20 Abnormal, 4 + 4 per fold, list in `results/train_print_list.csv`).
  A photo is used only by the 4 fold models that already trained on that Mendeley ECG.
- **Test pages P41-P60** = the 20 ECGs from `pick_mendeley_prints.py`. Their photos are never uploaded to Kaggle.
  Each is tested only with the fold model that never saw that ECG (`model_to_use_for_test` in `*_print_page_folds.csv`).
- **How the model is chosen:** on VALIDATION only. In each fold the Part G model is also a candidate (epoch 0).
  Part H replaces Part G only if its validation AUC is at least 0.005 higher. The test results are looked at once.
- **Why:** in Part G the validation AUC was still rising at the last epoch, and no model has seen real photos of
  Pakistani (Mendeley-style) ECG paper yet, which is what the doctor's photos look like.

- **Choosing between H1 and H2 (written before any H result is seen):** the validation data (ECG-Image) is German and
  American ECGs, so it can not show the gain from photos of Pakistani ECG pages. Rule: take **H2** if its validation
  AUC is not more than 0.005 below H1 (and it passes the Part G rule above). Then test G, H1 and H2 ONCE on the photos
  of pages P41-P60 and on the doctor's photos, only to report the results. The model is not changed after that.
- **Ablation:** H2 minus H1 = the gain from our own photos; H1 minus Part G = the gain from longer training and TTA.

### D27 - Demo fixes: paper-first crop fallback, "too close to tell" group, honest chart (4 Dec 2026)
- **Crop fallback.** A WhatsApp photo of a Cardioline 12x1 ECG on a dark table gave a grid box covering 95% of the
  photo (E11: 98%), so the model read the table, header text and stamp too. Now, only when the D22 box is missing or
  covers 92% or more of the photo, the app first finds the white paper (Otsu threshold, largest bright part) and runs
  the D22 grid finder inside it. All other photos get exactly the same crop as before (checked: 37 of 39 test photos,
  18 doctor + 20 Mendeley prints + the WhatsApp photo, give identical crops and identical answers).
- **Effect on the WhatsApp ECG (machine text: sinus rhythm, lateral ST-T abnormality, possible ischemia):** abnormal
  88% -> 60.0% (just under the D10 line, so now RETAKE). The 88% was partly from reading the table. Groups now MI 49%,
  HB 33%. 12x1 is a layout the model never saw in training (format group C), so low confidence is expected.
- **E11 (doctor photo):** abnormal 79% -> 89%, groups MI 43% / HB 39%.
- **"Most likely group":** when the top two abnormal groups are less than 5 points apart, the app names both
  ("... or ... (too close to tell)") instead of picking one.
- **Chart:** `st.bar_chart` auto-scaled the axis (about 18%-39%), cutting the big bars and hiding small ones. Now an
  Altair bar chart with a fixed 0-100% axis and the percentage written on each bar.

### D28 - "Not sure" zone around the cut-off, chosen on validation (4 Dec 2026, rule written before any result)
- **Problem:** "not sure" was 40%-60% (D10), built around 50%, but the Part G Normal/Abnormal line is 37.9% (D25).
  So 38% was called Abnormal straight away while 55% was called "not sure".
- **Rule (fixed before running):** on Part G **validation** pictures only (PTB-XL fold 9 + 10% of Emory), phone photos
  of paper, per picture:
  - **low** = the highest value at or below 0.379 where at least **95%** of validation photos below it are truly Normal
    (at least 10 photos). Stricter on this side because calling a sick person Normal is the worse mistake.
  - **high** = the lowest value at or above 0.379 where at least **90%** of validation photos from it up are truly
    Abnormal (at least 10 photos).
  - App: below low = Normal, from high = Abnormal, in between = "not sure".
- **How:** notebook `notebooks/ecg_part_g_notsure_zone.ipynb` on Kaggle (test pictures never loaded). It first checks
  that its predictions give the same 0.379 cut-off as Part G, then writes `results/partg_notsure_zone.json`.
- **App:** `ecg_predict.py` uses the zone from that file. Without the file (or if it does not match the 0.379 cut-off),
  it keeps the old D10 rule.
- **Results (Kaggle run, 4 Dec 2026, Part G):** check passed (cut-off from these predictions 0.3791 = Part G file).
  1,040 validation pictures of 178 ECGs, 342 phone photos of paper. Zone: **Normal < 0.179, Abnormal >= 0.445**.
  | | old rule (D10 + D25) | new rule (D28) |
  |---|---|---|
  | "not sure" photos | 15% | 27% |
  | "Normal" answers right | 92% | 96% (54 photos) |
  | "Abnormal" answers right | 93% | 90% (197 photos) |
  Abnormal photos called Normal: 2 of 199. Normal photos called Abnormal: 19 of 143.
  **Reading:** safer "Normal" answers, but almost twice as many "not sure" photos, and the 96% rests on only 54
  photos. Not used in the app: the app moved to Part H + TTA (D29), so the zone must be chosen again for that model
  with the same rule. The rule is NOT changed after seeing this result.

### D29 - Final model: Part H1 + TTA (4 Dec 2026, replaces D25)
- Part H1 (`ecg_part_h.ipynb`, run `parth1`): the 5 Part G models trained 8 more epochs, best epoch per fold on
  validation AUC (kept epochs [6, 7, 1, 5, 2]); TTA = 5 small changes per picture, averaged.
- **Chosen on validation by the D26 rule** (gain >= 0.005): validation AUC Part G 0.930, Part H 0.943, Part H + TTA
  0.948. Cut-off (95% sensitivity on validation): **0.3505**; validation specificity 0.74 -> 0.87.
- **Test** (looked at once, phone photos of paper, per ECG, validation cut-off): Part G sens 0.939 / spec 0.706
  (10 missed / 37 false alarms of 165 / 126); Part H + TTA sens 0.933 / spec 0.786 (11 missed / 27 false alarms);
  AUC 0.939 -> 0.952. PMcardio real camera per ECG: same (sens 1.00, spec 0.43, 4 of 7 normal ECGs flagged).
  Mendeley 4 groups: 0.963 -> 0.957 (about 3 of 491 images). Targets (sens >= 0.95, spec >= 0.80) still NOT met.
- App: `ecg_predict.py` defaults to `ecg_parth1_fold*.pt` + `results/parth1_cutoff.json` (TTA from the file).
  TTA code in the app is the same as notebook cell 13. About 1.7 s per photo on a CPU (5 models x 5 looks).
- Doctor photos (smoke test only, no doctor labels yet): E02 (machine: normal) Part G Abnormal 0.69 -> Part H not
  sure 0.43; the WhatsApp Cardioline photo not sure 0.60 -> Abnormal 0.65; E17 Normal 0.20 -> Abnormal 0.36
  (just over the 0.35 cut-off, inside what a not-sure zone should catch).
- Still to do: choose the not-sure zone for Part H + TTA with the D28 rule (needs TTA on validation), unless H2
  replaces Part H1 first.

### D30 - Final model: Part H2 + TTA (4 Dec 2026, replaces D29)
- H2 = H1 + our own phone photos of printed Mendeley ECGs: 160 training photos (pages P01-P40 x 4 phones: Redmi Note 10,
  Galaxy A32, Galaxy A52, iPhone 14). The iPhone folder had 59 photos (P55 was not copied to the PC); its 40 training
  photos were added with `add_iphone_train.py`. Each photo is used only by the 4 fold models that trained on that ECG.
- Validation (choose model): H1 + TTA AUC 0.948, H2 + TTA AUC 0.944 = a tie by our 0.005 rule. Validation has no photos
  like ours, so it can not measure what H2 was built for. Chosen: H2, because it is the model trained on our kind of
  photos. Honest note: the ECG-Image test results of H2 had already been printed when this was decided.
- ECG-Image test (phone photos of paper, per ECG, validation cut-off 0.3595): sens 0.927 (12 missed of 165),
  spec 0.857 (18 false alarms of 126) vs H1 + TTA 0.933 / 0.786 (11 / 27). Specificity target (>= 0.80) met for the
  first time; sensitivity target (>= 0.95) still not met. PMcardio real camera: same as before (4 of 7 normal flagged).
- **Final test on our own photos, pages P41-P60** (never on Kaggle, 80 photos = 20 pages x 4 phones, each page checked
  only with the fold model that never saw that ECG; file `results/final_test_P41_P60.csv` + summary):
  | per photo | abnormal found | normal correct | AUC |
  |---|---|---|---|
  | Part G | 59/60 | 16/20 | 0.933 |
  | H1 + TTA | 60/60 | 16/20 | 0.958 |
  | H2 + TTA | 59/60 | 17/20 | 0.983 |
  Per page: all three 15/15 abnormal, 4/5 normal (normal page P41 flagged by every model). Small test (5 normal pages).
- Doctor photos (smoke test, machine labels only): H2 makes no wrong call on a labeled photo; faulty recordings E08 and
  E10 give "not sure". WhatsApp Cardioline photo: Abnormal 0.70.
- App: `ecg_predict.py` now defaults to `ecg_parth2_fold*.pt` + `results/parth2_cutoff.json`. About 1.4 s per photo on CPU.

### D31 - Part H3 = H2 with the app's crop (4 Dec 2026, rule written BEFORE the run)
- In H2 the old crop (D22) found the grid in only 62% of our own training photos; on the test photos it found 45 of 80
  (Galaxy A32 0/20, Redmi 5/20). The app's crop (D27) found 80/80. So the model trained on photos cut differently from
  what the app gives it.
- H3 (`notebooks/ecg_part_h3.ipynb`, run name `parth3`) = the H2 notebook with ONLY the crop changed to D27 (same code
  as the app: checked equal on 88 photos). Same data, seed, start (Part G models) and settings.
- **Rule:** H3 replaces H2 in the app unless its validation AUC (Part H + TTA) is below 0.939 (H2's 0.944 minus 0.005).
  The P41-P60 photos are reported, not used to choose. If H3 is chosen, the not-sure zone (D28 rule) is chosen for H3.

### D32 - App answers: NORMAL / ABNORMAL / NOT SURE / RETAKE (4 Dec 2026)
- RETAKE only when the ECG grid is not found (message says how to take a better photo). A photo the model is unsure
  about now gives NOT SURE ("show it to a doctor"), with the chance and the group chart still shown. Several photos of
  one ECG: all photos with a grid are averaged.
- App-only check `looks_like_no_ecg`: if the D22 grid box is missing or covers 92% or more of the photo AND no white
  paper is found, the photo is not read (RETAKE). It caught a random-noise picture and none of 120 real ECG pictures.
  `crop_grid` is unchanged, so the notebooks (H3) and the app still crop the same way.
- Known limit: other non-ECG pictures (e.g. 4 of 19 app screenshots) can still get an answer. A real "is this an ECG?"
  check is future work; in the demo, use only ECG photos.

### D33 - No more photos; demo and doctor-photo test ready (4 Dec 2026)
- **No new ECG photos will be taken.** The app must be complete by 5 Dec and the presentation is on 7 Dec, so we use
  the photos we already have. H2 stays in the app until the D31 rule picks H2 or H3.
- **Demo photos:** `test_photos/demo_photos/` holds one photo per group (Normal, MI, HB, PMI) from the test pages
  P41-P60 (never trained on) that H2 + TTA got right with a strong score, plus one real hospital ECG (E02) and
  two backups. Page P41 is left out because every model calls this normal page abnormal. See its README.
- **Demo accounts and test checklist:** `demo_prep/demo_accounts.md` (fake patients and doctors) and
  `demo_prep/test_checklist.md` (login, upload, all 4 answers, PDF, doctor review).
- **Doctor's photos:** `run_doctor_photos.py --model h2` (or `h3`) runs the model on the 17 test photos, turned upright
  with the `rotation` column, and writes `test_photos/doctor_photos/results_<model>.csv`. labels.csv is not changed.
  Scoring still waits for the doctor's labels (D21).

### D34 - "Not an ECG photo" check in the app (4 Dec 2026)
- A photo is not read (RETAKE: "This does not look like a photo of a paper ECG...") when D32 fires OR when less than
  20% of the cut-out grid looks like ECG paper (light and not very colourful, `paper_share` in ecg_predict.py).
- Checked on 133 real ECG pictures (our 80 test photos, raw iPhone photos, 18 doctor photos, the WhatsApp photo,
  20 Mendeley prints, 14 Mendeley originals): 133 accepted (lowest paper share 0.275, a dark doctor photo).
  47 non-ECG pictures (19 app screenshots, 27 scikit-image test pictures, noise): 42 stopped. Still passing: 3 white
  screenshots, a page of text, a grey photo. The 20% line was chosen on these same pictures (no separate test set).
- Tried and dropped: similarity to known ECGs in the model's own features, and a small classifier on those features:
  both stopped real doctor photos of new ECG formats.

### D35 - Full app (MVP) in the Glass Teal style (4 Dec 2026)
- `healthsync_app.py` (Streamlit): login for patients and doctors (the FAKE demo people of demo_prep/demo_accounts.md,
  password Demo@1234; new patients can sign up), patient profile, new ECG check, my results with the doctor's review,
  PDF report download (`hs_report.py`, fpdf2), doctor dashboard (review queue: abnormal and not sure first),
  review page (decision + note the patient sees), patient list. Data in `app_data/` (SQLite + photos, not on GitHub).
- Style from the Glass Teal design (teal #0F5257, glass cards, Figtree), theme in `.streamlit/config.toml`.
- Desktop: `HealthSync.bat` starts the app and opens it in its own Edge window (app mode).
- `app_demo.py` stays as the simple one-page demo.

### D36 - Final model: Part H3 + TTA (4 Dec 2026, replaces D30, by the D31 rule)
- H3 = H2 with the app's crop (D27) in training. Validation AUC (Part H + TTA) 0.943 >= 0.939, so by the D31 rule
  (written before the run) H3 replaces H2. Cut-off 0.3335 (chosen on validation), files `results/parth3_*`,
  models `models/ecg_parth3_fold0-4.pt`. Leak checks passed (0 common ECGs, patients, identical pictures).
- Final test on our 80 photos P41-P60 (one fold model per page, same folds as H2, `results/final_test_H2_H3.csv`):

| Model | Abnormal found | Normal correct | AUC | Group right (abnormal photos) |
|---|---|---|---|---|
| H2 + TTA | 59/60 | 17/20 | 0.983 | 53/60 |
| H3 + TTA | 59/60 | 17/20 | 0.988 | 57/60 |

  Both models got the same photos wrong (missed P51_sma525f; false alarms P41 x2, P42_m2101k7ag).
- Other tests: almost the same as H2. ECG-Image photos of paper, per ECG: H3 sens 0.927, spec 0.825 (22 false
  alarms) vs H2 0.927 / 0.857 (18). PMcardio 66 safe ECGs: both sens 1.00; H3 spec 0.43 (4/7 false alarms) vs H2 0.57.
- Honest summary: fixing the crop did not make Normal-vs-Abnormal better; H3 is a little better at the group and
  equal on our own photos. We follow the rule written before the run.
- App: `ecg_predict.py` defaults to `ecg_parth3` + `results/parth3_cutoff.json`; `MODEL_NAME = "Part H3 + TTA (D36)"`.
  Demo photos checked with H3: same answers as H2 (Normal 0.04, MI 0.94, HB 0.94, PMI 0.96; hospital E02 = NOT SURE 0.42).
- H2 files are kept (go back: prefix="ecg_parth2", cutoff_json="results/parth2_cutoff.json").

### D37 - Not-sure zone for H3 + TTA (4 Dec 2026, D28 rule unchanged)
- Notebook `notebooks/ecg_part_h3_notsure_zone.ipynb` on Kaggle: the 5 H3 models with TTA on the H3 VALIDATION
  pictures only (178 ECGs, 1,040 pictures, 342 phone photos of paper, grid found 100%). Check passed: the cut-off
  from these predictions is 0.3335 = the H3 file. Test pictures never loaded. Notebook TTA checked equal to the app's
  (same numbers on 2 demo photos).
- Zone (file `results/parth3_notsure_zone.json`): **Normal < 0.116, Abnormal >= 0.374, not sure in between.**

| Validation phone photos of paper (342) | old rule (cut-off 0.3335 + D10 40-60%) | new rule (D28) |
|---|---|---|
| "not sure" photos | 10% | 31% |
| "Normal" answers right | 93% (125 photos) | 97% (33 photos) |
| "Abnormal" answers right | 91% (182 photos) | 90% (204 photos) |
| abnormal photos called Normal | 9 of 199 | 1 of 199 |
| normal photos called Abnormal | 17 of 143 | 20 of 143 |

- Reading: far fewer sick people called Normal (9 -> 1), but 3 of 10 validation photos become "not sure", and the
  97% rests on only 33 photos. Validation pictures were also used by H3 to pick its epochs, so this is a bit optimistic.
- Our 80 test photos P41-P60 (one fold model per page, reported only): old rule 17/18 "Normal" right, 1 abnormal
  photo (P51_sma525f, 0.30) called Normal, 3 not sure; new rule 16/16 "Normal" right, 0 abnormal called Normal,
  2 not sure (P41_sma525f normal 0.29, P51_sma525f abnormal 0.30), 59/62 "Abnormal" right.
- Demo photos (all 5 models): Normal 0.04 = NORMAL, MI/HB/PMI 0.94-0.96 = ABNORMAL (unchanged). Hospital E02
  (machine text: normal, no doctor label) 0.42: was NOT SURE, is now ABNORMAL. Do not use it as a "not sure" example.
- App: `ecg_predict.py` reads the file automatically (no code change).

### D38 - "ECG lines not clear" check: blurry photos get RETAKE (4 Dec 2026)
- Why: a blurry laptop-camera photo of a phone screen showing an ECG photo (lines barely visible) got ABNORMAL 79%.
  The D32/D34 checks let it through because the grid and white paper were there.
- How (app only, crop unchanged): `sharpness` = variance of the Laplacian of the grey 320x576 crop. Below
  `MIN_SHARPNESS = 150` the photo is not read: RETAKE with its own message ("The ECG lines in this photo are not
  clear enough to read ... photo of a screen ..."). The photo preview says "ECG lines not clear (blurry photo)".
- Measured: that blurry photo 38. Real ECG pictures (80 test photos, 21 raw iPhone photos, 18 doctor photos,
  7 demo photos and the train prints): lowest 420, all still accepted. Blurring good photos: light blur (sigma about
  1 per 1500 px) still accepted (lowest 173); stronger blur (sigma 2+) stopped 13 of 16. Demo answers unchanged.
- Limit: the line 150 was chosen on these same pictures (no separate test set), and only one real bad photo was seen.

### D39 - Jury points: camera text, "why here?", face check, live-person checks, equal dashboard (6 Dec 2026)
- Camera text: the ECG page switch now says "Switch to camera" (not "this computer's camera"). The app is phone-first;
  on a phone the Upload button opens the phone's own back camera (sharp, focused, not mirrored).
- "Show where the AI looked" now also says WHERE in words (`hs_explain.focus_reason`): which heart line and which
  quarter of it glows; on the standard 4-row layout (3 rows of 4 leads + rhythm strip) the usual lead name and the side
  of the heart it looks at (fixed textbook table, no model writes these words); and a focus check: if less than half
  of the glow is on the heart-line rows (writing box, margins, shadow) the app warns. Grad-CAM shows where, not why,
  and the app says so. Lead names assume the photo is turned the right way. Tested on 4 saved crops: correct row
  found; a partial crop (3 rows) gets no lead names; glow put on the margin gets the warning.
  Fix (same day): on P45 (whole page in the crop) the ruled header line was counted as a 5th heart line, so line
  numbers were off by one and no lead names were given. Now, if more than 4 rows are found, the end row (top or
  bottom) with the fewest heartbeat spikes is dropped. Re-tested on 7 saved crops: P45 now 4 rows, others unchanged.
- Face check for heart rate (`hs_guard.py`, new table `face_codes`): the first good heart-rate check of an account
  saves a face code (SFace, 128 numbers, no picture). Later checks only run if the face matches (cosine >= 0.363,
  OpenCV model notes), only one face may be in the picture, and the face is re-checked every second during the
  measurement (3 misses in a row stop it). A stopped check saves nothing. A doctor can reset the face code
  (Patients page). Why: before this, anyone in front of the webcam was saved into the logged-in patient's history.
- Live-person checks: (1) random head turns (2 or 3 steps, left/right in random order) before measuring - a photo
  cannot move and a recorded video cannot know the order; (2) background check - the face signal must be at least
  20 points (0-100) stronger than the same signal on two patches beside the face, and must not "beat" together with
  them; more than 35% bad background checks -> stopped. Simulation (test face image, 30 fps, noise): live face
  passed 0 bad checks; a still photo got "Reliable, trust 37-47" from the engine alone but was stopped by the
  background check and by the head-turn step. Not a guarantee: a live video call or a very good replay of the same
  person could still pass; FYP-II can add a trained anti-spoofing model (e.g. MiniFASNet).
- hr_module/hr_engine.py is NOT changed. Each check has an on/off switch at the top of `hs_guard.py`. If the face
  model files (ecg_module/models/face/) are missing, the face and head-turn steps are skipped.
- Dashboard: the top card is now "What would you like to check today?" with equal cards (ECG photo, Heart rate),
  same blue buttons; more checks (eyelid, mouth, voice) can be added as more cards.
- Limit: head-turn direction and face matching were tested on a still test image and in code only, not yet with a
  real person on the laptop webcam. Test once: if "turn LEFT" accepts a right turn, set TURN_SIGN = -1.
- Live webcam test (6 Dec 2026, evening): all steps worked except two. (a) Person A's sister passed the face check at
  the 0.363 limit -> limit raised to 0.45 for now. (b) A real person (first check, Ali Raza, room with a bright window)
  was stopped by the background check (face trust 57) -> background rule made gentler: face must not be weaker than
  the background (margin 20 -> 0), "same beat" needs background >= 50 and within 3 BPM, stop only if more than half
  of the background checks are bad (was 35%). Simulation after the change: live faces pass, also with a flickering,
  brightness-changing room; a still photo is now caught by the background check only sometimes, but the head-turn
  step still stops every photo. SHOW_NUMBERS (on for testing) shows the face-match score and the background numbers,
  so the limits can be set from our own faces. Limit to say openly: very similar siblings or twins may still pass
  a single-webcam face check (phone face unlock has the same known limit).

## Open items
- [x] Check after the first run: after cropping, are all 12 leads fully visible and is all text removed (step 3 picture)?
- [x] Check Grad-CAM: does the model look at the heart waves?
- [x] Check the near-copy report in step 4 (result: 0 near-copies).
- [x] Add the results (accuracy, macro F1, sensitivity, specificity) here after training.
- [x] Part B: train on drawn PTB-XL ECGs and test both ways (results above).
- [x] Check which lead is the long bottom lead in Mendeley (D17).
- [x] Part C: train one model on Mendeley + PTB-XL (results above).
- [ ] Add the left-side masking test as a permanent cell in the notebook.
- [x] Add `ecg_module/test_photos/` to `.gitignore` before any real photos are saved there (done: `ecg_module/.gitignore`).
- [x] Part D: phone-photo test with PMcardio (results above: does not work on photos yet).
- [ ] Part E: test on the doctor's photos (D21). Script ready: `run_doctor_photos.py` (D33); needs the doctor's labels to score.
- [ ] Decide the cut-off for "Abnormal" on separate data (D19).
- [ ] Check the "Retake photo" rule (D10, 60% sure) with the Part F model (on photos it asks for a retake only 2.7% of the time).
- [ ] Build the demo with the final model (Part G now, D25) and the grid crop, and test it on real phone photos of ECG papers.
- [x] Find the ECG grid in real phone photos automatically (D22: found in 100% of PMcardio photos).
- [x] Part F: train with photos too (D23, results above: normal photos called Normal 6% -> 37%).
- [x] Decide whether Part F replaces Part C as the final model: yes (D24).
- [ ] Make the model work well on phone photos: more photos of normal ECGs for training (printed and photographed Mendeley ECGs), then test again on the same 66 safe PMcardio ECGs.
- [ ] Part H1 run (D26), then decide on validation: Part G or Part H.
- [ ] Print the 60 pages, take photos with 3 phones (landscape), then run Part H2 (D26).
- [ ] Final test on pages P41-P60 photos and on the doctor's photos (needs the doctor's labels).
- [ ] Re-test the doctor's photos after D27 (only E11's crop changed).
- [x] Run `ecg_part_g_notsure_zone.ipynb` on Kaggle and fill in D28 results (done for Part G).
- [x] Choose the not-sure zone for the final model (H3 + TTA, D36), D28 rule: D37.
- [x] Run `ecg_part_h3.ipynb` on Kaggle (D31), then apply the D31 rule (H3 or H2): H3 (D36).
- [ ] Test the D39 face check and head turns live on the laptop webcam (2 people, 1 photo, 1 phone video).
