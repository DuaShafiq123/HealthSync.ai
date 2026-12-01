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

### D6 - Testing method (1 Dec 2026)
- **Decision:** Keep 15% of images aside as a test set. Run 5-fold cross-validation on the other 85%. The final model is the average of the 5 fold models, checked once on the test set.
- **Metrics:** Accuracy, macro F1, confusion matrix.
- **Why:** With small data, one split can give a lucky or unlucky score. 5 folds give a mean and a spread, which is more reliable.

### D7 - Augmentation, no flipping (1 Dec 2026)
- **Decision:** Small tilt, shift, light and contrast change, blur, perspective change, and some grayscale.
- **Why:** The dataset images are clean scans. Users will send phone photos. Augmentation makes the training images look more like phone photos.
- **No flip:** a flipped ECG is not a real ECG.

### D8 - Cut the header and footer, keep only the ECG grid (1 Dec 2026)
- **Decision:** Cut the top 20% and the bottom 4% of each image.
- **Why:** The header has an ID number and the footer has the date, time and a heart-rate number. If one group was printed on the same day, the model could learn the date or ID instead of the heart waves (a shortcut).
- **Checked:** One image from each group (Normal, MI, HB, PMI) was opened. All 4 have the same header layout, so the layout itself is not a shortcut.

### D9 - Remove duplicate images (1 Dec 2026)
- **Decision:** Find exact copies by file content (MD5). Keep one copy. If the same image is in two different groups, remove it completely.
- **Why:** A copy in both train and test would make the score look better than it really is.

### D10 - Trust rule: "Retake photo" (1 Dec 2026)
- **Decision:** Ask the user to retake the photo if the model is less than 60% sure, the photo is too blurry, or the photo is too dark.
- **Why:** Same idea as the trust score in the other HealthSync modules. A bad photo should not give a result.

### D11 - Train on Kaggle (1 Dec 2026)
- **Decision:** Train on Kaggle with a GPU T4.
- **Why:** Free GPU, same platform the team already uses for the rPPG model.

---

## Open items
- [ ] Check after the first run: after cropping, are all 12 leads fully visible and is all text removed (step 3 picture)?
- [ ] Check Grad-CAM: does the model look at the heart waves?
- [ ] Add the results (accuracy, macro F1) here after training.
- [ ] FYP-2: find the red grid in real phone photos automatically (the fixed 20% / 4% crop only works for straight scans).
