# ECG app test checklist (run before the 5 Dec submission and again before the 7 Dec demo)

Mark each line [x] when it works. Write what went wrong next to any that fail.
Use the fake accounts in `demo_accounts.md` and the photos in `test_photos/demo_photos/`.

## 1. Start
- [ ] App starts with `start_app.bat` on a fresh Windows PC (or after `setup_windows.bat`)
- [ ] App opens without errors in the console
- [ ] Model loads (H2, or H3 if the D31 rule chooses it) and the console shows which model
- [ ] Glass Teal look is correct; Urdu text shows properly (if Urdu is used)

## 2. Login
- [ ] Patient sign-up works with new details
- [ ] Patient login works; wrong password shows a clear message
- [ ] Doctor login works
- [ ] A patient cannot open the doctor dashboard
- [ ] Logout works; Back button after logout does not show private pages

## 3. Patient profile
- [ ] Create and edit a patient profile; changes are saved after closing and reopening the app

## 4. Upload and result
- [ ] Upload the normal photo: answer NORMAL
- [ ] Upload the MI photo: answer ABNORMAL, group MI
- [ ] Upload the HB photo: answer ABNORMAL, group abnormal heartbeat
- [ ] Upload the PMI photo: answer ABNORMAL, group old MI
- [ ] Upload a non-ECG picture with no grid (e.g. a plain wall photo): answer RETAKE with advice on a better photo
- [ ] A NOT SURE answer shows "show it to a doctor" with the chance and the group chart (D32)
- [ ] Upload 2 photos of the same ECG: one answer, averaged
- [ ] Very large photo (over 5 MB) uploads fine
- [ ] Time for one result is acceptable (about 1-2 s per photo on CPU)

## 5. PDF report
- [ ] PDF downloads and opens
- [ ] PDF has: patient name, date, answer, chance, group chart, and the "not a diagnosis" line
- [ ] PDF shows the doctor's review once it is written

## 6. Doctor dashboard
- [ ] Doctor sees the list of patients and their readings
- [ ] Doctor opens a reading and sees the photo and the model's answer
- [ ] Doctor writes a review and saves it; it is still there after restarting the app
- [ ] Patient sees the doctor's review

## 7. Before the demo
- [ ] Every demo photo run once through the app; the answers match `demo_accounts.md`
- [ ] Old test readings cleared, so only the demo patients are shown
- [ ] Laptop charger, internet not needed (app runs offline), screen resolution checked on the projector
- [ ] Backup: screen recording of one full run, in case something fails live
