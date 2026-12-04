# Demo accounts and patients (FAKE data, for testing and the 7 Dec demo only)

All names, numbers and emails below are made up. Do not use real patient data in the app demo.

## Doctor accounts

| Name | Email (login) | Password | Speciality | Hospital |
|---|---|---|---|---|
| Dr. Sara Ahmed | dr.sara@healthsync.demo | Demo@1234 | Cardiologist | HealthSync Demo Clinic |
| Dr. Bilal Khan | dr.bilal@healthsync.demo | Demo@1234 | General Physician | HealthSync Demo Clinic |

## Patient accounts

| Name | Email (login) | Password | Age | Sex | Phone (fake) | City | Demo photo to upload | Expected app answer |
|---|---|---|---|---|---|---|---|---|
| Ali Raza | ali.raza@healthsync.demo | Demo@1234 | 45 | Male | 0300-0000001 | Karachi | 1_normal_P43_iphone14.jpg | NORMAL |
| Fatima Noor | fatima.noor@healthsync.demo | Demo@1234 | 58 | Female | 0300-0000002 | Karachi | 2_MI_P49_iphone14.jpg | ABNORMAL (MI) |
| Usman Tariq | usman.tariq@healthsync.demo | Demo@1234 | 62 | Male | 0300-0000003 | Hyderabad | 3_HB_P53_galaxyA52.jpg | ABNORMAL (abnormal heartbeat) |
| Ayesha Malik | ayesha.malik@healthsync.demo | Demo@1234 | 51 | Female | 0300-0000004 | Lahore | 4_PMI_P57_iphone14.jpg | ABNORMAL (old MI) |

Demo photos are in `ecg_module/test_photos/demo_photos/` (see its README).

## Extra fields if the app asks for them

| Patient | Height (cm) | Weight (kg) | Known problems (fake) | Notes for the doctor |
|---|---|---|---|---|
| Ali Raza | 172 | 78 | none | routine check-up |
| Fatima Noor | 158 | 70 | high blood pressure | chest pain for 2 days |
| Usman Tariq | 168 | 74 | diabetes | feels heart beating fast |
| Ayesha Malik | 160 | 66 | heart attack 3 years ago | follow-up visit |

## Suggested demo story (about 3 minutes)
1. Log in as Fatima Noor, upload the MI photo, show the ABNORMAL answer, the group chart and download the PDF.
2. Log in as Ali Raza, upload the normal photo, show the NORMAL answer.
3. Log in as Dr. Sara Ahmed, open Fatima's reading, write a short review, save it.
4. Log back in as Fatima and show that the doctor's review is now visible.
