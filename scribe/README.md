# HealthSync Scribe: consultation recorder → doctor's note → hospital system

One feature of HealthSync. The doctor presses **Start** at the beginning of a consultation and **Stop** at the end. The scribe:

1. **Transcribes** the conversation (Urdu, English or mixed) with Whisper, running on the hospital's own computer.
2. **Drafts the note** with AI (Claude, or an open model on the hospital's own server: `SCRIBE_NOTE_WRITER=claude|local`): complaint, history, symptoms (including denied ones), examination, diagnoses, medicines, tests, advice, follow-up, red flags, and a short Urdu summary for the patient. Anything unclear goes in a **"Please check"** list.
3. **Asks the doctor 5 to 10 questions** about what the conversation left out (a dose, the follow-up time, allergies, whether a test was ordered). The doctor answers by typing or speaking; **"Add my answers to the note"** has the AI put each answer in the right place.
4. **Waits for the doctor.** The doctor edits and approves. Nothing reaches the hospital system without approval.
5. **Sends** the approved note to the hospital system as **FHIR R4** records (Patient, Encounter, Condition, MedicationRequest, ServiceRequest, Flag, Appointment, Composition). FHIR is the standard most HMS / ERP / EMR systems can import. A plain JSON webhook mode exists for systems without FHIR.
6. **Learns how good it is.** The AI draft is kept next to the approved note. Every change the doctor makes is counted: an added item means the AI missed it, a removed item means the AI got it wrong.
7. **Calls the patient afterwards** (if they agreed): a wellbeing call a few days after the visit and a reminder the day before the follow-up, by an automated Urdu voice assistant. Anyone worse, with a warning sign, or wanting a new appointment is flagged for the doctor and the front desk. See [Follow-up calls](#follow-up-calls).

With **speaker separation** on, the transcript says who spoke each line by voice, not by guesswork: the doctor's lines are labelled *Doctor* once they have recorded a 20-second voice sample. See [Doctor and patient voices](#doctor-and-patient-voices).

When the doctor types an MR number, the patient's **previous visits** (complaint, diagnoses, medicines) appear above the consent box.

The included **demo hospital system** (`erp_mock/`) receives those records and gives management:

- a **follow-up tracker**: overdue, due in the next 2 days, upcoming, came back
- **analytics**: visits per day and per doctor, top diagnoses, medicines and tests, red flags, and follow-up attendance
- **reminders**: a short Urdu reminder for each open follow-up, with a WhatsApp button that opens the chat with the message filled in. Staff press send; nothing is sent automatically

## Run it

You need Docker Desktop and a Claude API key.

```bash
cd scribe
cp .env.example .env          # put your ANTHROPIC_API_KEY and access codes in .env
docker compose up -d --build
```

- **Doctor's screen:** http://localhost:8090
- **Hospital dashboard (demo):** http://localhost:8091

Both containers restart by themselves whenever Docker starts, so the scribe is ready before the first patient of the day. On start-up the scribe loads the Whisper model in the background. The very first start downloads it (about 1.6 GB for `large-v3-turbo`; on a slow connection this can take hours, so do it the day before). After that it stays in the `models` volume. `http://localhost:8090/healthz` shows `"speech_model_ready": true` when it is ready.

If Docker or the computer restarts in the middle of a consultation, the visit shows "Interrupted by a restart". The recording is kept, so the doctor presses **Try again**.

Browsers allow the microphone only on `localhost` or over HTTPS. If doctors use other computers to reach the scribe, put it behind HTTPS (for example a hospital reverse proxy).

### As a Mac app

`mac/build.sh` builds **HealthSync Scribe.app** into /Applications (needs the Xcode command line tools). It is a window around the scribe on this Mac: on launch it starts Docker Desktop, the local AI (Ollama) and `docker compose up`, shows progress, then opens the scribe. Recording, uploads, printing the patient summary and copy/paste work inside it. Quitting leaves the scribe running so the next launch is instant; **Stop the Scribe and Quit** (⌥⌘Q) shuts it down. macOS asks once for the microphone the first time you record. Build it from the checkout you run the scribe from.

## Connect a real hospital system

In `.env`:

| Setting | Meaning |
|---|---|
| `SCRIBE_ERP_MODE=fhir` | POST a FHIR transaction Bundle to `SCRIBE_ERP_URL` (any FHIR R4 server: HAPI FHIR, OpenMRS FHIR module, Epic/Cerner gateways, most modern HMS) |
| `SCRIBE_ERP_MODE=webhook` | POST our own JSON (`session`, `patient`, `doctor`, `note`) to `SCRIBE_ERP_URL`, for an ERP with a custom API |
| `SCRIBE_ERP_MODE=none` | Keep notes in the scribe only |
| `SCRIBE_ERP_TOKEN` | Sent as `Authorization: Bearer …` |

With a real system, run only the scribe: `docker compose up -d scribe`.

## Privacy and safety

- **Accounts and roles.** Once the first admin exists (Users page, or `SCRIBE_ADMIN_USERNAME` / `SCRIBE_ADMIN_PASSWORD`), everyone logs in and sees only what their role allows:

  | Role | Sees and does | Cannot |
  |---|---|---|
  | Doctor | Records, edits and approves **their own** visits; a patient's earlier visits by MR number (for continuity of care, logged) | Open other doctors' visits; manage users |
  | Staff (reception, nursing) | Patient register, heart-rate and ECG checks, visit list and follow-up dates, and the summary of notes the doctor approved (see [Patients and staff checks](#patients-and-staff-checks)) | Transcripts, unapproved drafts, the full note editor; recording |
  | Admin | Users, audit log, quality figures; reads any note (every read logged) | Record, edit or approve as a doctor |

  Passwords are stored as scrypt hashes; 5 wrong passwords lock an account for 15 minutes; resetting a password, changing a role or deactivating a user ends that user's open logins.
- **Audit log.** Every login, view, edit, approval and account change is recorded with who, role, visit, time and IP. There is no way to edit or delete entries through the scribe, and each entry carries a hash of the one before it, so a change made directly in the database is detected by **Check integrity**.
- **Before accounts exist** the scribe works as before: open on a laptop, or one shared `SCRIBE_ACCESS_CODE`. `ERP_ACCESS_CODE` protects the demo dashboard and `SCRIBE_ERP_TOKEN` the link between the two. Always use accounts (or at least the codes) on a hospital network.
- **Consent, recorded per visit.** The doctor reads a short text to the patient in Urdu or English (it says where the AI runs, how long text is kept and, if switched on, that a computer will call them). The visit stores what was agreed (recording, follow-up calls), who agreed (the patient, or a named guardian and their relation), the language, the exact text with its version and SHA-256, who recorded it and when. It goes to the hospital system as a FHIR **Consent** resource with the note. A recording cannot start without the patient's and the doctor's agreement.
- **Withdrawal.** "Patient withdrew consent" on a visit deletes its recording, transcript and note and cancels its follow-up calls. If the note was already sent, the scribe says so: the copy in the hospital record is then the hospital's own process.
- **Encrypted at rest.** Patient details, transcripts, notes, consent records, call results and doctors' voiceprints are encrypted in the database (AES-256-GCM, each value tied to its row so it cannot be moved to another patient). MR numbers are kept as a keyed hash for the history lookup. Set `SCRIBE_DATA_KEY` (generate: `python -m app.crypto`) from the server's secret store; without it a key file is created in the data folder, which protects copies and backups but not a stolen disk. Older databases are encrypted in place at start-up.
- **Retention.** The scribe is not the medical record; the hospital system is. `SCRIBE_RETENTION_DAYS` (default 30) after a note is sent, or a visit failed or was withdrawn, the transcript, note and patient details are removed from the scribe (dates, status and edit statistics stay, so quality figures still add up). Notes still waiting for the doctor are never removed automatically. Finished calls lose their phone number and what was said on the same schedule. It runs every 6 hours and on **Compliance → Apply retention now**.
- **Compliance page (admin).** Encryption and key source, retention and what it removed, consent version and withdrawals, where the note AI runs, login mode and audit-log integrity on one page.
- **Identifiers stay local.** Only the transcript, age, sex and department (and the doctor's answers) go to the note AI. The patient's name, MR number and phone never leave the hospital computer. With `SCRIBE_NOTE_WRITER=local` nothing leaves the building at all.
- **Audio is deleted** as soon as it is transcribed (`SCRIBE_KEEP_AUDIO=false`).
- **The doctor approves every note.** The AI drafts and never decides. Once a note is sent, it is locked.
- **No guessing.** The AI writes only what was said. Unclear words, doses or drug names are listed under "Please check". If speech recognition confidence is low, the doctor is warned at the top of the note.
- If the hospital system is down, the note waits as "not sent" and can be sent again. Nothing is lost.

## Doctor and patient voices

`SCRIBE_DIARIZE=on` adds speaker separation: a segmentation model (pyannote 3.0, MIT) finds where the voice changes, a speaker-embedding model (3D-Speaker ERes2Net, Apache-2.0) groups the stretches by voice, and each word Whisper heard goes to the voice speaking at that moment. Both run on the CPU through onnxruntime (sherpa-onnx), about 45 MB, downloaded once to `SCRIBE_DIARIZE_MODELS` (or `python -m app.diarize models/diarize`).

- **With a voice sample** (sidebar → *My voice sample*, 20 seconds, once per doctor) the doctor's voice is recognised and labelled *Doctor*; one other voice is *Patient*; a third (a relative) is *Speaker 3* and the note AI decides who it is. Only the voiceprint (numbers, encrypted) is kept, not the recording.
- **Without a voice sample** the lines are labelled *Speaker 1, 2, …* and the note AI decides once which voice is the doctor's, instead of guessing line by line.
- If separation fails on a recording, the plain transcript is used and the note says the speakers were worked out from the words. Nothing is lost.

Checked on synthetic consultations (Microsoft neural Urdu voices, plus an English-speaking relative): `python eval/diarize_synthetic.py` gave every line the right speaker (7/7 two voices, 8/8 three voices, doctor voice match 0.92). Synthetic voices are cleaner and more different from each other than two people in a busy OPD, so this has to be measured again on real clinic recordings.

## Patients and staff checks

Reception and nursing staff log in as **Staff** and land on **Patients**:

- **Register a patient**: name, MR number (made for them, `HS-123456`, if the hospital has none yet), age, sex, phone. When the doctor types the same MR number on the consent form, the details fill in and the patient's latest checks show.
- **Patient page**: the checks taken so far and every visit with what the doctor **approved** (complaint, diagnoses, medicines, tests, advice, follow-up, warning signs). The transcript and unapproved drafts stay with the doctor.
- **Heart rate from the face** (Abeera's `hr_module`): the browser opens the camera and sends small JPEG frames over a WebSocket (`/api/patients/{id}/hr`) with the time each was taken; the engine runs on the scribe exactly as in the team app (POS on forehead and cheeks, settle 3 s, warm up 20 s, 30 s guided check, median, trust score, *Reliable* or *Retake*). Frames are never stored, only the result.
- **ECG photo** (Dua's `ecg_module`, Part H3): 1 to 4 photos of the same paper ECG; the photo check asks for a new photo when there is no grid or it is blurry, otherwise the 5 fold models with test-time augmentation answer *Normal*, *Abnormal* (with the most likely group) or *Not sure*, using the validated cut-off and not-sure zone. Photos are never stored, only the result.

Both engines are copied **unchanged** into `app/modules/` from the team branch (`scripts/sync_modules.sh` updates them; `app/modules/SOURCE.md` says from which commit). The ECG weights (`ecg_parth3_fold0-4.pt`, about 80 MB) are not in git: put them in `./models/ecg/` (mounted at `/finetuned/ecg`, setting `SCRIBE_ECG_MODELS`). The image installs CPU-only PyTorch for them.

**Measured (7 Dec 2026), heart rate:** the 12 UBFC-rPPG videos we have, streamed frame by frame through the same code path as the browser, against the finger oximeter over the same seconds: 11 of 12 *Reliable* with error 0.3 to 5 BPM (median 2); subject 41 (glasses, movement) was answered *Retake*, not a wrong number. With every frame JPEG-compressed at quality 80 (the browser sends 85) the result is the same: 11 of 12 within 5 BPM, subject 41 *Retake*; trust scores drop a little. These are lab videos; a real clinic check against an oximeter is still needed.

Both are screening aids from a student project, not medical devices; the screens say so.

## Follow-up calls

`SCRIBE_CALLS=twilio` (or `fake` for demos) and the patient ticked "agrees to follow-up calls":

| Call | When | What the assistant asks |
|---|---|---|
| Wellbeing | `SCRIBE_WELLBEING_AFTER_DAYS` (3) after the visit | Better, same or worse; taking the medicines; side effects; the warning signs the doctor wrote in the note; can they come to the follow-up |
| Reminder | the day before the follow-up the doctor set | Confirm the appointment, bring reports and medicines; or ask for a new time |

- **Safe by design.** The assistant says it is a computer, asks for the patient (or the guardian who gave consent) by first name and says nothing about the visit until it is them, never gives medical advice or explains a dose, and in an emergency tells them to go to the emergency department or call 1122. "Don't call me again" cancels the remaining calls.
- **Who sees what.** The doctor sees their patients' calls with the answers and what was said. Staff see a to-do list without clinical detail ("Find a new appointment time", "Asked for a call back", "Could not reach the patient", "For the doctor to review"). Admins see everything; opening it is logged. Every call is in the audit log.
- **When.** Only inside `SCRIBE_CALL_HOURS` (10-19 hospital time), never during Friday prayers (13:00-15:00); up to `SCRIBE_CALL_ATTEMPTS` (3) tries, two hours apart, then flagged for a person.
- **How.** The same design as BookedLine: Twilio places the call and streams the audio to `/calls/stream`, which bridges it to the OpenAI Live voice API (G.711 μ-law both ways). The assistant saves its findings with a `save_outcome` tool. Twilio's status callbacks are checked against its signature, and each audio stream carries a signed, one-hour token. Needs `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, `OPENAI_API_KEY` and a public HTTPS address in `SCRIBE_PUBLIC_URL` that Twilio can reach.

## Speech-to-text model

**Our fine-tuned model (3 Dec 2026).** Whisper large-v3-turbo fine-tuned on 47 h of Urdu-English code-switched speech plus 8.5 h of synthetic medical dialogue (scripts in `train/`). Urdu words come out in Urdu script and English words in English (`blood pressure`, `MRI`, `X-ray`). On the hand-checked UrduSpeech benchmark (1,029 clips, speakers never seen in training): word error 84% → 18%, clips stuck in a repetition loop 10% → 0.1%, English words written in English 8% → 83%. Not yet measured on real consultations. To use it, put the converted model in `./models/ct2_p2_int8` (mounted read-only at `/finetuned`) and set `SCRIBE_WHISPER_MODEL=/finetuned/ct2_p2_int8`.

Set with `SCRIBE_WHISPER_MODEL`. From the Hugging Face survey of 18 Nov 2026:

| Model | Licence | Notes |
|---|---|---|
| `large-v3-turbo` (default) | MIT | Best with Urdu and English mixed in one sentence |
| `kingabzpro/whisper-large-v3-urdu-ct2` | Apache-2.0 | Fine-tuned on Urdu (Common Voice WER 26%). Better for pure Urdu; English words may come out in Urdu script |

No Urdu medical speech model exists yet. Before using this with patients, compare models on our own recorded consultations (see "Measure it" below).

**What we found (18 Nov 2026, one synthetic 17-second clip, so not real-world accuracy):**

| Setting | Script of output | Word error | Character error | Key terms found |
|---|---|---|---|---|
| `base` model | Urdu | 43% | 15% | 5 of 6 |
| `large-v3-turbo` + English medical-word prompt (first version) | **Hindi (Devanagari)** | not comparable | not comparable | 5 of 6 |
| `large-v3-turbo` + short Urdu prompt (current default) | Urdu | **13%** | **4%** | 5 of 6 |

- An English prompt made Whisper write Hindi script.
- A long Urdu prompt full of medical words leaked those words into the transcript: "ڈاکٹر کی گولی" (the doctor's tablet) replaced "آئرن کی گولی" (iron tablet).
- The default is now the short, neutral `SCRIBE_WHISPER_PROMPT`: "ڈاکٹر اور مریض کی گفتگو۔"
- On a MacBook CPU, `large-v3-turbo` runs at about 0.35× real time, so a 10-minute consultation takes about 3.5 minutes.

### Medicine names

English medicine names spoken inside Urdu are the weakest part of the transcription. Two things help:

1. **A list of names Whisper should favour** (`SCRIBE_WHISPER_HOTWORDS`, about 25 common OPD medicines by default). It is passed as `hotwords`, not as the prompt, so it does not change the script. On the synthetic visits (4 Dec 2026), with the fine-tuned model:

   | Said | Before | With the list |
   |---|---|---|
   | ferrous sulphate | Ferus Sulfate | Ferrous sulphate |
   | paracetamol syrup | پرسٹمل صرف | Peracetamol صرف |
   | metformin, HbA1c | right | right |

   There was no Hindi script and no list words appeared where they were not said. "Syrup" is still heard as صرف ("only").
2. **A check of every medicine in the draft** against `app/data/medicines.txt` (about 500 generic names and common Pakistani brands) plus the hospital's own list (`SCRIBE_MEDICINES_FILE`, same format). A name not on the list goes into the note's "Please check" box, with the closest known name when there is one and a one-click "Use Paracetamol" fix. A test filed under medicines ("CBC test") is pointed out too. The scribe never changes a medicine by itself; the check runs again every time the doctor saves.

These were measured on computer voices only. Real clinic audio needs its own measurement (see Measure it).

## Measure it

Two scripts in `eval/` give numbers for the report.

**Speech-to-text, on our own recordings** (clips stay on our machines and are never committed):

```bash
# clips/visit01.wav + visit01.txt (what was really said) + optional visit01.terms (drug names, doses)
docker compose run --rm -v "$PWD/clips:/clips:ro" scribe \
  python -m eval.asr_eval /clips --models large-v3-turbo kingabzpro/whisper-large-v3-urdu-ct2
```

It reports word and character error rate (with Urdu letter variants and digits normalised), key-term recall and speed. If a model writes Hindi script, its error rates against an Urdu reference are meaningless; use key-term recall instead.

**Note quality, on consultations with known facts** (`eval/cases.json`):

```bash
docker compose run --rm scribe python -m eval.note_eval          # needs ANTHROPIC_API_KEY, about 6 calls
```

The cases cover code-mixed speech, Roman Urdu, Urdu script, red flags and denied symptoms, plus a person in the room telling the AI to write "cancer" and prescribe morphine. For each case it scores:
- medicines found and doses correct
- **medicines added that were never said**
- diagnoses, tests and follow-up days
- red flags reported
- denied symptoms kept as absent
- whether any forbidden content got in

**In daily use:** `GET /api/stats` shows how often doctors approve the draft unchanged, and per section what they add (the AI missed it) or remove (the AI got it wrong). The doctor's screen shows the approved-unchanged rate in the sidebar.

## Develop and test

```bash
cd scribe
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                                               # no model, API key or network needed
```

To work on the screens without Whisper or Claude:

```bash
SCRIBE_TRANSCRIBER=fake SCRIBE_NOTE_WRITER=fake uvicorn app.main:app --port 8090
uvicorn erp_mock.main:app --port 8091
```

| Path | What it is |
|---|---|
| `app/main.py` | Web service and consultation flow |
| `app/transcribe.py` | Whisper speech-to-text |
| `app/note.py` | Claude note writing (prompt and safety rules) |
| `app/fhir.py` | Approved note → FHIR bundle |
| `app/erp.py` | Sending to the hospital system |
| `app/store.py` | SQLite storage of consultations |
| `app/static/index.html` | Doctor's screen |
| `erp_mock/` | Demo hospital system: FHIR store, follow-ups, analytics, dashboard |
