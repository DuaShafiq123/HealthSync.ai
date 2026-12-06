"""
HealthSync - safety checks around the webcam heart-rate test (added 6 Dec 2026).

The heart-rate engine (hr_module/hr_engine.py, Abeera) is NOT changed. This file only watches the same
webcam pictures and can stop a check before anything is saved.

Three checks:
  1. "Is it the patient?"  (FACE_CHECK)
     The first heart-rate check of an account saves a face code: 128 numbers made by the SFace model
     (OpenCV, no picture is kept). Every later check compares the face in front of the camera with
     that code. A different person -> the check stops and nothing is saved. Only one face may be in the picture.
  2. "Is it a live person?" - random head turn  (HEAD_TURN_CHECK)
     Before measuring, the patient is asked to turn the head left or right in a RANDOM order.
     A photo cannot move, and a recorded video cannot know the random order.
  3. "Does the skin really beat?" - background check  (BACKGROUND_CHECK)
     Real skin pulses, the wall behind the person does not. So the face signal must be clearly stronger than
     the same signal measured on the background. A photo gives only camera noise (face about as "strong" as the
     wall), and a screen that flickers makes both beat together: in both cases the check is stopped.

Each check can be switched off below if it causes trouble in a demo. If the face model files are missing,
checks 1 and 2 are skipped and the heart-rate check works as before.

Face models (OpenCV Zoo, Apache-2.0), in ecg_module/models/face/:
  face_detection_yunet_2023mar.onnx   - finds faces and 5 points (eyes, nose, mouth corners)
  face_recognition_sface_2021dec.onnx - makes the face code; same person if cosine similarity >= 0.363
"""
import os
import random
import sys
import time
from collections import deque

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hr_module"))
from hr_engine import FS, bandpass, estimate_bpm, pos_signal, snr_to_quality   # same maths as the face signal

# ---------------- switches (True = on) ----------------
FACE_CHECK = True
HEAD_TURN_CHECK = True
BACKGROUND_CHECK = True
SHOW_NUMBERS = True         # testing: show face-match and background numbers on screen; set False for the demo

# ---------------- settings ----------------
FACE_DIR = os.path.join(HERE, "models", "face")
DETECT_MODEL = os.path.join(FACE_DIR, "face_detection_yunet_2023mar.onnx")
RECOG_MODEL = os.path.join(FACE_DIR, "face_recognition_sface_2021dec.onnx")
SAME_PERSON = 0.45          # SFace cosine similarity: same person if >= this. OpenCV's notes say 0.363, but in our
                            # test a sister passed at that level, so it is stricter. Tune with SHOW_NUMBERS (see D39).
ENROL_SAMPLES = 8           # face codes averaged to make the saved code
CHECK_EVERY = 1.0           # seconds between identity checks during the measurement
STRIKES_TO_STOP = 3         # this many failed identity checks in a row stop the measurement
TURN_LIMIT = 0.22           # how far the nose must move from the eye middle (share of eye distance)
STRAIGHT_LIMIT = 0.10       # "looking straight" when the nose is this close to the eye middle
STEP_TIME = 12.0            # seconds allowed for each head-turn step
# In the raw webcam picture (not mirrored), turning to YOUR left moves the nose to the RIGHT side of the picture.
# If the app ever asks "left" and accepts "right", change this to -1.
TURN_SIGN = 1
BG_SAME_BPM = 3.0           # background beat this close to the face beat ...
BG_MIN_QUALITY = 50         # ... and this strong (0-100) counts as "screen-like"
BG_FACE_MARGIN = 0          # the face signal must not be weaker than the background (was 20: stopped a real person
                            # in a room with a bright window, 6 Dec 2026)
BG_SHARE_TO_STOP = 0.5      # more than half of the background checks not live-like -> stop


def models_ready():
    return os.path.exists(DETECT_MODEL) and os.path.exists(RECOG_MODEL)


class FaceTool:
    """YuNet (find faces) + SFace (face code)."""

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(DETECT_MODEL, "", (320, 320), 0.85, 0.3, 5000)
        self.recogniser = cv2.FaceRecognizerSF.create(RECOG_MODEL, "")

    def faces(self, frame):
        """All faces in the picture, biggest first. Each row: x, y, w, h, 5 points (10 numbers), score."""
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, found = self.detector.detect(frame)
        if found is None:
            return np.zeros((0, 15), np.float32)
        found = found[found[:, 2] * found[:, 3] > (0.04 * w) * (0.04 * h)]      # ignore tiny faces far away
        return found[np.argsort(-found[:, 2] * found[:, 3])]

    def code(self, frame, face):
        """128-number face code, scaled to length 1."""
        c = self.recogniser.feature(self.recogniser.alignCrop(frame, face)).reshape(-1).astype(np.float32)
        return c / max(np.linalg.norm(c), 1e-9)

    @staticmethod
    def turn(face):
        """How far the head is turned: 0 = straight, + = the person's left, - = the person's right."""
        right_eye_x, left_eye_x, nose_x = face[4], face[6], face[8]
        eye_gap = max(abs(left_eye_x - right_eye_x), 1.0)
        return TURN_SIGN * (nose_x - (right_eye_x + left_eye_x) / 2) / eye_gap


def similarity(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


def code_to_bytes(code):
    return np.asarray(code, np.float32).tobytes()


def code_from_bytes(blob):
    return None if blob is None else np.frombuffer(blob, np.float32).copy()


class HRGuard:
    """Use:
        guard = HRGuard(saved_code)          # saved_code = None on the first check of the account
        before measuring, per frame:  done, problem = guard.before(frame, now)  -> guard.prompt for the screen
        while measuring, per frame:   problem = guard.during(frame, res, now)
        at the end:                   problem = guard.at_end(report)
        guard.new_code                -> face code to save (first check only), after a good result
    A problem is a short text: the check must stop and nothing is saved."""

    def __init__(self, saved_code=None):
        self.ready = models_ready() and (FACE_CHECK or HEAD_TURN_CHECK)
        self.tool = FaceTool() if self.ready else None
        self.saved_code = saved_code
        self.first_time = saved_code is None
        self.codes = []                               # codes collected for the first-time face code
        self.new_code = None
        self.prompt = "Look straight at the camera"
        self.arrow = ""                               # "left" / "right" / "" for the screen
        self.steps = random.sample(["left", "right"], 2) if HEAD_TURN_CHECK else []
        if HEAD_TURN_CHECK and random.random() < 0.5:
            self.steps.append(random.choice(["left", "right"]))   # 2 or 3 steps, random order
        self.step, self.phase, self.step_start = 0, "straight", None
        self.frame_no, self.last_check, self.strikes = 0, 0.0, 0
        self.bg = deque()                             # (time, R, G, B) of the background
        self.bg_votes = []                            # True = this background check did not look like live skin
        self.bg_log = []                              # (face bpm, face quality, background bpm, background quality)
        self.last_bg_est = 0.0
        self.skipped_note = "" if self.ready else "Face checks are off (face model files not found)."
        self.last_score = None                        # last face-match score (0-1), shown when SHOW_NUMBERS is on
        self.scores = []                              # all face-match scores of this check

    # ---------- shared ----------
    def _identity(self, frame):
        """Returns (face or None, problem text or "")."""
        faces = self.tool.faces(frame)
        if len(faces) == 0:
            return None, "no_face"
        if len(faces) > 1:
            return None, "Only the patient should be in front of the camera (more than one face was seen)."
        face = faces[0]
        if FACE_CHECK and self.reference() is not None:
            self._score(similarity(self.tool.code(frame, face), self.reference()))
            if self.last_score < SAME_PERSON:
                return face, "This does not look like the person who owns this account."
        return face, ""

    def _score(self, value):
        self.last_score = round(float(value), 2)
        self.scores.append(self.last_score)

    def numbers_text(self):
        """Short text with the test numbers (only used when SHOW_NUMBERS is on)."""
        parts = []
        if self.scores:
            parts.append(f"face match now {self.last_score:.2f} (lowest {min(self.scores):.2f}, "
                         f"highest {max(self.scores):.2f}, limit {SAME_PERSON})")
        if self.bg_log:
            bad = sum(self.bg_votes)
            face_q = int(np.median([r[1] for r in self.bg_log]))
            bg_q = int(np.median([r[3] for r in self.bg_log]))
            parts.append(f"background checks not live-like: {bad} of {len(self.bg_votes)} "
                         f"(face signal {face_q}/100, background {bg_q}/100, middle values)")
        return " · ".join(parts)

    def reference(self):
        """The saved face code, or (first check) the one made at the start of this check."""
        if self.saved_code is not None:
            return self.saved_code
        return self.new_code

    # ---------- 1) before measuring: identity + random head turns ----------
    def before(self, frame, now):
        """Call for every frame until it returns done=True. Returns (done, problem)."""
        if not self.ready:
            return True, ""
        self.frame_no += 1
        if self.frame_no % 2:                         # every 2nd frame is enough and keeps the video smooth
            return False, ""
        faces = self.tool.faces(frame)
        if len(faces) == 0:
            self.prompt, self.arrow = "Looking for your face...", ""
            return False, ""
        if len(faces) > 1:
            self.prompt, self.arrow = "Only the patient should be in front of the camera", ""
            return False, ""
        face = faces[0]
        turn = self.tool.turn(face)

        if self.phase == "straight":                  # who is it?
            self.prompt, self.arrow = "Look straight at the camera", ""
            if abs(turn) > STRAIGHT_LIMIT:
                return False, ""
            code = self.tool.code(frame, face)
            if self.saved_code is not None:
                self._score(similarity(code, self.saved_code))
                if FACE_CHECK and self.last_score < SAME_PERSON:
                    self.strikes += 1
                    if self.strikes >= STRIKES_TO_STOP:
                        return True, ("This does not look like the person who owns this account. "
                                      "The heart-rate check was stopped and nothing was saved.")
                    return False, ""
                self.strikes = 0
            else:
                self.codes.append(code)
                self.prompt = "First check on this account: saving your face code, look straight..."
                if len(self.codes) < ENROL_SAMPLES:
                    return False, ""
                mean = np.mean(self.codes, axis=0)
                self.new_code = mean / max(np.linalg.norm(mean), 1e-9)
            if not self.steps:
                return True, ""
            self.phase, self.step_start = "turn", now
            return False, ""

        if self.phase in ("turn", "back"):            # random head turns
            if FACE_CHECK and now - self.last_check >= CHECK_EVERY:      # still the same person?
                self.last_check = now
                score = similarity(self.tool.code(frame, face), self.reference())
                if abs(turn) < STRAIGHT_LIMIT:
                    self._score(score)
                if score < SAME_PERSON and abs(turn) < STRAIGHT_LIMIT:
                    return True, ("A different person came in front of the camera. "
                                  "The heart-rate check was stopped and nothing was saved.")
            if now - self.step_start > STEP_TIME:
                return True, ("The head-turn step was not done in time. This check needs a live person "
                              "in front of the camera. Please try again.")
            want = self.steps[self.step]
            if self.phase == "turn":
                self.prompt, self.arrow = f"Slowly turn your head to YOUR {want.upper()}", want
                wrong = turn < -TURN_LIMIT if want == "left" else turn > TURN_LIMIT
                right = turn > TURN_LIMIT if want == "left" else turn < -TURN_LIMIT
                if wrong:
                    return True, ("The head turned the other way. This check asks for a random turn to make sure "
                                  "a live person is there. Please try again and follow the arrow.")
                if right:
                    self.phase = "back"
                return False, ""
            self.prompt, self.arrow = "Now look straight at the camera again", ""
            if abs(turn) <= STRAIGHT_LIMIT:
                self.step += 1
                self.step_start = now
                if self.step >= len(self.steps):
                    self.prompt = "Thank you. Keep still now."
                    return True, ""
                self.phase = "turn"
            return False, ""
        return True, ""

    # ---------- 2) while measuring: same person, one face, background ----------
    def during(self, frame, res, now):
        """Call for every frame while the heart rate is measured. Returns a problem text or ""."""
        if BACKGROUND_CHECK and res.face_box is not None:
            self._background_sample(frame, res, now)
        if not (self.ready and FACE_CHECK) or now - self.last_check < CHECK_EVERY:
            return ""
        self.last_check = now
        face, problem = self._identity(frame)
        if problem == "no_face":
            return ""                                 # the engine already says "look at the camera"
        if problem:
            self.strikes += 1
            if self.strikes >= STRIKES_TO_STOP:
                return problem + " The heart-rate check was stopped and nothing was saved."
        else:
            self.strikes = 0
        return ""

    def _background_sample(self, frame, res, now):
        """Average colour of two patches beside the face (wall / room), and every 2 s: does it 'beat'?"""
        x, y, w, h = (int(v) for v in res.face_box)
        H, W = frame.shape[:2]
        patches = []
        for xa, xb in ((x - int(0.75 * w), x - int(0.25 * w)), (x + w + int(0.25 * w), x + w + int(0.75 * w))):
            xa, xb = max(xa, 0), min(xb, W)
            ya, yb = max(y, 0), min(y + h, H)
            if xb - xa > 10 and yb - ya > 10:
                patches.append(frame[ya:yb, xa:xb].reshape(-1, 3))
        if not patches:
            return
        b, g, r = np.concatenate(patches).astype(np.float64).mean(axis=0)
        self.bg.append((now, r, g, b))
        while self.bg and now - self.bg[0][0] > 20.0:
            self.bg.popleft()
        if now - self.last_bg_est < 2.0 or res.raw_bpm is None or self.bg[-1][0] - self.bg[0][0] < 15.0:
            return
        self.last_bg_est = now
        arr = np.array(self.bg)
        t = arr[:, 0]
        tu = np.arange(t[0], t[-1], 1 / FS)
        rgb = np.column_stack([np.interp(tu, t, arr[:, k]) for k in (1, 2, 3)])
        bg_bpm, snr = estimate_bpm(bandpass(pos_signal(rgb)))
        bg_q = snr_to_quality(snr)
        same_beat = abs(bg_bpm - res.raw_bpm) <= BG_SAME_BPM and bg_q >= BG_MIN_QUALITY
        face_not_stronger = res.quality < bg_q + BG_FACE_MARGIN      # skin should "beat" much more than the wall
        self.bg_votes.append(bool(same_beat or face_not_stronger))
        self.bg_log.append((round(res.raw_bpm), res.quality, round(bg_bpm), bg_q))

    # ---------- 3) at the end ----------
    def at_end(self, report):
        """Last check on the final report. Returns a problem text or ""."""
        if BACKGROUND_CHECK and len(self.bg_votes) >= 4 and np.mean(self.bg_votes) > BG_SHARE_TO_STOP:
            return ("The face did not show a clear heartbeat compared with the background (or both 'beat' together). "
                    "This happens with a photo or a video on a screen, or very poor light. Heart-rate checks need a "
                    "live person in good light. Nothing was saved.")
        return ""
