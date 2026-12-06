"""
vitals.py - the two team modules, run for the staff screens.

  * Heart rate from the face (Abeera, modules/hr_engine.py, unchanged). The browser opens the camera and
    sends small JPEG frames over a WebSocket with the time each was taken; the engine works on them exactly
    as it does on the laptop webcam in the team app: find the face, settle 3 s, warm up 20 s, then a 30 s
    guided check whose median is the result, with a trust score and "Reliable" or "Retake".
  * ECG photo (Dua, modules/ecg_predict.py, unchanged): grid crop, photo checks (not an ECG / blurry ->
    retake), 5 fold models of Part H3 with test-time augmentation, the validated cut-off and not-sure zone.

The team app also checks that the person in front of the camera is the account owner (hs_guard). That is
for patients measuring themselves; here a member of staff is with the patient, so it is not used.
Both are screening aids from a student project, not medical devices: the screens say so.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

HR_DURATION = 30            # seconds of the guided check, after the first steady reading (as in the team app)
HR_WAIT_LIMIT = 75          # give up if no steady reading after this many seconds (as in the team app)
MODULES = os.path.join(os.path.dirname(__file__), "modules")


class VitalsUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------- heart rate
def hr_available() -> Optional[str]:
    """None when the heart-rate module can run here, else why not."""
    try:
        import cv2  # noqa: F401
        from .modules import hr_engine  # noqa: F401
        return None
    except Exception as e:                          # pragma: no cover - depends on the image
        return f"{type(e).__name__}: {e}"


class HeartRateCheck:
    """One guided check for one patient. Feed it frames; it returns what the screen should show."""

    def __init__(self, engine=None, clock_start: Optional[float] = None):
        from .modules.hr_engine import HeartRateEngine
        self.engine = engine or HeartRateEngine()
        self.meas = None
        self.start = clock_start
        self.report: Optional[dict] = None

    def step(self, frame, now: float) -> dict:
        """frame: BGR image; now: seconds (the browser's clock, so network delays do not bend the signal)."""
        from .modules.hr_engine import Measurement
        if self.start is None:
            self.start = now
        res = self.engine.process(frame, now)
        if self.meas is None and res.bpm is not None:
            self.meas = Measurement(duration=HR_DURATION, now=now)
        if self.meas is not None:
            self.meas.add(res, now)
            if self.meas.done:
                self.report = self.meas.final()
        elif now - self.start > HR_WAIT_LIMIT:
            self.report = dict(bpm=None, trust=res.quality, label="Poor", verdict="Retake",
                               reason="No steady heart rate found. Use good light in front of the face and keep still.",
                               readings=0, trusted_share=0.0, band="")
        if self.meas is not None:
            phase, progress = f"Measuring, {max(0, int(HR_DURATION * (1 - self.meas.progress(now))))} s left", \
                0.4 + 0.6 * self.meas.progress(now)
        elif res.face_box is None:
            phase, progress = "Looking for the face", 0.0
        elif res.warmup < 1.0:
            phase, progress = f"Warming up {int(res.warmup * 100)}%", 0.4 * res.warmup
        else:
            phase, progress = "Settling", 0.4
        so_far = None
        if self.meas is not None and self.meas.readings:
            so_far = self.meas.final().get("bpm")
        h, w = frame.shape[:2]
        return {
            "phase": phase, "progress": round(min(progress, 1.0), 3), "status": res.status,
            "bpm": None if res.bpm is None else round(res.bpm), "so_far": so_far,
            "quality": int(res.quality), "label": res.label, "fps": round(res.fps, 1),
            "face": None if res.face_box is None else [round(v / w if i % 2 == 0 else v / h, 4)
                                                      for i, v in enumerate(res.face_box)],
            "regions": [[round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]
                        for x1, y1, x2, y2 in (res.regions or [])],
            "elapsed": round(now - self.start, 1), "done": self.report is not None, "report": self.report,
        }

    def stop(self) -> Optional[dict]:
        """The camera stopped early: give the result if enough was measured (as the team app does)."""
        if self.report is None and self.meas is not None and self.meas.readings:
            self.report = self.meas.final()
        return self.report


def decode_frame(data: bytes):
    """Browser message: 8 bytes little-endian float64 (time in seconds), then a JPEG."""
    import struct

    import cv2
    import numpy as np
    if len(data) < 16:
        raise ValueError("frame too short")
    (t,) = struct.unpack("<d", data[:8])
    img = cv2.imdecode(np.frombuffer(data[8:], np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a picture")
    return t, img


def hr_next_text(report: dict) -> str:
    if report.get("verdict") != "Reliable":
        return "Not reliable: take the check again with light in front of the face, sitting still."
    bpm = report["bpm"]
    if bpm < 50 or bpm > 120:
        return "Outside the usual resting range. Tell the doctor; check the pulse by hand or with an oximeter."
    return "Within the usual resting range. This is a screening reading, not a diagnosis."


# ---------------------------------------------------------------- ECG photo
class EcgService:
    """Loads the 5 fold models once (a few seconds), then about 1.5 s per photo on the CPU."""

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self._pred = None
        self._lock = threading.Lock()

    def problem(self) -> Optional[str]:
        """None when ECG checks can run, else why not (shown to staff)."""
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
        except Exception:
            return "The ECG module needs PyTorch, which is not installed in this copy of the scribe."
        if not os.path.isdir(self.models_dir) or not any(
                f.startswith("ecg_parth3_fold") for f in os.listdir(self.models_dir)):
            return f"The ECG model files (ecg_parth3_fold0-4.pt) are not in {self.models_dir}."
        return None

    def predictor(self):
        with self._lock:
            if self._pred is None:
                why = self.problem()
                if why:
                    raise VitalsUnavailable(why)
                from .modules.ecg_predict import ECGPredictor
                res = os.path.join(MODULES, "ecg_results")
                self._pred = ECGPredictor(models_dir=self.models_dir,
                                          cutoff_json=os.path.join(res, "parth3_cutoff.json"),
                                          zone_json=os.path.join(res, "parth3_notsure_zone.json"))
            return self._pred

    def check(self, photos: list[bytes], rotate: int = 0) -> dict:
        """One or more photos of the SAME ECG -> one answer (the module's own decide())."""
        import io

        pred = self.predictor()                 # first: says clearly when PyTorch or the models are missing
        from .modules.ecg_predict import load_photo
        t0 = time.time()
        per_photo = []
        for b in photos:
            try:
                img = load_photo(io.BytesIO(b), rotate)
            except Exception as e:
                raise ValueError("One of the files is not a picture") from e
            r = pred.predict_photo(img)
            per_photo.append(r)
        d = pred.decide(per_photo)
        out = {k: (float(v) if isinstance(v, float) else v) for k, v in d.items()}
        out["photos"] = [{"usable": bool(r["grid_found"]), "problem": r["problem"],
                          "p_abnormal": round(float(r["p_abnormal"]), 4)} for r in per_photo]
        out["model"] = f"{pred.model_name}, {len(pred.model_files)} models" + (", TTA" if pred.tta else "")
        out["seconds"] = round(time.time() - t0, 1)
        return out
