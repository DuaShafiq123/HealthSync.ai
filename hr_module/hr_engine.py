"""
HealthSync - Heart rate engine (no user interface).

This file holds only the measuring logic, so any screen can use it:
the OpenCV demo window, or the ECG desktop app.

    engine = HeartRateEngine()
    result = engine.process(frame)         # call once per webcam frame
    result.bpm, result.quality, result.status ...

    session = Measurement(duration=30)     # guided 30-second check
    session.add(result)                    # call after every process()
    if session.done: report = session.final()

Method: POS (Wang et al., 2017) on forehead + both cheeks, skin pixels only.
Needs only numpy and opencv-python.
Prototype only - not a medical device.
"""

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FS = 30.0                    # signal is resampled to 30 samples per second
LOW_HZ, HIGH_HZ = 0.7, 3.0   # allowed heart rate: 42 to 180 BPM
GOOD_Q, OK_Q = 60, 35        # quality limits (rough; tune on your own recordings)


# ---------------- signal processing ----------------
def pos_signal(rgb):
    """rgb: N x 3 array (R, G, B) sampled at FS. Returns the POS pulse signal."""
    n = rgb.shape[0]
    win = int(1.6 * FS)
    h = np.zeros(n)
    if n < win:
        return h
    w = sliding_window_view(rgb, win, axis=0)          # (m, 3, win)
    mean = w.mean(axis=2, keepdims=True)
    mean[mean <= 0] = 1e-9
    cn = w / mean                                       # colour divided by its own average
    s1 = cn[:, 1, :] - cn[:, 2, :]                      # G - B
    s2 = -2 * cn[:, 0, :] + cn[:, 1, :] + cn[:, 2, :]   # -2R + G + B
    std2 = s2.std(axis=1)
    alpha = np.divide(s1.std(axis=1), std2, out=np.zeros_like(std2), where=std2 > 0)
    p = s1 + alpha[:, None] * s2
    p -= p.mean(axis=1, keepdims=True)
    m = p.shape[0]
    for k in range(win):                                # overlap-add
        h[k:k + m] += p[:, k]
    return h


def bandpass(x):
    """Keeps only heartbeat speeds (42-180 BPM). Done with an FFT, so no extra library
    (scipy) is needed. Edges of the band are softened to avoid ripples."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return x - x.mean()
    t = np.arange(n)
    x = x - np.polyval(np.polyfit(t, x, 1), t)          # remove slow drift
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / FS)
    soft = 0.15                                          # Hz of soft edge on each side
    gain = np.clip((f - (LOW_HZ - soft)) / soft, 0, 1) * np.clip(((HIGH_HZ + soft) - f) / soft, 0, 1)
    return np.fft.irfft(spec * gain, n)


TRACK_SD = 15.0               # BPM: how far the heart rate may move between two readings (soft limit)
SETTLE_SEC = 3.0              # seconds ignored after the face is found (the camera adjusts its light first)
STABLE_N, STABLE_BPM = 4, 5.0 # a heart rate is shown only after 4 readings in a row agree within 5 BPM
STABLE_N_SLOW = 20            # ...or 20 readings (10 s) when it is below EDGE_FULL (slow sway looks steady too)
RELOCK_N = 10                 # 10 estimates (5 s) in a row with a much stronger beat elsewhere -> switch to it
EDGE_LOW, EDGE_FULL = 42, 55  # BPM: peaks near the slow edge get less weight (slow sway, not the heart)


def estimate_bpm(pulse, prev_bpm=None):
    """Returns (bpm, snr_db). snr_db = how much the chosen beat stands out from noise.
    With prev_bpm (tracking), peaks near the last reading are preferred, so one noisy
    second cannot make the reading jump (e.g. 88 -> 138)."""
    n = len(pulse)
    nfft = 8192
    spec = np.abs(np.fft.rfft(pulse * np.hanning(n), n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1 / FS)
    band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    f_band, p_band = freqs[band], spec[band]
    bpm_axis = f_band * 60
    edge = np.clip(0.5 + 0.5 * (bpm_axis - EDGE_LOW) / (EDGE_FULL - EDGE_LOW), 0.5, 1.0)
    p_band = p_band * edge
    weight = 1.0 if prev_bpm is None else np.exp(-0.5 * ((bpm_axis - prev_bpm) / TRACK_SD) ** 2)
    f0 = f_band[np.argmax(p_band * weight)]
    f_free = f_band[np.argmax(p_band)]                       # strongest beat with no tracking
    p_at = lambda f: p_band[np.abs(f_band - f) <= 0.05].sum()
    estimate_bpm.free = (f_free * 60, p_at(f_free) / max(p_at(f0), 1e-12))
    near = (np.abs(f_band - f0) <= 0.1) | (np.abs(f_band - 2 * f0) <= 0.2)
    sig = p_band[near].sum()
    noise = max(p_band[~near].sum(), 1e-12)
    return f0 * 60.0, 10 * np.log10(sig / noise)


def snr_to_quality(snr_db):
    """Maps SNR (about -8 dB = bad, +4 dB = very good) to a 0-100 score."""
    return int(np.clip((snr_db + 8) / 12 * 100, 0, 100))


def quality_label(q):
    return "Good" if q >= GOOD_Q else ("OK" if q >= OK_Q else "Poor")


def heart_rate_band(bpm):
    """Resting adult range. A flag for the doctor, not a diagnosis."""
    if bpm < 60:
        return "Below usual resting range (under 60)"
    if bpm > 100:
        return "Above usual resting range (over 100)"
    return "Within usual resting range (60-100)"


# ---------------- face and skin ----------------
def face_regions(box):
    """Forehead, left cheek, right cheek inside the face box."""
    x, y, w, h = box
    regions = [
        (x + 0.30 * w, y + 0.08 * h, x + 0.70 * w, y + 0.25 * h),
        (x + 0.15 * w, y + 0.50 * h, x + 0.40 * w, y + 0.70 * h),
        (x + 0.60 * w, y + 0.50 * h, x + 0.85 * w, y + 0.70 * h),
    ]
    return [tuple(int(v) for v in r) for r in regions]


def skin_mean(frame, regions, use_skin_mask=False):
    """Average R, G, B in the regions. Returns (rgb, brightness).
    use_skin_mask=True keeps only skin-coloured pixels (YCrCb rule). It is OFF by default:
    in dim light the rule can switch on and off between frames, which adds jumps to the signal."""
    pixels = []
    for x1, y1, x2, y2 in regions:
        patch = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
        if patch.size == 0:
            continue
        px = patch.reshape(-1, 3)
        if use_skin_mask:
            ycc = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
            m = (cv2.inRange(ycc, (0, 133, 77), (255, 173, 127)) > 0).reshape(-1)
            px = px[m] if m.mean() > 0.3 else px          # fall back if the rule fails
        pixels.append(px)
    if not pixels:
        return None, 0.0
    allpx = np.concatenate(pixels).astype(np.float64)
    b, g, r = allpx.mean(axis=0)
    return np.array([r, g, b]), float(allpx.mean())


# ---------------- result types ----------------
@dataclass
class HRResult:
    bpm: float = None          # smoothed heart rate, None while warming up
    quality: int = 0           # 0-100 trust score of the current reading
    label: str = "Poor"        # Good / OK / Poor
    status: str = ""           # message for the user ("" = all fine)
    warmup: float = 0.0        # 0-1 while collecting the first seconds
    face_box: tuple = None
    regions: list = field(default_factory=list)
    wave: np.ndarray = None    # last pulse wave, for drawing
    new_estimate: bool = False  # True on frames where bpm was recalculated
    rgb: np.ndarray = None     # average R, G, B of the skin areas in this frame (for the signal log)
    brightness: float = 0.0    # average brightness of the skin areas (0-255)
    fps: float = 0.0           # camera frames per second over the last window
    raw_bpm: float = None      # the newest estimate even before it is steady (for the signal log)
    settling: bool = False     # True while estimates exist but are not steady yet


class HeartRateEngine:
    def __init__(self, window_sec=20, min_sec=19, detect_every=1, use_skin_mask=False):
        self.window_sec, self.min_sec, self.detect_every = window_sec, min_sec, detect_every
        self.use_skin_mask = use_skin_mask
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.reset()

    def reset(self):
        self.samples = deque()          # (time, R, G, B)
        self.centers = deque()          # (time, cx, cy, w) for movement check
        self.box = None
        self.history = deque(maxlen=5)
        self.prev_bpm = None            # last reading, for tracking
        self.face_since = None          # when the face was found (to skip the camera's first seconds)
        self.recent = deque(maxlen=STABLE_N_SLOW)
        self.locked = False             # True once the reading has been steady; then tracking is used
        self.relock_count = 0
        self.frame_no = 0
        self.last_est = 0.0
        self.result = HRResult()

    def _restart(self):
        self.samples.clear()
        self.history.clear()
        self.recent.clear()
        self.prev_bpm, self.locked = None, False
        self.relock_count = 0

    def _find_face(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        faces = self.cascade.detectMultiScale(small, 1.2, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        return np.array(max(faces, key=lambda f: f[2] * f[3]), float) * 2

    def _movement(self, now):
        """How much the face moved in the last 2 seconds, as a share of face width."""
        while self.centers and now - self.centers[0][0] > 2.0:
            self.centers.popleft()
        if len(self.centers) < 5:
            return 0.0
        c = np.array(self.centers)
        spread = max(np.ptp(c[:, 1]), np.ptp(c[:, 2]))
        return spread / max(c[:, 3].mean(), 1.0)

    def process(self, frame, now=None):
        """Call once per webcam frame (BGR image). Returns an HRResult."""
        now = time.time() if now is None else now
        res = self.result
        res.new_estimate = False
        self.frame_no += 1

        # 1) face: detect every few frames, keep the last box in between
        if self.box is None or self.frame_no % self.detect_every == 0:
            new = self._find_face(frame)
            if new is None:
                self.box = None
            else:
                self.box = new if self.box is None else 0.8 * self.box + 0.2 * new
        if self.box is None:
            self._restart()
            self.face_since = None
            res.bpm, res.wave, res.face_box, res.regions = None, None, None, []
            res.quality, res.label, res.warmup = 0, "Poor", 0.0
            res.rgb, res.brightness, res.fps = None, 0.0, 0.0
            res.raw_bpm, res.settling = None, False
            res.status = "No face found - look at the camera"
            return res

        res.face_box = tuple(self.box)
        res.regions = face_regions(self.box)
        x, y, w, h = self.box
        self.centers.append((now, x + w / 2, y + h / 2, w))

        # 2) skin colour of this frame
        rgb, brightness = skin_mean(frame, res.regions, self.use_skin_mask)
        res.rgb, res.brightness = rgb, brightness
        if rgb is None:
            return res
        if self.face_since is None:
            self.face_since = now
        if now - self.face_since < SETTLE_SEC:
            res.bpm, res.wave, res.warmup, res.settling = None, None, 0.0, False
            res.status = "Hold still - starting"
            return res
        if self.samples and now - self.samples[-1][0] > 1.0:
            self._restart()                          # long gap: start again
        self.samples.append((now, *rgb))
        while self.samples and now - self.samples[0][0] > self.window_sec:
            self.samples.popleft()

        # 3) messages about light and movement
        moving = self._movement(now) > 0.08
        if brightness < 50:
            res.status = "Too dark - add light in front of the face"
        elif brightness > 220:
            res.status = "Too bright - avoid direct strong light"
        elif moving:
            res.status = "Please hold still"
        else:
            res.status = ""

        # 4) heart rate twice a second
        span = self.samples[-1][0] - self.samples[0][0] if len(self.samples) > 1 else 0.0
        res.fps = (len(self.samples) - 1) / span if span > 0 else 0.0
        if span < self.min_sec:
            res.bpm, res.wave, res.warmup = None, None, span / self.min_sec
            res.quality, res.label = 0, "Poor"
            res.raw_bpm, res.settling = None, False
            self.history.clear()
            self.recent.clear()
            self.prev_bpm, self.locked = None, False
            return res
        if now - self.last_est < 0.5:
            return res
        self.last_est = now
        arr = np.array(self.samples)
        t = arr[:, 0]
        tu = np.arange(t[0], t[-1], 1 / FS)
        rgb_u = np.column_stack([np.interp(tu, t, arr[:, k]) for k in (1, 2, 3)])
        pulse = bandpass(pos_signal(rgb_u))
        bpm, snr = estimate_bpm(pulse, self.prev_bpm if self.locked else None)
        if self.locked:
            free_bpm, ratio = estimate_bpm.free
            if abs(free_bpm - bpm) > TRACK_SD and ratio >= 2.0:
                self.relock_count += 1
                if self.relock_count >= RELOCK_N:       # a much stronger beat for 5 s: follow it
                    bpm, snr = estimate_bpm(pulse, free_bpm)
                    self.relock_count = 0
            else:
                self.relock_count = 0
        self.prev_bpm = bpm
        q = snr_to_quality(snr)
        if moving:
            q = min(int(q * 0.5), OK_Q - 1)          # a reading taken while moving is never trusted
        if brightness < 50 or brightness > 220:
            q = int(q * 0.7)                         # bad light lowers trust
        self.history.append(bpm)
        res.raw_bpm = float(bpm)
        res.quality, res.label = q, quality_label(q)
        res.wave, res.warmup = pulse, 1.0
        if not self.locked:
            self.recent.append(bpm)
            need = STABLE_N if bpm >= EDGE_FULL else STABLE_N_SLOW
            last = list(self.recent)[-need:]
            steady = len(last) == need and np.ptp(last) <= STABLE_BPM and q >= OK_Q
            if not steady:
                res.bpm, res.settling = None, True       # not shown yet: still settling
                if not res.status:
                    res.status = "Settling - keep still"
                return res
            self.locked = True                           # steady: show it, and track from here
        res.bpm, res.settling, res.new_estimate = float(bpm), False, True
        return res


class Measurement:
    """A guided check of fixed length. Collects the readings and gives one final result."""

    def __init__(self, duration=30, now=None):
        self.duration = duration
        self.start = time.time() if now is None else now
        self.readings = []          # (bpm, quality)
        self.done = False

    def progress(self, now=None):
        now = time.time() if now is None else now
        return min((now - self.start) / self.duration, 1.0)

    def add(self, result, now=None):
        if self.done:
            return
        if result.new_estimate and result.bpm is not None:
            self.readings.append((result.bpm, result.quality))
        if self.progress(now) >= 1.0:
            self.done = True

    def final(self):
        """Final BPM = median of trusted readings. Verdict says whether to trust it."""
        if not self.readings:
            return dict(bpm=None, trust=0, label="Poor", verdict="Retake",
                        reason="No face or no signal during the check", readings=0,
                        trusted_share=0.0, band="")
        r = np.array(self.readings)
        trusted = r[r[:, 1] >= OK_Q]
        share = len(trusted) / len(r)
        bpm = float(np.median(trusted[:, 0])) if len(trusted) else float(np.median(r[:, 0]))
        trust = int(np.median(r[:, 1]))
        ok = share >= 0.6 and trust >= OK_Q
        return dict(
            bpm=round(bpm), trust=trust, label=quality_label(trust),
            verdict="Reliable" if ok else "Retake",
            reason="" if ok else "Too much movement, poor light or weak signal",
            readings=len(r), trusted_share=round(share, 2),
            band=heart_rate_band(bpm) if ok else "",
        )
