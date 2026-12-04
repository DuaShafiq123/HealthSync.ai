"""
HealthSync - Live Heart Rate from Webcam (rPPG, POS method)

What it does:
  1. Opens the webcam and finds the face.
  2. Takes the average skin colour of the forehead and both cheeks in every frame.
  3. Turns the tiny colour changes into a pulse wave (POS method, Wang et al. 2017).
  4. Finds the strongest beat frequency in the last 10 seconds -> heart rate in BPM.
  5. Gives a signal quality score (0-100) so the user knows when to retake.
  6. Optional: shows the oximeter reading next to it and saves both to a CSV file.

Run:
  python live_heart_rate.py                 (webcam only)
  python live_heart_rate.py --serial COM5   (webcam + oximeter on COM5)

Keys:  R = start / stop recording    Q = quit

Prototype only - not a medical device.
"""

import argparse
import csv
import os
import re
import threading
import time
from collections import deque

import cv2
import numpy as np
from scipy.signal import butter, filtfilt

# ---------------- settings ----------------
FS = 30.0              # signal is resampled to 30 samples per second
WINDOW_SEC = 10        # seconds of signal used for one heart-rate estimate
MIN_SEC = 6            # seconds needed before the first heart rate is shown
LOW_HZ, HIGH_HZ = 0.7, 3.0   # allowed heart rate range: 42 to 180 BPM
GOOD_Q, OK_Q = 60, 35  # quality thresholds (rough, tune them on your own data)

WIN_NAME = "HealthSync - Live Heart Rate"

# colours (OpenCV uses B, G, R order)
BG = (40, 30, 22)
PANEL = (60, 48, 36)
TEAL = (166, 184, 20)
WHITE = (245, 245, 245)
GREY = (170, 170, 170)
GREEN = (120, 200, 80)
AMBER = (0, 180, 255)
RED = (80, 80, 230)


# ---------------- signal processing ----------------
def pos_signal(rgb):
    """rgb: N x 3 array (R, G, B), evenly sampled at FS. Returns the pulse signal (POS)."""
    n = rgb.shape[0]
    win = int(1.6 * FS)
    h = np.zeros(n)
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for start in range(0, n - win + 1):
        block = rgb[start:start + win]
        mean = block.mean(axis=0)
        if np.any(mean <= 0):
            continue
        cn = (block / mean).T          # 3 x win, colour divided by its own average
        s = proj @ cn                   # 2 x win
        std2 = s[1].std()
        alpha = s[0].std() / std2 if std2 > 0 else 0.0
        p = s[0] + alpha * s[1]
        h[start:start + win] += p - p.mean()
    return h


def bandpass(x):
    b, a = butter(3, [LOW_HZ / (FS / 2), HIGH_HZ / (FS / 2)], btype="band")
    return filtfilt(b, a, x)


def estimate_bpm(pulse):
    """Returns (bpm, snr_db). snr_db = how much the main beat stands out from noise."""
    n = len(pulse)
    nfft = 8192
    spec = np.abs(np.fft.rfft(pulse * np.hanning(n), n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1 / FS)
    band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    f_band, p_band = freqs[band], spec[band]
    f0 = f_band[np.argmax(p_band)]
    near = (np.abs(f_band - f0) <= 0.1) | (np.abs(f_band - 2 * f0) <= 0.2)
    sig_power = p_band[near].sum()
    noise_power = max(p_band[~near].sum(), 1e-12)
    return f0 * 60.0, 10 * np.log10(sig_power / noise_power)


def snr_to_quality(snr_db):
    """Maps SNR (about -8 dB = bad, +4 dB = very good) to a 0-100 score."""
    return int(np.clip((snr_db + 8) / 12 * 100, 0, 100))


def skin_mean(frame, box):
    """Average R, G, B of forehead + both cheeks. Also returns the regions for drawing."""
    x, y, w, h = box
    regions = [
        (x + 0.30 * w, y + 0.08 * h, x + 0.70 * w, y + 0.25 * h),   # forehead
        (x + 0.15 * w, y + 0.50 * h, x + 0.40 * w, y + 0.70 * h),   # left cheek
        (x + 0.60 * w, y + 0.50 * h, x + 0.85 * w, y + 0.70 * h),   # right cheek
    ]
    regions = [tuple(int(v) for v in r) for r in regions]
    pixels = []
    for x1, y1, x2, y2 in regions:
        patch = frame[max(y1, 0):y2, max(x1, 0):x2]
        if patch.size:
            pixels.append(patch.reshape(-1, 3))
    if not pixels:
        return None, regions
    b, g, r = np.concatenate(pixels).mean(axis=0)
    return np.array([r, g, b]), regions


# ---------------- oximeter (optional) ----------------
def parse_bpm(line):
    """Reads the heart rate from one line sent by our ESP32 + MAX30102 oximeter.
    Expected line (once per second):
        IR=123456 RED=98765 finger=1 BPM=72 HRvalid=1 SpO2=97 O2valid=1
    Returns None when there is no finger or the reading is not valid."""
    fields = dict(re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", line))
    if "BPM" in fields:
        if fields.get("finger") == "0" or fields.get("HRvalid") == "0":
            return None
        v = float(fields["BPM"])
        return v if 30 <= v <= 220 else None
    # other simple formats: 'BPM: 72', 'HR 72' or a line with just '72'
    m = re.search(r"(?:bpm|hr|pulse)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\b", line, re.I)
    if not m:
        m = re.fullmatch(r"\s*(\d{2,3}(?:\.\d+)?)\s*", line)
    if m:
        v = float(m.group(1))
        if 30 <= v <= 220:
            return v
    return None


class OximeterReader:
    def __init__(self, port, baud):
        import serial   # pip install pyserial
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, baud, 1
        self.ser.dtr = False   # try not to restart the ESP32 when the port opens
        self.ser.rts = False
        self.ser.open()
        self.bpm = None
        self.last_time = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                line = self.ser.readline().decode(errors="ignore")
            except Exception:
                break
            v = parse_bpm(line)
            if v is not None:
                self.bpm, self.last_time = v, time.time()

    def current(self):
        return self.bpm if time.time() - self.last_time < 3 else None


# ---------------- drawing ----------------
def text(img, s, org, scale=0.7, color=WHITE, thick=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def draw_ui(frame, box, regions, st):
    canvas = np.full((720, 1280, 3), BG, np.uint8)
    text(canvas, "HealthSync  |  Live Heart Rate (webcam rPPG)", (20, 45), 1.0, TEAL, 2,
         cv2.FONT_HERSHEY_DUPLEX)

    # video with face box and skin regions
    view = frame.copy()
    if box is not None:
        x, y, w, h = [int(v) for v in box]
        cv2.rectangle(view, (x, y), (x + w, y + h), TEAL, 2)
        for x1, y1, x2, y2 in regions:
            cv2.rectangle(view, (x1, y1), (x2, y2), GREEN, 1)
    canvas[80:680, 20:820] = cv2.resize(view, (800, 600))
    if st["status"]:
        cv2.rectangle(canvas, (20, 640), (820, 680), (0, 0, 0), -1)
        text(canvas, st["status"], (35, 668), 0.7, AMBER, 2)

    # right panel
    x0 = 845
    cv2.rectangle(canvas, (x0, 80), (1260, 680), PANEL, -1)
    text(canvas, "Heart rate", (x0 + 20, 120), 0.8, GREY)
    if st["bpm"] is None:
        text(canvas, "--", (x0 + 20, 220), 3.2, WHITE, 6, cv2.FONT_HERSHEY_DUPLEX)
        text(canvas, f"Warming up... {int(st['warm'] * 100)}%", (x0 + 20, 260), 0.7, GREY)
    else:
        text(canvas, f"{st['bpm']:.0f}", (x0 + 20, 220), 3.2, WHITE, 6, cv2.FONT_HERSHEY_DUPLEX)
        text(canvas, "BPM", (x0 + 290, 220), 1.0, TEAL, 2)

    # quality bar
    q = st["quality"] if st["bpm"] is not None else 0
    if q >= GOOD_Q:
        q_col, q_word = GREEN, "Good"
    elif q >= OK_Q:
        q_col, q_word = AMBER, "OK"
    else:
        q_col, q_word = RED, "Poor"
    text(canvas, f"Signal quality: {q_word} ({q}/100)", (x0 + 20, 300), 0.7, WHITE)
    cv2.rectangle(canvas, (x0 + 20, 312), (x0 + 395, 330), (90, 80, 70), -1)
    cv2.rectangle(canvas, (x0 + 20, 312), (x0 + 20 + int(3.75 * q), 330), q_col, -1)
    if st["bpm"] is not None and q < OK_Q:
        text(canvas, "Retake: hold still, face the light", (x0 + 20, 355), 0.6, RED)

    # oximeter
    if st["oxi_connected"]:
        ob = st["oxi_bpm"]
        text(canvas, "Oximeter: " + (f"{ob:.0f} BPM" if ob else "no reading"), (x0 + 20, 400), 0.8, WHITE)
        if ob and st["bpm"] is not None:
            text(canvas, f"Difference: {abs(ob - st['bpm']):.0f} BPM", (x0 + 20, 430), 0.7, GREY)
    else:
        text(canvas, "Oximeter: not connected", (x0 + 20, 400), 0.7, GREY)

    # pulse wave
    text(canvas, "Pulse wave (last 10 s)", (x0 + 20, 480), 0.6, GREY)
    gx1, gy1, gx2, gy2 = x0 + 20, 490, 1240, 600
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (75, 62, 50), -1)
    if st["wave"] is not None and len(st["wave"]) > 2:
        wv = st["wave"]
        wv = (wv - wv.min()) / (np.ptp(wv) + 1e-9)
        xs = np.linspace(gx1, gx2, len(wv)).astype(int)
        ys = (gy2 - 5 - wv * (gy2 - gy1 - 10)).astype(int)
        cv2.polylines(canvas, [np.column_stack([xs, ys])], False, TEAL, 2, cv2.LINE_AA)

    # footer
    text(canvas, "R = record    Q = quit", (x0 + 20, 640), 0.6, GREY)
    if st["recording"]:
        cv2.circle(canvas, (1200, 634), 8, RED, -1)
        text(canvas, "REC", (1150, 640), 0.6, RED, 2)
    if st["summary"]:
        text(canvas, st["summary"], (x0 + 20, 668), 0.5, WHITE)
    text(canvas, "Prototype - not a medical device", (20, 708), 0.5, GREY)
    return canvas


# ---------------- main loop ----------------
def main():
    ap = argparse.ArgumentParser(description="HealthSync live webcam heart rate")
    ap.add_argument("--camera", type=int, default=0, help="webcam number (0 = built-in)")
    ap.add_argument("--serial", default=None, help="oximeter COM port, e.g. COM5")
    ap.add_argument("--baud", type=int, default=115200, help="must match Serial.begin() in the oximeter code")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    oxi = None
    if args.serial:
        try:
            oxi = OximeterReader(args.serial, args.baud)
        except Exception as e:
            print("Oximeter could not be opened:", e)

    samples = deque()                 # (time, R, G, B)
    box = None
    bpm_history = deque(maxlen=5)
    last_est = 0.0
    csv_file, writer, rows = None, None, []
    st = dict(bpm=None, quality=0, wave=None, warm=0.0, status="", recording=False,
              oxi_connected=oxi is not None, oxi_bpm=None, summary="")

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 1280, 720)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)    # mirror view, feels natural
        now = time.time()
        regions = []

        # 1) find the face (on a half-size image, faster)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        faces = cascade.detectMultiScale(small, 1.2, 5, minSize=(60, 60))
        if len(faces):
            new = np.array(max(faces, key=lambda f: f[2] * f[3]), float) * 2
            box = new if box is None else 0.8 * box + 0.2 * new   # smooth the box
            rgb, regions = skin_mean(frame, box)
            if rgb is not None:
                if samples and now - samples[-1][0] > 1.0:
                    samples.clear()                               # face was lost, start again
                samples.append((now, *rgb))
            st["status"] = ""
        else:
            box = None
            st["status"] = "No face found - look at the camera"
        while samples and now - samples[0][0] > WINDOW_SEC:
            samples.popleft()

        # 2) estimate heart rate twice a second
        span = samples[-1][0] - samples[0][0] if len(samples) > 1 else 0.0
        if span < MIN_SEC:
            st.update(bpm=None, wave=None, warm=span / MIN_SEC)
            bpm_history.clear()
        elif now - last_est > 0.5:
            last_est = now
            arr = np.array(samples)
            t = arr[:, 0]
            tu = np.arange(t[0], t[-1], 1 / FS)
            rgb_u = np.column_stack([np.interp(tu, t, arr[:, k]) for k in (1, 2, 3)])
            pulse = bandpass(pos_signal(rgb_u))
            bpm, snr = estimate_bpm(pulse)
            bpm_history.append(bpm)
            st["bpm"] = float(np.median(bpm_history))
            st["quality"] = snr_to_quality(snr)
            st["wave"] = pulse
            if st["recording"]:
                ob = oxi.current() if oxi else None
                writer.writerow([time.strftime("%H:%M:%S"), f"{st['bpm']:.1f}", st["quality"],
                                 f"{ob:.1f}" if ob else ""])
                rows.append((st["bpm"], ob, st["quality"]))

        st["oxi_bpm"] = oxi.current() if oxi else None

        # 3) draw
        cv2.imshow(WIN_NAME, draw_ui(frame, box, regions, st))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            if not st["recording"]:
                os.makedirs("recordings", exist_ok=True)
                name = time.strftime("recordings/hr_session_%Y%m%d_%H%M%S.csv")
                csv_file = open(name, "w", newline="")
                writer = csv.writer(csv_file)
                writer.writerow(["time", "webcam_bpm", "quality", "oximeter_bpm"])
                rows = []
                st["recording"], st["summary"] = True, ""
                print("Recording to", name)
            else:
                st["recording"] = False
                csv_file.close()
                pairs = [(w, o) for w, o, _ in rows if o]
                if pairs:
                    mae = np.mean([abs(w - o) for w, o in pairs])
                    st["summary"] = f"Last recording: MAE {mae:.1f} BPM over {len(pairs)} readings"
                else:
                    st["summary"] = f"Last recording: {len(rows)} readings saved"
                print(st["summary"])

    if csv_file and not csv_file.closed:
        csv_file.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()