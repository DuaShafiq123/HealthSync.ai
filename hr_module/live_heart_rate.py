"""
HealthSync - Live Heart Rate from Webcam (demo window)

Uses hr_engine.py for all measuring. This file only draws the screen.

Run:
  python live_heart_rate.py                 (webcam only)
  python live_heart_rate.py --serial COM5   (webcam + oximeter on COM5)

Keys:
  M = 30-second check (starts when the first BPM shows, about 20 s; gives one final result)
  R = start / stop recording to a CSV file
  Q = quit

Prototype only - not a medical device.
"""

import argparse
import csv
import os
import re
import queue
import sys
import threading
import time

import cv2
import numpy as np

from hr_engine import HeartRateEngine, Measurement, OK_Q, GOOD_Q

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


# ---------------- typing the ChoiceMMed number in the terminal ----------------
terminal_numbers = queue.Queue()


def read_terminal():
    """Runs in the background: every number typed in the terminal + Enter is passed to the main loop."""
    for line in sys.stdin:
        line = line.strip()
        if line:
            terminal_numbers.put(line)


# ---------------- drawing ----------------
def text(img, s, org, scale=0.7, color=WHITE, thick=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def q_colour(q):
    return GREEN if q >= GOOD_Q else (AMBER if q >= OK_Q else RED)


def draw_ui(frame, res, st):
    canvas = np.full((720, 1280, 3), BG, np.uint8)
    text(canvas, "HealthSync  |  Live Heart Rate (webcam rPPG)", (20, 45), 1.0, TEAL, 2,
         cv2.FONT_HERSHEY_DUPLEX)

    view = frame.copy()
    if res.face_box is not None:
        x, y, w, h = [int(v) for v in res.face_box]
        cv2.rectangle(view, (x, y), (x + w, y + h), TEAL, 2)
        for x1, y1, x2, y2 in res.regions:
            cv2.rectangle(view, (x1, y1), (x2, y2), GREEN, 1)
    canvas[80:680, 20:820] = cv2.resize(view, (800, 600))
    if res.status:
        cv2.rectangle(canvas, (20, 640), (820, 680), (0, 0, 0), -1)
        text(canvas, res.status, (35, 668), 0.7, AMBER, 2)

    x0 = 845
    cv2.rectangle(canvas, (x0, 80), (1260, 680), PANEL, -1)

    # --- final result of a 30-second check ---
    if st["final"] is not None:
        f = st["final"]
        good = f["verdict"] == "Reliable"
        text(canvas, "30-second check result", (x0 + 20, 120), 0.8, GREY)
        text(canvas, f"{f['bpm']}" if f["bpm"] else "--", (x0 + 20, 220), 3.2, WHITE, 6,
             cv2.FONT_HERSHEY_DUPLEX)
        text(canvas, "BPM", (x0 + 290, 220), 1.0, TEAL, 2)
        text(canvas, f"Trust score: {f['trust']}/100 ({f['label']})", (x0 + 20, 280), 0.7, WHITE)
        text(canvas, "Verdict: " + f["verdict"], (x0 + 20, 320), 0.9, GREEN if good else RED, 2)
        if good:
            text(canvas, f["band"], (x0 + 20, 360), 0.55, WHITE)
        else:
            text(canvas, f["reason"], (x0 + 20, 360), 0.55, RED)
            text(canvas, "Press M to try again", (x0 + 20, 390), 0.6, WHITE)
        text(canvas, f"{f['readings']} readings, {int(f['trusted_share'] * 100)}% trusted",
             (x0 + 20, 430), 0.55, GREY)
        if st["final_oxi"]:
            text(canvas, f"Oximeter average: {st['final_oxi']:.0f} BPM", (x0 + 20, 470), 0.7, WHITE)
        text(canvas, "Screening estimate, not a diagnosis", (x0 + 20, 600), 0.55, GREY)
        text(canvas, "M = new check    Q = quit", (x0 + 20, 640), 0.6, GREY)
        text(canvas, "Prototype - not a medical device", (20, 708), 0.5, GREY)
        return canvas

    # --- live view ---
    text(canvas, "Heart rate", (x0 + 20, 120), 0.8, GREY)
    if res.bpm is None:
        text(canvas, "--", (x0 + 20, 220), 3.2, WHITE, 6, cv2.FONT_HERSHEY_DUPLEX)
        if res.settling:
            text(canvas, "Settling - keep still...", (x0 + 20, 260), 0.7, AMBER)
        else:
            text(canvas, f"Warming up... {int(res.warmup * 100)}%", (x0 + 20, 260), 0.7, GREY)
    else:
        text(canvas, f"{res.bpm:.0f}", (x0 + 20, 220), 3.2, WHITE, 6, cv2.FONT_HERSHEY_DUPLEX)
        text(canvas, "BPM", (x0 + 290, 220), 1.0, TEAL, 2)

    q = res.quality if res.bpm is not None else 0
    text(canvas, f"Trust score: {res.label if res.bpm is not None else 'Poor'} ({q}/100)",
         (x0 + 20, 300), 0.7, WHITE)
    cv2.rectangle(canvas, (x0 + 20, 312), (x0 + 395, 330), (90, 80, 70), -1)
    cv2.rectangle(canvas, (x0 + 20, 312), (x0 + 20 + int(3.75 * q), 330), q_colour(q), -1)
    if res.bpm is not None and q < OK_Q:
        text(canvas, "Retake: hold still, face the light", (x0 + 20, 355), 0.6, RED)
    if res.fps:
        low = res.fps < 20 or res.brightness < 60
        text(canvas, f"Camera: {res.fps:.0f} fps   Brightness: {res.brightness:.0f}",
             (x0 + 20, 372), 0.5, AMBER if low else GREY)

    if st["session"] == "waiting":
        text(canvas, "30-second check: starts when BPM shows", (x0 + 20, 395), 0.6, TEAL, 2)
    elif st["session"] is not None:
        p = st["session"].progress()
        text(canvas, f"30-second check: {int(p * 30)} s", (x0 + 20, 390), 0.7, TEAL, 2)
        cv2.rectangle(canvas, (x0 + 20, 400), (x0 + 395, 412), (90, 80, 70), -1)
        cv2.rectangle(canvas, (x0 + 20, 400), (x0 + 20 + int(375 * p), 412), TEAL, -1)
    elif st["oxi_connected"]:
        ob = st["oxi_bpm"]
        text(canvas, "ESP32 oximeter: " + (f"{ob:.0f} BPM" if ob else "no reading"), (x0 + 20, 395), 0.7, WHITE)
        if ob and res.bpm is not None:
            text(canvas, f"Difference: {abs(ob - res.bpm):.0f} BPM", (x0 + 20, 420), 0.6, GREY)
    else:
        text(canvas, "ESP32 oximeter: not connected", (x0 + 20, 395), 0.7, GREY)
    if True:
        if st["typed"]:
            text(canvas, f"ChoiceMMed: {st['typed']}_  (press Enter to save)", (x0 + 20, 455), 0.6, AMBER, 2)
        elif st["last_manual"]:
            text(canvas, f"ChoiceMMed last saved: {st['last_manual']:.0f} BPM", (x0 + 20, 455), 0.6, WHITE)
        else:
            text(canvas, "ChoiceMMed: type its number + Enter (in this window)", (x0 + 20, 455), 0.5, GREY)

    text(canvas, "Pulse wave (last 20 s)", (x0 + 20, 480), 0.6, GREY)
    gx1, gy1, gx2, gy2 = x0 + 20, 490, 1240, 600
    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (75, 62, 50), -1)
    if res.wave is not None and len(res.wave) > 2:
        wv = res.wave
        wv = (wv - wv.min()) / (np.ptp(wv) + 1e-9)
        xs = np.linspace(gx1, gx2, len(wv)).astype(int)
        ys = (gy2 - 5 - wv * (gy2 - gy1 - 10)).astype(int)
        cv2.polylines(canvas, [np.column_stack([xs, ys])], False, TEAL, 2, cv2.LINE_AA)

    text(canvas, "M = 30 s check    R = record    Q = quit", (x0 + 20, 640), 0.6, GREY)
    if st["recording"]:
        cv2.circle(canvas, (1240, 660), 8, RED, -1)
        text(canvas, "REC", (1190, 666), 0.6, RED, 2)
    for i, line in enumerate(st["summary"]):
        text(canvas, line, (x0 + 20, 660 + 16 * i), 0.45, WHITE)
    text(canvas, "Prototype - not a medical device", (20, 708), 0.5, GREY)
    return canvas


def draw_typing(canvas, st):
    """Drawn on top of every screen (live and final), so typing is always visible."""
    if st["typed"]:
        cv2.rectangle(canvas, (250, 300), (1030, 420), (0, 0, 0), -1)
        cv2.rectangle(canvas, (250, 300), (1030, 420), AMBER, 3)
        text(canvas, f"ChoiceMMed: {st['typed']}_", (290, 365), 1.6, AMBER, 3, cv2.FONT_HERSHEY_DUPLEX)
        text(canvas, "press Enter to save, Backspace to fix", (290, 403), 0.7, WHITE)
    elif st["saved_msg"] and time.time() - st["saved_at"] < 2.5:
        ok = st["saved_ok"]
        cv2.rectangle(canvas, (250, 300), (1030, 420), (0, 0, 0), -1)
        cv2.rectangle(canvas, (250, 300), (1030, 420), GREEN if ok else RED, 3)
        text(canvas, st["saved_msg"], (290, 375), 1.3, GREEN if ok else RED, 3, cv2.FONT_HERSHEY_DUPLEX)
    if st["recording"]:
        text(canvas, f"ChoiceMMed readings saved: {st['n_saved']}", (870, 708), 0.55, WHITE)
    return canvas


def summarise(rows):
    """Average difference (MAE) between each pair of sources in one recording.
    rows: (webcam_bpm, esp32_bpm, choicemmed_bpm); missing values are None."""
    names = ["Camera", "ESP32", "ChoiceMMed"]
    lines = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pairs = [(r[a], r[b]) for r in rows if r[a] and r[b]]
        if pairs:
            mae = np.mean([abs(x - y) for x, y in pairs])
            lines.append(f"{names[a]} vs {names[b]}: MAE {mae:.1f} BPM ({len(pairs)} pairs)")
    return lines or [f"Last recording: {len(rows)} readings saved"]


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

    oxi = None
    if args.serial:
        try:
            oxi = OximeterReader(args.serial, args.baud)
        except Exception as e:
            print("Oximeter could not be opened:", e)

    engine = HeartRateEngine()
    csv_file, writer, rows = None, None, []
    sig_file, sig_writer = None, None
    oxi_during_check = []
    st = dict(recording=False, oxi_connected=oxi is not None, oxi_bpm=None, summary=[],
              session=None, final=None, final_oxi=None, typed="", last_manual=None,
              saved_msg="", saved_at=0.0, saved_ok=True, n_saved=0)

    threading.Thread(target=read_terminal, daemon=True).start()
    print("To save a ChoiceMMed reading: click the HealthSync window, type the number (e.g. 88) and press Enter.")
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 1280, 720)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = engine.process(frame)
        st["oxi_bpm"] = oxi.current() if oxi else None

        if st["session"] == "waiting" and res.bpm is not None:
            st["session"] = Measurement(duration=30)          # the 30 s start once a heart rate is shown
        if st["session"] not in (None, "waiting"):
            st["session"].add(res)
            if res.new_estimate and st["oxi_bpm"]:
                oxi_during_check.append(st["oxi_bpm"])
            if st["session"].done:
                st["final"] = st["session"].final()
                st["final_oxi"] = float(np.mean(oxi_during_check)) if oxi_during_check else None
                st["session"] = None
                print("30-second check:", st["final"])

        if st["recording"]:
            b = res.face_box if res.face_box is not None else (None,) * 4
            c = res.rgb if res.rgb is not None else (None,) * 3
            sig_writer.writerow([f"{time.time():.4f}", *(f"{v:.4f}" if v is not None else "" for v in c),
                                 f"{res.brightness:.1f}", int(res.face_box is not None),
                                 *(f"{v:.0f}" if v is not None else "" for v in b),
                                 f"{res.bpm:.1f}" if res.bpm is not None else "", res.quality,
                                 f"{st['oxi_bpm']:.0f}" if st["oxi_bpm"] else "",
                                 f"{st['last_manual']:.0f}" if st["last_manual"] else "",
                                 f"{res.raw_bpm:.1f}" if res.raw_bpm is not None else ""])
        if st["recording"] and res.new_estimate and res.bpm is not None:
            ob = st["oxi_bpm"]
            writer.writerow([time.strftime("%H:%M:%S"), f"{res.bpm:.1f}", res.quality,
                             f"{ob:.1f}" if ob else "", ""])
            rows.append((res.bpm, ob, None))

        cv2.imshow(WIN_NAME, draw_typing(draw_ui(frame, res, st), st))
        key = cv2.waitKey(1) & 0xFF
        if ord("0") <= key <= ord("9") or key in (8, 13, 10):
            print("key:", "Enter" if key in (13, 10) else ("Backspace" if key == 8 else chr(key)))
        if key in (ord("q"), 27):
            break
        # typing the ChoiceMMed reading: digits, Backspace, Enter
        if ord("0") <= key <= ord("9") and len(st["typed"]) < 3:
            st["typed"] += chr(key)
        elif key == 8:
            st["typed"] = st["typed"][:-1]
        typed_now = []
        if key in (13, 10) and st["typed"]:
            typed_now.append(st["typed"])
            st["typed"] = ""
        while not terminal_numbers.empty():
            typed_now.append(terminal_numbers.get())
        for text_in in typed_now:
            try:
                v = float(text_in)
            except ValueError:
                print(f"Not a number: {text_in!r}  (type only the ChoiceMMed number, e.g. 88)")
                continue
            if not 30 <= v <= 220:
                print(f"Ignored {v:.0f}: heart rate must be between 30 and 220")
                st["saved_msg"], st["saved_at"], st["saved_ok"] = f"{v:.0f}? Must be 30-220", time.time(), False
                continue
            if True:
                st["last_manual"] = v
                print(f"ChoiceMMed {v:.0f} BPM saved" + ("" if st["recording"] else
                      "  (NOT in a file: press R in the window first to start recording)"))
                st["saved_at"], st["saved_ok"] = time.time(), st["recording"]
                st["saved_msg"] = (f"Saved {v:.0f} BPM" if st["recording"] else
                                   f"{v:.0f} NOT saved: press R first")
                if st["recording"]:
                    st["n_saved"] += 1
                if st["recording"]:
                    ob = st["oxi_bpm"]
                    writer.writerow([time.strftime("%H:%M:%S"),
                                     f"{res.bpm:.1f}" if res.bpm is not None else "",
                                     res.quality, f"{ob:.1f}" if ob else "", f"{v:.0f}"])
                    rows.append((res.bpm, ob, v))
        if key == ord("m"):
            st["final"], st["final_oxi"] = None, None
            oxi_during_check = []
            st["session"] = "waiting"
        if key == ord("r"):
            if not st["recording"]:
                os.makedirs("recordings", exist_ok=True)
                name = time.strftime("recordings/hr_session_%Y%m%d_%H%M%S.csv")
                csv_file = open(name, "w", newline="")
                writer = csv.writer(csv_file)
                writer.writerow(["time", "webcam_bpm", "quality", "esp32_bpm", "choicemmed_bpm"])
                rows = []
                # second file: the raw colour signal of every frame (numbers only, no picture)
                sig_file = open(name.replace(".csv", "_signal.csv"), "w", newline="")
                sig_writer = csv.writer(sig_file)
                sig_writer.writerow(["t", "R", "G", "B", "brightness", "face", "x", "y", "w", "h",
                                     "webcam_bpm", "quality", "esp32_bpm", "choicemmed_typed", "raw_bpm"])
                st["recording"], st["summary"], st["n_saved"] = True, [], 0
                print("Recording to", name)
            else:
                st["recording"] = False
                csv_file.close()
                sig_file.close()
                st["summary"] = summarise(rows)
                print("\n".join(st["summary"]))

    if csv_file and not csv_file.closed:
        csv_file.close()
    if sig_file and not sig_file.closed:
        sig_file.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
