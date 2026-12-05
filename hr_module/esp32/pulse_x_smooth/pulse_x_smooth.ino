/*
  PULSE X SMOOTH - ESP32 + MAX30102 + 128x64 SSD1306
  SDA = G21, SCL = G22
  Educational prototype only. Optical PPG, NOT ECG. Not a medical device.
*/
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <MAX30105.h>
#include <spo2_algorithm.h>
#include <math.h>
#include <string.h>

constexpr int SDA_PIN = 21, SCL_PIN = 22;
constexpr int WIDTH = 128, HEIGHT = 64;

// Separate ON and OFF levels stop the screen jumping back and forth
constexpr uint32_t FINGER_IR_ON = 50000;
constexpr uint32_t FINGER_IR_OFF = 40000;
constexpr uint32_t ADC_CLIP = 260000;
constexpr int ON_N = 4, OFF_N = 12, CLIP_ON_N = 6, CLIP_OFF_N = 12;

constexpr int WINDOW_N = 100, HOP_N = 25, TRACE_N = 128;
constexpr uint32_t FRAME_MS = 40, SPLASH_FRAME_MS = 33;
constexpr uint32_t SAMPLE_TIMEOUT_MS = 600, HOLD_MS = 2500;
constexpr int HEART_N = 32, STAR_N = 40;

// Heart-rate cleaning: only believe 40-180 BPM, report the middle value
// of the last 5 good readings, and ignore sudden jumps (usually finger movement)
constexpr int HR_HIST_N = 5;
constexpr int32_t HR_MIN = 40, HR_MAX = 180, HR_JUMP = 25;

MAX30105 sensor;
Adafruit_SSD1306 oled(WIDTH, HEIGHT, &Wire, -1, 400000, 400000);
uint8_t oledAddr = 0x3C;

bool oledOK = false, finger = false, clipped = false, timedOut = false;
bool measured = false, hrOK = false, spoOK = false, signalGap = false;
int onCount = 0, offCount = 0, clipCount = 0, clearCount = 0;
uint32_t irWindow[WINDOW_N], redWindow[WINDOW_N];
int windowUsed = 0, traceUsed = 0, traceHead = 0;
int32_t bpm = 0, spo2 = 0;
float trace[TRACE_N], dc = 0, filtered = 0;
float viewLo = 0, viewHi = 0;
bool filterReady = false, wasAbove = false, viewReady = false;
uint32_t sampleCount = 0;
uint32_t lastSampleMs = 0, lastFrameMs = 0, lastLogMs = 0, lastBeatMs = 0;
uint32_t latestIR = 0, latestRed = 0;
int32_t hrHist[HR_HIST_N];
int hrHistN = 0, hrHistHead = 0, hrRejects = 0;

// Last good readings, shown briefly if one update fails
int32_t lastBpm = 0, lastSpo = 0;
bool haveBpm = false, haveSpo = false;
uint32_t bpmValidMs = 0, spoValidMs = 0, bpmChangedMs = 0, spoChangedMs = 0;

float heartX[HEART_N], heartY[HEART_N];
float starX[STAR_N], starY[STAR_N], starZ[STAR_N];

uint8_t shadow[WIDTH * HEIGHT / 8];
bool fullRefresh = true;
int healPage = 0;

// =============== Smooth screen engine ===============
// Sends changed parts of the picture, plus one refresh strip per frame
bool sendSpan(int page, int first, int last, const uint8_t *row) {
  Wire.beginTransmission(oledAddr);
  Wire.write((uint8_t)0x00);
  Wire.write((uint8_t)0x21);
  Wire.write((uint8_t)first);
  Wire.write((uint8_t)last);
  Wire.write((uint8_t)0x22);
  Wire.write((uint8_t)page);
  Wire.write((uint8_t)page);
  if (Wire.endTransmission() != 0) return false;

  int x = first;
  while (x <= last) {
    int n = last - x + 1;
    if (n > 31) n = 31;
    Wire.beginTransmission(oledAddr);
    Wire.write((uint8_t)0x40);
    Wire.write(row + x, (size_t)n);
    if (Wire.endTransmission() != 0) return false;
    x += n;
  }
  return true;
}

void pushFrame() {
  uint8_t *buf = oled.getBuffer();
  for (int page = 0; page < 8; page++) {
    uint8_t *cur = buf + page * WIDTH;
    uint8_t *old = shadow + page * WIDTH;
    int first = 0, last = WIDTH - 1;
    if (!fullRefresh && page != healPage) {
      while (first < WIDTH && cur[first] == old[first]) first++;
      if (first == WIDTH) continue;
      while (cur[last] == old[last]) last--;
    }
    if (sendSpan(page, first, last, cur)) {
      memcpy(old + first, cur + first, last - first + 1);
    } else {
      for (int i = 0; i < WIDTH; i++) old[i] = ~cur[i];   // retry next frame
    }
  }
  fullRefresh = false;
  healPage = (healPage + 1) % 8;
}

void showFrame() {                      // steady timing for the loading screen
  static uint32_t last = 0;
  while (millis() - last < SPLASH_FRAME_MS) delay(1);
  last = millis();
  pushFrame();
}

// =============== Drawing tools ===============
bool responds(uint8_t address) {
  Wire.beginTransmission(address);
  return Wire.endTransmission() == 0;
}

void centered(const char *s, int y, uint8_t scale = 1) {
  oled.setTextSize(scale);
  int x = (WIDTH - int(strlen(s)) * 6 * scale) / 2;
  oled.setCursor(x > 0 ? x : 0, y);
  oled.print(s);
}

void initHeart() {
  for (int i = 0; i < HEART_N; i++) {
    float t = 2.0f * PI * i / HEART_N;
    float s = sinf(t);
    heartX[i] = 16.0f * s * s * s;
    heartY[i] = -(13 * cosf(t) - 5 * cosf(2 * t) - 2 * cosf(3 * t) - cosf(4 * t));
  }
}

void drawHeart(int cx, int cy, float scale, bool filled) {
  for (int i = 0; i < HEART_N; i++) {
    int j = (i + 1) % HEART_N;
    int ax = cx + int(lroundf(heartX[i] * scale));
    int ay = cy + int(lroundf(heartY[i] * scale));
    int bx = cx + int(lroundf(heartX[j] * scale));
    int by = cy + int(lroundf(heartY[j] * scale));
    if (filled) oled.fillTriangle(cx, cy, ax, ay, bx, by, SSD1306_WHITE);
    oled.drawLine(ax, ay, bx, by, SSD1306_WHITE);
  }
}

void sparkle(int x, int y, int size) {
  oled.drawFastHLine(x - size, y, size * 2 + 1, SSD1306_WHITE);
  oled.drawFastVLine(x, y - size, size * 2 + 1, SSD1306_WHITE);
}

int twinkle(uint32_t t, int offset) {   // gentle 0-1-2-1 sparkle
  int p = (t / 350 + offset) % 4;
  return p == 3 ? 1 : p;
}

float easeOutBounce(float t) {
  if (t < 1 / 2.75f) return 7.5625f * t * t;
  if (t < 2 / 2.75f) { t -= 1.5f / 2.75f;   return 7.5625f * t * t + 0.75f; }
  if (t < 2.5f / 2.75f) { t -= 2.25f / 2.75f; return 7.5625f * t * t + 0.9375f; }
  t -= 2.625f / 2.75f;
  return 7.5625f * t * t + 0.984375f;
}

// =============== Cinematic loading screen ===============
// Decorative animation only. This is NOT sensor data.
void resetStar(int i) {
  starX[i] = random(-64, 65);
  starY[i] = random(-32, 33);
  starZ[i] = random(24, 65);
}

void sceneWarp() {
  for (int i = 0; i < STAR_N; i++) resetStar(i);
  uint32_t start = millis();
  while (millis() - start < 1600) {
    float speed = 0.6f + 3.2f * (millis() - start) / 1600.0f;
    oled.clearDisplay();
    for (int i = 0; i < STAR_N; i++) {
      float oldZ = starZ[i];
      starZ[i] -= speed;
      if (starZ[i] < 2) { resetStar(i); continue; }
      int x0 = 64 + int(starX[i] * 24 / oldZ);
      int y0 = 32 + int(starY[i] * 24 / oldZ);
      int x = 64 + int(starX[i] * 24 / starZ[i]);
      int y = 32 + int(starY[i] * 24 / starZ[i]);
      if (x < 0 || x >= WIDTH || y < 0 || y >= HEIGHT) { resetStar(i); continue; }
      oled.drawLine(x0, y0, x, y, SSD1306_WHITE);
    }
    showFrame();
  }
}

void sceneHeart() {
  const uint32_t DURATION = 2300;
  uint32_t start = millis();
  while (millis() - start < DURATION) {
    uint32_t t = millis() - start;
    float scale;
    if (t < 600) {
      float p = t / 600.0f - 1.0f;
      scale = 1.5f * (1 + 2.7f * p * p * p + 1.7f * p * p);
    } else if (t < 2000) {
      int phase = (t - 600) % 700;
      scale = 1.4f;
      if (phase < 160) scale += 0.35f * sinf(PI * phase / 160.0f);
      else if (phase > 220 && phase < 380) scale += 0.22f * sinf(PI * (phase - 220) / 160.0f);
    } else {
      scale = 1.4f * (DURATION - t) / 300.0f;        // smooth shrink away
    }

    oled.clearDisplay();
    if (t >= 600) {
      int age = (t - 600) % 700;
      oled.drawCircle(64, 28, 26 + age / 9, SSD1306_WHITE);
      if (age > 200) oled.drawCircle(64, 28, 26 + (age - 200) / 9, SSD1306_WHITE);
      for (int k = 0; k < 14; k++) {
        float a = 2 * PI * k / 14 + 0.2f;
        float d = 30 + age / 11.0f;
        if (age < 480)
          sparkle(64 + int(cosf(a) * d * 1.4f), 28 + int(sinf(a) * d * 0.8f),
                  age < 250 && k % 3 == 0 ? 2 : 1);
      }
    }
    if (scale > 0.05f) drawHeart(64, 28, scale, true);
    showFrame();
  }
}

void sceneTitle() {
  const char *title = "PULSE";
  const uint32_t DURATION = 2600;
  uint32_t start = millis();
  while (millis() - start < DURATION) {
    uint32_t t = millis() - start;
    oled.clearDisplay();

    for (int i = 0; i < 5; i++) {
      long local = long(t) - i * 110;
      if (local < 0) continue;
      float p = local >= 600 ? 1.0f : local / 600.0f;
      int y = -24 + int(30 * easeOutBounce(p));
      oled.drawChar(20 + i * 18, y, title[i], SSD1306_WHITE, SSD1306_WHITE, 3);
    }

    if (t > 1100 && t < 1750) {                      // shine
      int sx = int((t - 1100) * 170 / 650) - 20;
      for (int k = 0; k < 6; k++)
        oled.drawLine(sx + k, 29, sx + k + 10, 5, SSD1306_INVERSE);
    }
    if (t > 1500) {
      sparkle(9, 9, twinkle(t, 0));
      sparkle(119, 25, twinkle(t, 2));
    }

    // Subtitle slides up
    if (t > 700) {
      int slide = t < 940 ? int((940 - t) / 30) : 0;
      centered("HEART + OXYGEN", 33 + slide);
    }

    int pct = int(t * 100 / (DURATION - 300));
    if (pct > 100) pct = 100;
    oled.drawRoundRect(10, 43, 108, 10, 3, SSD1306_WHITE);
    oled.fillRect(13, 45, pct * 102 / 100, 6, SSD1306_WHITE);
    for (int x = 19; x < 115; x += 8)
      oled.fillRect(x, 45, 2, 6, SSD1306_BLACK);

    char text[20];
    snprintf(text, sizeof(text), "LOADING %d%%", pct);
    centered(text, 56);
    showFrame();
  }

  // Blinds close smoothly (no white flash)
  for (int step = 1; step <= 8; step++) {
    for (int band = 0; band < 8; band++)
      oled.fillRect(0, band * 8, WIDTH, step, SSD1306_BLACK);
    showFrame();
  }
}

void splash() {
  if (!oledOK) return;
  sceneWarp();
  sceneHeart();
  sceneTitle();
}

// =============== Signal processing ===============
int32_t medianOf(const int32_t *v, int n) {     // middle value of n numbers
  int32_t t[HR_HIST_N];
  for (int i = 0; i < n; i++) t[i] = v[i];
  for (int i = 1; i < n; i++) {                  // small insertion sort
    int32_t x = t[i];
    int j = i - 1;
    while (j >= 0 && t[j] > x) { t[j + 1] = t[j]; j--; }
    t[j + 1] = x;
  }
  return t[n / 2];
}

// Returns true if the new heart rate is believable; then bpmOut = smoothed value
bool cleanHeartRate(int32_t raw, int32_t &bpmOut) {
  if (raw < HR_MIN || raw > HR_MAX) return false;
  if (hrHistN >= 3) {
    int32_t mid = medianOf(hrHist, hrHistN);
    if (labs(raw - mid) > HR_JUMP) {
      if (++hrRejects < 3) return false;          // ignore a sudden jump...
      hrHistN = hrHistHead = 0;                   // ...but 3 in a row: the rate really changed, start again
    }
  }
  hrRejects = 0;
  hrHist[hrHistHead] = raw;
  hrHistHead = (hrHistHead + 1) % HR_HIST_N;
  if (hrHistN < HR_HIST_N) hrHistN++;
  bpmOut = medianOf(hrHist, hrHistN);
  return true;
}

void resetReading() {
  windowUsed = traceUsed = traceHead = 0;
  measured = hrOK = spoOK = false;
  haveBpm = haveSpo = false;
  bpm = spo2 = lastBpm = lastSpo = 0;
  filterReady = wasAbove = viewReady = signalGap = false;
  lastBeatMs = 0;
  hrHistN = hrHistHead = hrRejects = 0;
}

// A bad sample breaks the data window, so start collecting it again
void breakWindow() {
  windowUsed = 0;
  hrOK = spoOK = false;
  signalGap = true;
}

void pushTrace(uint32_t rawIR) {
  if (!filterReady) {
    dc = float(rawIR);
    filtered = 0;
    filterReady = true;
  }
  dc += 0.025f * (float(rawIR) - dc);
  filtered += 0.45f * ((float(rawIR) - dc) - filtered);
  trace[traceHead] = filtered;
  traceHead = (traceHead + 1) % TRACE_N;
  if (traceUsed < TRACE_N) ++traceUsed;
  ++sampleCount;

  if (filtered > 20.0f) wasAbove = true;
  if (wasAbove && filtered < -20.0f && millis() - lastBeatMs > 400) {
    lastBeatMs = millis();
    wasAbove = false;
  }
}

bool usableWindow() {
  uint32_t loIR = irWindow[0], hiIR = irWindow[0];
  uint32_t loR = redWindow[0], hiR = redWindow[0];
  double sumIR = 0, sumR = 0;
  for (int i = 0; i < WINDOW_N; ++i) {
    if (irWindow[i] < loIR) loIR = irWindow[i];
    if (irWindow[i] > hiIR) hiIR = irWindow[i];
    if (redWindow[i] < loR) loR = redWindow[i];
    if (redWindow[i] > hiR) hiR = redWindow[i];
    sumIR += irWindow[i];
    sumR += redWindow[i];
  }
  double meanIR = sumIR / WINDOW_N, meanR = sumR / WINDOW_N;
  double swingIR = hiIR - loIR, swingR = hiR - loR;
  return meanIR > 0 && meanR > 0 &&
         swingIR > meanIR * 0.0005 && swingR > meanR * 0.0005 &&
         swingIR < meanIR * 0.20 && swingR < meanR * 0.20;
}

void calculate() {
  int8_t hrValid = 0, spoValid = 0;
  int32_t candidateHR = 0, candidateSpO2 = 0;
  hrOK = spoOK = false;
  if (usableWindow()) {
    maxim_heart_rate_and_oxygen_saturation(irWindow, WINDOW_N, redWindow,
      &candidateSpO2, &spoValid, &candidateHR, &hrValid);
    hrOK = hrValid && cleanHeartRate(candidateHR, candidateHR);
    spoOK = spoValid && candidateSpO2 > 0 && candidateSpO2 <= 100;
  }
  bpm = hrOK ? candidateHR : 0;
  spo2 = spoOK ? candidateSpO2 : 0;
  if (hrOK) {
    if (!haveBpm || bpm != lastBpm) bpmChangedMs = millis();
    lastBpm = bpm;
    haveBpm = true;
    bpmValidMs = millis();
  }
  if (spoOK) {
    if (!haveSpo || spo2 != lastSpo) spoChangedMs = millis();
    lastSpo = spo2;
    haveSpo = true;
    spoValidMs = millis();
  }
  measured = true;
  memmove(irWindow, irWindow + HOP_N, (WINDOW_N - HOP_N) * sizeof(uint32_t));
  memmove(redWindow, redWindow + HOP_N, (WINDOW_N - HOP_N) * sizeof(uint32_t));
  windowUsed = WINDOW_N - HOP_N;
}

void acceptSample(uint32_t r, uint32_t ir) {
  latestIR = ir;
  latestRed = r;
  lastSampleMs = millis();
  timedOut = false;

  if (ir >= ADC_CLIP || r >= ADC_CLIP) {
    clearCount = 0;
    offCount = 0;
    breakWindow();
    if (clipCount < CLIP_ON_N) clipCount++;
    if (clipCount >= CLIP_ON_N && !clipped) {
      clipped = true;
      resetReading();
    }
    return;
  }
  clipCount = 0;
  if (clipped) {
    if (++clearCount < CLIP_OFF_N) return;
    clipped = false;
    finger = false;
    clearCount = onCount = 0;
  }

  if (!finger) {
    onCount = (ir >= FINGER_IR_ON) ? onCount + 1 : 0;
    if (onCount < ON_N) return;
    resetReading();
    finger = true;
    offCount = 0;
  }

  if (ir < FINGER_IR_OFF) {
    breakWindow();
    if (++offCount >= OFF_N) {
      finger = false;
      onCount = 0;
      resetReading();
    }
    return;
  }
  offCount = 0;
  if (signalGap) {
    filterReady = false;
    signalGap = false;
  }

  pushTrace(ir);
  irWindow[windowUsed] = ir;
  redWindow[windowUsed] = r;
  if (++windowUsed == WINDOW_N) calculate();
}

// =============== Screens ===============
void drawIdle() {
  uint32_t now = millis();

  for (int a = 0; a < 360; a += 15) {
    float rad = a * PI / 180.0f;
    oled.drawPixel(64 + int(cosf(rad) * 22), 24 + int(sinf(rad) * 22), SSD1306_WHITE);
  }
  float base = (now % 2000) * 2 * PI / 2000.0f;
  for (int c = 0; c < 2; c++) {
    for (int i = 0; i < 10; i++) {
      float a = base + c * PI - i * 0.14f;
      int x = 64 + int(lroundf(cosf(a) * 22));
      int y = 24 + int(lroundf(sinf(a) * 22));
      if (i < 2) oled.fillCircle(x, y, 2, SSD1306_WHITE);
      else if (i < 5) oled.fillCircle(x, y, 1, SSD1306_WHITE);
      else oled.drawPixel(x, y, SSD1306_WHITE);
    }
  }

  drawHeart(64, 23, 0.72f + 0.07f * sinf(now / 350.0f), true);

  const int sx[] = {12, 27, 8, 116, 101, 121};
  const int sy[] = {9, 27, 40, 7, 30, 41};
  for (int i = 0; i < 6; i++) sparkle(sx[i], sy[i], twinkle(now, i));

  oled.fillRoundRect(14, 50, 100, 14, 6, SSD1306_WHITE);
  oled.setTextColor(SSD1306_BLACK);
  centered("PLACE FINGER", 54);
  oled.setTextColor(SSD1306_WHITE);

  int shine = int((now % 2400) / 8);                  // button shine
  if (shine < 82)
    for (int k = 0; k < 4; k++)
      oled.drawLine(20 + shine + k, 62, 27 + shine + k, 51, SSD1306_INVERSE);
}

void drawScanning() {
  int pct = windowUsed * 100 / WINDOW_N;

  for (int a = 0; a < 360; a += 6) {
    float rad = (a - 90) * PI / 180.0f;
    int x = 31 + int(lroundf(cosf(rad) * 27));
    int y = 32 + int(lroundf(sinf(rad) * 27));
    if (a < pct * 36 / 10) oled.fillCircle(x, y, 2, SSD1306_WHITE);
    else if (a % 18 == 0) oled.drawPixel(x, y, SSD1306_WHITE);
  }
  drawHeart(31, 30, 0.85f, false);

  int offset = int(lroundf(10 + 10 * sinf(millis() / 260.0f)));
  oled.drawFastHLine(15, 21 + offset, 33, SSD1306_INVERSE);

  oled.setTextSize(1);
  oled.setCursor(71, 5);
  oled.print("SCANNING");
  char text[8];
  snprintf(text, sizeof(text), "%d%%", pct);
  oled.setTextSize(3);
  oled.setCursor(98 - int(strlen(text)) * 9, 22);
  oled.print(text);
  oled.setTextSize(1);
  oled.setCursor(67, 52);
  oled.print("KEEP STILL");
}

void drawWave() {
  for (int x = 0; x < WIDTH; x += 6) oled.drawPixel(x, 25, SSD1306_WHITE);
  if (traceUsed < 2) return;

  int first = (traceHead - traceUsed + TRACE_N) % TRACE_N;
  float lo = trace[first], hi = lo;
  for (int i = 1; i < traceUsed; ++i) {
    float v = trace[(first + i) % TRACE_N];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (hi - lo < 100.0f) {
    float mid = (hi + lo) * 0.5f;
    lo = mid - 50;
    hi = mid + 50;
  }
  // Ease the zoom level so the graph does not jump
  if (!viewReady) {
    viewLo = lo;
    viewHi = hi;
    viewReady = true;
  }
  viewLo += (lo - viewLo) * (lo < viewLo ? 0.4f : 0.05f);
  viewHi += (hi - viewHi) * (hi > viewHi ? 0.4f : 0.05f);
  float span = viewHi - viewLo;
  if (span < 100.0f) span = 100.0f;

  int prevX = 0, prevY = 0;
  for (int i = 0; i < traceUsed; ++i) {
    int x = WIDTH - traceUsed + i;
    float v = trace[(first + i) % TRACE_N];
    int y = 13 + int((v - viewLo) * 23.0f / span);    // beats point up
    y = constrain(y, 13, 36);
    // Shading moves with the wave, so it does not shimmer
    uint32_t id = sampleCount - traceUsed + i;
    if (id % 4 == 0)
      for (int fy = y + 3; fy <= 38; fy += 2) oled.drawPixel(x, fy, SSD1306_WHITE);
    if (i) {
      oled.drawLine(prevX, prevY, x, y, SSD1306_WHITE);
      oled.drawLine(prevX, prevY + 1, x, y + 1, SSD1306_WHITE);
    }
    prevX = x;
    prevY = y;
  }
  oled.fillCircle(125, prevY, 2, SSD1306_WHITE);
  if (hrOK && lastBeatMs && millis() - lastBeatMs < 240)
    oled.drawCircle(125, prevY, 3 + (millis() - lastBeatMs) / 48, SSD1306_WHITE);
}

void drawCard(int x, const char *label, bool show, bool fresh, int32_t value,
              bool percent, uint32_t changedMs) {
  oled.drawRoundRect(x, 41, 62, 23, 5, SSD1306_WHITE);
  if (show && !fresh)                          // dotted bottom = older value
    for (int dx = x + 6; dx < x + 56; dx += 4)
      oled.drawFastHLine(dx, 63, 2, SSD1306_BLACK);

  oled.fillRoundRect(x + 12, 41, 38, 8, 2, SSD1306_WHITE);
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_BLACK);
  oled.setCursor(x + 31 - int(strlen(label)) * 3, 41);
  oled.print(label);
  oled.setTextColor(SSD1306_WHITE);

  if (!show) {
    float wave = millis() / 180.0f;
    for (int i = 0; i < 3; i++)
      oled.fillCircle(x + 21 + i * 10, 56 + int(lroundf(2 * sinf(wave - i))), 2, SSD1306_WHITE);
    return;
  }
  char text[8];
  snprintf(text, sizeof(text), "%ld", (long)value);
  int digits = strlen(text);
  int left = x + 31 - (digits * 12 + (percent ? 6 : 0)) / 2;
  uint32_t age = millis() - changedMs;
  int slide = age < 240 ? int((240 - age) / 30) : 0;
  oled.setTextSize(2);
  oled.setCursor(left, 49 + slide);
  oled.print(text);
  if (percent) {
    oled.setTextSize(1);
    oled.setCursor(left + digits * 12, 56 + slide);
    oled.print('%');
  }
}

void drawLive() {
  float beatScale = 0.28f;
  uint32_t age = millis() - lastBeatMs;
  if (hrOK && lastBeatMs && age < 240) beatScale += 0.12f * (240 - age) / 240.0f;
  drawHeart(7, 4, beatScale, true);

  bool showBpm = haveBpm && (hrOK || millis() - bpmValidMs < HOLD_MS);
  bool showSpo = haveSpo && (spoOK || millis() - spoValidMs < HOLD_MS);

  oled.setTextSize(1);
  oled.setCursor(18, 1);
  oled.print((hrOK && spoOK) ? "MEASURING" : "HOLD STILL");

  oled.fillRoundRect(99, 0, 29, 10, 3, SSD1306_WHITE);
  oled.setTextColor(SSD1306_BLACK);
  oled.setCursor(102, 1);
  oled.print("LIVE");
  oled.setTextColor(SSD1306_WHITE);

  drawWave();
  drawCard(0, "BPM", showBpm, hrOK, lastBpm, false, bpmChangedMs);
  drawCard(66, "SpO2", showSpo, spoOK, lastSpo, true, spoChangedMs);
}

void drawWarning(const char *title, const char *hint) {
  int shift = (millis() / 80) % 8;
  for (int x = -8; x < WIDTH; x += 8)
    oled.fillRect(x + shift, 0, 4, 3, SSD1306_WHITE);
  oled.drawTriangle(64, 7, 49, 33, 79, 33, SSD1306_WHITE);
  oled.drawTriangle(64, 10, 52, 31, 76, 31, SSD1306_WHITE);
  oled.fillRect(63, 16, 3, 8, SSD1306_WHITE);
  oled.fillRect(63, 26, 3, 3, SSD1306_WHITE);
  int reach = 8 + int(6 * sinf(millis() / 250.0f));
  oled.drawFastHLine(40 - reach, 22, reach, SSD1306_WHITE);
  oled.drawFastHLine(88, 22, reach, SSD1306_WHITE);
  centered(title, 40);
  centered(hint, 54);
}

void render() {
  if (!oledOK) return;
  static int lastScreen = -1;
  static uint32_t screenStart = 0;

  int screen = timedOut ? 0 : clipped ? 1 : !finger ? 2 : !measured ? 3 : 4;
  if (screen != lastScreen) {
    lastScreen = screen;
    screenStart = millis();
  }

  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);
  if (screen == 0)      drawWarning("SENSOR TIMEOUT", "Check wires + RST");
  else if (screen == 1) drawWarning("SIGNAL TOO STRONG", "Adjust your finger");
  else if (screen == 2) drawIdle();
  else if (screen == 3) drawScanning();
  else                  drawLive();

  // Smooth opening transition between screens
  uint32_t age = millis() - screenStart;
  if (age < 280) {
    int half = int(age * 32 / 280);
    oled.fillRect(0, 0, WIDTH, 32 - half, SSD1306_BLACK);
    oled.fillRect(0, 32 + half, WIDTH, 32 - half, SSD1306_BLACK);
    oled.drawFastHLine(0, 32 - half, WIDTH, SSD1306_WHITE);
    oled.drawFastHLine(0, 31 + half, WIDTH, SSD1306_WHITE);
  }
  pushFrame();
}

// =============== Setup and loop ===============
void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  Wire.setTimeOut(50);
  initHeart();

  Serial.println("PULSE X: educational PPG / estimated SpO2");
  Serial.println("I2C devices (expect 0x57 plus 0x3C or 0x3D):");
  for (uint8_t a = 1; a < 127; ++a)
    if (responds(a)) Serial.printf("  0x%02X\n", a);

  uint8_t address = responds(0x3C) ? 0x3C : (responds(0x3D) ? 0x3D : 0);
  if (address) {
    oledAddr = address;
    oledOK = oled.begin(SSD1306_SWITCHCAPVCC, address, true, false);
  }
  if (oledOK) {
    oled.setTextColor(SSD1306_WHITE);
    oled.setTextWrap(false);
    splash();
  } else {
    Serial.println("OLED NOT FOUND: check VDD, GND, SDA, SCL.");
  }

  if (!sensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("MAX30102 NOT FOUND: check power and G21/G22.");
    if (oledOK) {
      oled.clearDisplay();
      centered("SENSOR NOT FOUND", 14);
      centered("Check G21 / G22", 30);
      centered("Then press RST", 46);
      pushFrame();
    }
    while (true) delay(100);
  }
  sensor.setup(60, 4, 2, 100, 411, 4096);
  sensor.clearFIFO();
  lastSampleMs = millis();
}

void loop() {
  static bool newSample = false;

  sensor.check();
  while (sensor.available()) {
    uint32_t r = sensor.getFIFORed();
    uint32_t ir = sensor.getFIFOIR();
    sensor.nextSample();
    acceptSample(r, ir);
    newSample = true;
  }

  uint32_t now = millis();
  if (now - lastSampleMs > SAMPLE_TIMEOUT_MS && !timedOut) {
    timedOut = true;
    finger = false;
    clipped = false;
    onCount = offCount = clipCount = clearCount = 0;
    resetReading();
    sensor.clearFIFO();
  }

  // Live graph follows the sensor; other screens use steady timing
  bool liveScreen = finger && measured && !clipped && !timedOut;
  bool due = liveScreen ? newSample : (now - lastFrameMs >= FRAME_MS);
  if (due) {
    newSample = false;
    lastFrameMs = now;
    render();
  }

  if (now - lastLogMs >= 1000) {
    lastLogMs = now;
    Serial.printf("IR=%lu RED=%lu finger=%d BPM=%ld HRvalid=%d SpO2=%ld O2valid=%d\n",
      (unsigned long)latestIR, (unsigned long)latestRed, finger,
      (long)bpm, hrOK, (long)spo2, spoOK);
  }
  delay(1);
}