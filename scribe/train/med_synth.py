"""Synthetic doctor-patient speech with Pakistani-style Urdu/English code-switching.
Text uses the corpus convention: Urdu words in Urdu script, English words in Latin script.
python med_synth.py --n 3000 --out med_data   -> med_data/wav/*.wav + med_data/med_train.jsonl (+ med_val.jsonl)
Voices: edge-tts ur-PK (Urdu runs) + same-gender en-IN (English runs), stitched per sentence.
"""
import argparse, asyncio, json, random, re, subprocess, tempfile, os
from pathlib import Path
import edge_tts

# ---- lexicon ---------------------------------------------------------------------------------
SYMPTOM = [  # patient complaints, colloquial
 "سر پھٹ رہا ہے", "سر میں شدید درد ہے", "سر دکھ رہا ہے", "سر چکرا رہا ہے", "چکر آ رہے ہیں", "دل گھبرا رہا ہے",
 "سینے میں درد ہے", "سینے پر بوجھ سا لگتا ہے", "سانس پھول جاتی ہے", "سانس لینے میں تکلیف ہے", "کھانسی ہو رہی ہے",
 "بلغم کے ساتھ کھانسی ہے", "گلا خراب ہے", "گلے میں درد ہے", "ناک بند ہے", "بخار ہو رہا ہے", "تیز بخار ہے",
 "جسم ٹوٹ رہا ہے", "پورے جسم میں درد ہے", "کمر میں درد ہے", "گھٹنوں میں درد ہے", "جوڑوں میں درد ہے",
 "پیٹ میں درد ہے", "پیٹ پھول گیا ہے", "معدے میں جلن ہے", "کھٹی ڈکاریں آتی ہیں", "قے آ رہی ہے", "متلی ہو رہی ہے",
 "دست لگے ہوئے ہیں", "قبض رہتی ہے", "بھوک نہیں لگتی", "پیشاب میں جلن ہوتی ہے", "بار بار پیشاب آتا ہے",
 "ہاتھ پاؤں سن ہو جاتے ہیں", "ہاتھوں میں جھنجھناہٹ ہوتی ہے", "نظر دھندلی ہو گئی ہے", "کان میں درد ہے",
 "کانوں میں سیٹی بجتی ہے", "نیند نہیں آتی", "بہت کمزوری محسوس ہوتی ہے", "جلد پر خارش ہو رہی ہے", "جسم پر دانے نکل آئے ہیں",
 "پاؤں پر سوجن ہے", "آنکھوں میں جلن ہے", "دانت میں درد ہے", "ہاتھ کانپتے ہیں", "پسینے بہت آتے ہیں", "دھڑکن تیز ہو جاتی ہے", "رات کو کھانسی بڑھ جاتی ہے"]
EVENT = ["کل رات مرگی کا دورہ پڑا تھا", "صبح بے ہوش ہو گیا تھا", "بچے کو بخار اور الٹی ہے", "سیڑھیوں سے گر گیا تھا", "پچھلے ہفتے فالج کا اٹیک ہوا تھا"]
DURATION = ["دو دن سے", "تین دن سے", "ایک ہفتے سے", "دو ہفتے سے", "کل رات سے", "پچھلے مہینے سے", "صبح سے", "کئی دنوں سے", "چار پانچ دن سے"]
TERM_EN = ["sugar", "BP", "blood pressure", "ECG", "echo", "MRI", "CT scan", "X-ray", "ultrasound", "cholesterol",
 "thyroid", "hemoglobin", "creatinine", "HbA1c", "CBC", "LFT", "urine test", "blood test", "insulin", "inhaler", "nebulizer",
 "antibiotic", "injection", "drip", "stent", "angiography", "endoscopy", "biopsy", "migraine", "epilepsy", "stroke", "asthma",
 "diabetes", "hypertension", "typhoid", "dengue", "malaria", "hepatitis", "pneumonia", "bronchitis", "gastritis", "ulcer",
 "arthritis", "anemia", "infection", "allergy", "tablet", "capsule", "syrup", "dose", "side effects", "physiotherapy", "referral",
 "reflux", "kidney stone", "gallbladder", "appendix", "fracture", "slip disc", "sciatica", "vitamin D", "calcium", "oxygen level"]
DRUG = ["Panadol", "Augmentin", "Brufen", "Disprin", "Calpol", "Flagyl", "Ciproxin", "Amoxil", "Arinac", "Risek", "Nexum",
 "Omeprazole", "Glucophage", "Concor", "Norvasc", "Lasix", "Ventolin", "Deltacortril", "Surbex Z", "Becosules", "ORS", "Gravinate",
 "Zyrtec", "Avil", "Voltral", "Ponstan", "Lipitor", "Ecosprin", "Plavix", "Aspirin", "Insulin Mixtard"]
FREQ = ["دن میں تین بار", "صبح شام", "رات کو سونے سے پہلے", "کھانے کے بعد", "کھانے سے پہلے", "ہر آٹھ گھنٹے بعد", "دن میں ایک بار"]
DAYS = ["تین دن", "پانچ دن", "ایک ہفتہ", "دس دن", "دو ہفتے", "ایک مہینہ"]
NUM = ["ایک", "ایک", "دو", "آدھی"]
TESTS = ["ECG", "echo", "MRI", "CT scan", "X-ray", "ultrasound", "CBC", "LFT", "urine test", "blood test", "HbA1c",
 "thyroid test", "lipid profile", "creatinine", "endoscopy", "angiography", "vitamin D test", "chest X-ray", "dengue test", "typhoid test"]
TREAT = ["insulin", "inhaler", "nebulizer", "antibiotic", "injection", "drip", "physiotherapy", "painkiller", "ORS", "multivitamin"]
BP_VAL = ["one forty over ninety", "one sixty over hundred", "one twenty over eighty", "one fifty over ninety five"]
SUGAR_VAL = ["two hundred", "three hundred", "one eighty", "four hundred", "one forty"]

def P(s): return random.choice(s)
def doctor():
    t = [
     lambda: f"آپ کو یہ {P(['تکلیف','مسئلہ','پرابلم'])} کب سے ہے؟",
     lambda: f"کیا آپ کو {P(SYMPTOM[:30]).replace('ہے','ہے')} یا {P(['fever','vomiting','weakness','chest pain','breathlessness','cough'])} بھی ہے؟",
     lambda: f"آپ کا {P(['BP','sugar','oxygen level'])} چیک کرتے ہیں",
     lambda: f"آپ کا BP {P(BP_VAL)} آ رہا ہے",
     lambda: f"آپ کی sugar {P(SUGAR_VAL)} ہے",
     lambda: f"میں آپ کو {P(TREAT + TESTS)} لکھ کر دے رہا ہوں",
     lambda: f"یہ {P(DRUG)} {P(FREQ)} لینی ہے",
     lambda: f"{P(DRUG)} {P(NUM)} {P(['tablet','capsule','چمچ'])} {P(FREQ)} لیں",
     lambda: f"یہ {P(DRUG)} اور {P(DRUG)} {P(DAYS)} تک استعمال کریں",
     lambda: f"آپ کو {P(TERM_EN[30:46])} کی شکایت لگ رہی ہے",
     lambda: f"پہلے آپ یہ {P(TESTS)} اور {P(TESTS)} کروا لیں",
     lambda: f"کیا آپ کو کسی دوا سے {P(['allergy','reaction'])} ہے؟",
     lambda: f"کیا آپ {P(['diabetes','hypertension','asthma','thyroid'])} کی کوئی دوا لے رہے ہیں؟",
     lambda: f"{P(DAYS)} بعد follow up کے لیے دوبارہ آئیں",
     lambda: f"اگر {P(['chest pain','بخار','سانس کی تکلیف','بے ہوشی'])} ہو تو فوراً emergency آ جائیں",
     lambda: f"پرہیز کریں، میٹھا اور تلی ہوئی چیزیں کم کھائیں، اور روزانہ walk کریں",
     lambda: f"آپ کی {P(['report','ECG','X-ray','MRI'])} نارمل ہے",
     lambda: f"آپ کو {P(['ICU','admit','surgery','specialist','physiotherapy'])} کی ضرورت پڑ سکتی ہے",
    ]; return P(t)()
def patient():
    t = [
     lambda: f"ڈاکٹر صاحب مجھے {P(DURATION)} {P(SYMPTOM)}",
     lambda: f"جی {P(DURATION)} {P(SYMPTOM)} اور {P(SYMPTOM)}",
     lambda: f"مجھے {P(['sugar','BP','thyroid','asthma'])} کی شکایت پہلے سے ہے",
     lambda: f"میں {P(DRUG)} لے رہا تھا لیکن آرام نہیں آیا",
     lambda: f"میں روز {P(DRUG)} {P(FREQ)} لیتا ہوں",
     lambda: f"نہیں جی، {P(['fever','vomiting','allergy','chest pain'])} نہیں ہے",
     lambda: f"جی ہاں {P(['fever','weakness','cough','headache'])} بھی ہے",
     lambda: f"پچھلی بار {P(TESTS)} کروایا تھا، report ٹھیک تھی",
     lambda: f"میرے والد کو {P(['diabetes','heart attack','stroke','hypertension'])} تھا",
     lambda: f"میری {P(['sugar','BP'])} اکثر high رہتی ہے",
     lambda: f"رات کو {P(SYMPTOM)}",
     lambda: f"ڈاکٹر صاحب {P(EVENT)}",
     lambda: f"بچے کو {P(DURATION)} {P(['fever','cough','loose motion'])} ہے",
     lambda: f"سر پھٹ رہا ہے ڈاکٹر صاحب، painkiller سے بھی فرق نہیں پڑا",
     lambda: f"کیا یہ {P(['serious','خطرناک'])} تو نہیں؟",
     lambda: f"یہ {P(DRUG)} کتنے دن لینی ہے؟",
    ]; return P(t)()
def utterance():
    parts = [doctor() if random.random() < .5 else patient() for _ in range(random.choice([1, 1, 2]))]
    return " ".join(parts)

# ---- speech ----------------------------------------------------------------------------------
VOICES = {"m": ("ur-PK-AsadNeural", "en-IN-PrabhatNeural"), "f": ("ur-PK-UzmaNeural", "en-IN-NeerjaNeural")}
RATES = ["-10%", "+0%", "+0%", "+10%", "+20%"]
def runs(text):  # split into Latin vs Urdu-script runs
    out = []
    for m in re.finditer(r"([A-Za-z0-9][A-Za-z0-9 .'\-/]*[A-Za-z0-9]|[A-Za-z0-9])|([^A-Za-z0-9]+)", text):
        seg = m.group(0).strip()
        if not seg or not re.search(r"\w", seg): continue
        out.append(("en" if m.group(1) else "ur", seg))
    return out
async def synth(text, gender, rate, outwav, sem):
    ur, en = VOICES[gender]; tmp = Path(tempfile.mkdtemp()); wavs = []
    async with sem:
        for i, (lang, seg) in enumerate(runs(text)):
            f = tmp / f"{i}.mp3"
            await edge_tts.Communicate(seg, ur if lang == "ur" else en, rate=rate).save(str(f))
            w = tmp / f"{i}.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(f), "-ar", "16000", "-ac", "1", str(w)], check=True)
            wavs.append(w)
    lst = tmp / "l.txt"; lst.write_text("".join(f"file '{w}'\n" for w in wavs))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(outwav)], check=True)
    for x in tmp.iterdir(): x.unlink()
    tmp.rmdir()
async def main(n, out):
    out = Path(out); (out / "wav").mkdir(parents=True, exist_ok=True); sem = asyncio.Semaphore(8); rows = []
    async def one(i):
        text = utterance(); g = random.choice("mf"); w = out / "wav" / f"m{i:05d}.wav"
        try: await synth(text, g, P(RATES), w, sem)
        except Exception as e: return
        d = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(w)]))
        if 1 <= d <= 29: rows.append({"audio": str(w.resolve()), "text": re.sub(r"\s+", " ", text), "dur": d, "spk": f"tts_{g}"})
    await asyncio.gather(*[one(i) for i in range(n)])
    random.shuffle(rows); k = max(50, len(rows) // 20)
    for name, rs in (("med_val", rows[:k]), ("med_train", rows[k:])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("clips", len(rows), "hours", round(sum(r["dur"] for r in rows) / 3600, 2))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=3000); ap.add_argument("--out", default="med_data")
    ap.add_argument("--seed", type=int, default=1); a = ap.parse_args(); random.seed(a.seed); asyncio.run(main(a.n, a.out))
