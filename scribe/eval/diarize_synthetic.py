"""
Speaker separation check on synthetic consultations (Microsoft neural Urdu/English voices).

  python eval/diarize_synthetic.py --model models/ct2_p2_int8 --diarize-models models/diarize

Makes a two-voice (doctor, patient) and a three-voice (+ an English-speaking companion) visit plus a
15-second doctor voice sample, runs the real transcriber with speaker separation, and scores each
line's speaker label. Synthetic voices are cleaner and more different from each other than real
people in a busy OPD: a pass here is necessary, not sufficient. Needs: edge-tts, ffmpeg, network.
"""
import argparse
import asyncio
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SCRIBE_NO_APP", "1")

D, P, C = "ur-PK-AsadNeural", "ur-PK-UzmaNeural", "en-IN-PrabhatNeural"
CONVO = [
    (D, "السلام علیکم، بیٹھیں۔ بتائیں کیا مسئلہ ہے؟"),
    (P, "ڈاکٹر صاحب، تین ہفتے سے بہت تھکاوٹ ہے اور کھڑے ہونے پر چکر آتا ہے۔"),
    (D, "اچھا۔ سینے میں درد یا سانس پھولنا تو نہیں؟"),
    (P, "نہیں، سینے میں درد نہیں ہے۔ بس کمزوری بہت ہے۔"),
    (C, "Doctor, she has not been eating properly since last week."),
    (D, "ٹھیک ہے۔ BP سو بٹا ساٹھ ہے۔ CBC ٹیسٹ کروا لیں۔"),
    (D, "ferrous sulphate دو سو mg دن میں دو بار، ایک مہینہ۔"),
    (P, "جی ٹھیک ہے۔ کھانے کے بعد لینی ہے؟"),
    (D, "جی، کھانے کے بعد۔ دو ہفتے بعد رپورٹ کے ساتھ آئیں۔"),
]
ENROL = ("میں ڈاکٹر ہوں اور یہ میری آواز کا نمونہ ہے۔ ہم روزانہ صبح نو بجے سے دوپہر دو بجے تک مریض دیکھتے ہیں۔ "
         "براہ کرم اپنی پرانی رپورٹیں اور دوائیں ساتھ لائیں۔ پانی زیادہ پئیں اور آرام کریں۔")
ROLE = {D: "Doctor", P: "Patient", C: "Companion"}


async def make(d: str) -> None:
    import edge_tts
    files = []
    for i, (v, t) in enumerate(CONVO):
        f = os.path.join(d, f"t{i}.mp3")
        await edge_tts.Communicate(t, v).save(f)
        files.append((v, f))
    await edge_tts.Communicate(ENROL, D).save(os.path.join(d, "enrol.mp3"))
    for name, keep in (("two", {D, P}), ("three", {D, P, C})):
        lst = [f for v, f in files if v in keep]
        args = sum((["-i", f] for f in lst), [])
        n = len(lst)
        filt = "".join(f"[{j}:a]aresample=16000,apad=pad_dur=0.4[a{j}];" for j in range(n)) + \
            "".join(f"[a{j}]" for j in range(n)) + f"concat=n={n}:v=0:a=1[o]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, "-filter_complex", filt, "-map", "[o]",
                        "-ac", "1", "-ar", "16000", os.path.join(d, f"{name}.wav")], check=True)


def expected(keep: set) -> list[str]:
    out = []
    for v, _ in CONVO:
        if v in keep and (not out or out[-1] != ROLE[v]):
            out.append(ROLE[v])
    return out


def score(text: str, keep: set, with_print: bool) -> tuple[int, int]:
    got = [line.split(":", 1)[0] for line in text.splitlines()]
    want = expected(keep)
    if not with_print:                     # numbered voices: map each number to its majority role
        mapping = {}
        for g, w in zip(got, want):
            mapping.setdefault(g, w)
        got = [mapping.get(g, g) for g in got]
    else:
        n_other = len(keep) - 1
        got = [("Patient" if n_other == 1 else g) if g not in ("Doctor",) else g for g in got]
        if n_other > 1:                    # Speaker 2/3: map by first appearance, as the AI would
            mapping = {}
            for g, w in zip(got, want):
                if g.startswith("Speaker"):
                    mapping.setdefault(g, w)
            got = [mapping.get(g, g) for g in got]
    ok = sum(g == w for g, w in zip(got, want))
    return ok, max(len(want), len(got))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/ct2_p2_int8")
    ap.add_argument("--diarize-models", default="models/diarize")
    a = ap.parse_args()
    from app.config import Settings
    from app.transcribe import WhisperTranscriber
    w = WhisperTranscriber(Settings(whisper_model=a.model, diarize="on", diarize_models=a.diarize_models,
                                    whisper_device="cpu"))
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(make(d))
        vp = w.voiceprint(os.path.join(d, "enrol.mp3"))
        for name, keep in (("two", {D, P}), ("three", {D, P, C})):
            for label, p in (("numbered voices", None), ("doctor voiceprint", vp)):
                r = w.transcribe(os.path.join(d, f"{name}.wav"), doctor_print=p)
                ok, n = score(r.text, keep, p is not None)
                print(f"{name} voices, {label}: {ok}/{n} lines right  {r.speakers}")


if __name__ == "__main__":
    main()
