"""After prep_data.py has downloaded clips: resample to 16 kHz mono once, build train/val manifests,
and build an independent TEST set from the hand-corrected US-benchmark (minus anything also in the corpus).
python build_data.py --root /workspace/data/urduspeech --out /workspace/data
"""
import argparse, json, random, re, glob, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import soundfile as sf, soxr, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/workspace/data/urduspeech")
ap.add_argument("--out", default="/workspace/data"); ap.add_argument("--min_conf", type=float, default=0.9)
a = ap.parse_args(); W = Path(a.out) / "wav16"

def to16(src):
    dst = W / Path(src).relative_to(a.root).with_suffix(".wav")
    if dst.exists(): return str(dst), sf.info(str(dst)).duration
    try:
        y, sr = sf.read(src, dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        if sr != 16000: y = soxr.resample(y, sr, 16000)
        dst.parent.mkdir(parents=True, exist_ok=True); sf.write(dst, y, 16000, subtype="PCM_16"); return str(dst), len(y) / 16000
    except Exception: return None, 0.0

clean = lambda t: re.sub(r"\s+", " ", (t or "")).strip()
corpus = []
for jl in glob.glob(f"{a.root}/corpus/*/*/*/*_final_transcription.jsonl"):
    sub, length, cat = Path(jl).parts[-4:-1]
    for line in open(jl, encoding="utf-8"):
        try: r = json.loads(line)
        except Exception: continue
        src = f"{a.root}/corpus/{sub}/{length}/{cat}/audio/{r['Audio_Clip']}"; d = float(r.get("Duration_seconds") or 0)
        if not os.path.exists(src) or not clean(r.get("Transcription")) or not (1 <= d <= 29.5): continue
        if float(r.get("Confidence_score") or 0) < a.min_conf: continue
        corpus.append({"src": src, "text": clean(r["Transcription"]), "dur": d, "spk": f"{sub}/{cat}/{r.get('Speaker_id')}"})  # speaker ids are per category

bench = []
for jl in glob.glob(f"{a.root}/benchmark/US-benchmark-CS/short/*/clean_transcription.jsonl"):
    for line in open(jl, encoding="utf-8"):
        r = json.loads(line); t = clean(r.get("ground_truth") or r.get("Transcription"))
        src = str(Path(jl).parent / "audio" / r["Audio_Clip"])
        if t and os.path.exists(src): bench.append({"src": src, "text": t, "dur": float(r.get("Duration_seconds") or 0), "spk": "bench"})
corpus_text = {r["text"] for r in corpus}; btext = {r["text"] for r in bench}
bench = [r for r in bench if r["text"] not in corpus_text]          # drop the few verbatim overlaps
corpus = [r for r in corpus if r["text"] not in btext]

random.seed(0); random.shuffle(corpus)
spk = sorted({r["spk"] for r in corpus}); random.shuffle(spk); vs = set(spk[: max(3, len(spk) // 30)])
val = [r for r in corpus if r["spk"] in vs][:800]; train = [r for r in corpus if r["spk"] not in vs]
with ProcessPoolExecutor(max(4, os.cpu_count() - 8)) as ex:
    for rows in (train, val, bench):
        for r, (p, d) in zip(rows, ex.map(to16, [r["src"] for r in rows], chunksize=64)):
            r["audio"], r["dur"] = p, round(d, 3)   # real duration: the metadata is approximate and timestamps need the truth
for name, rows in (("train", train), ("val", val), ("test_bench", bench)):
    rows = [r for r in rows if r.get("audio") and 0.5 <= r["dur"] <= 30.0]
    with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("audio", "text", "dur", "spk")}, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} clips, {sum(r['dur'] for r in rows)/3600:.1f} h")
