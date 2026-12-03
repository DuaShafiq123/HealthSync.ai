"""WER / CER / English-term recall for a Whisper checkpoint on one or more manifests.
python eval_asr.py --model openai/whisper-large-v3-turbo --sets /workspace/data/test_bench.jsonl /workspace/med_data/med_val.jsonl --tag base
Normalisation: lowercase Latin, unify Arabic/Urdu letter variants, drop punctuation (incl. ۔ ، ؟), collapse spaces.
"""
import argparse, json, re, unicodedata, torch, soundfile as sf, soxr, jiwer
from transformers import WhisperForConditionalGeneration, WhisperProcessor
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--sets", nargs="+", required=True)
ap.add_argument("--tag", default="run"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--out", default="/workspace/eval"); ap.add_argument("--beams", type=int, default=1); a = ap.parse_args()
MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "ۀ": "ۂ", "أ": "ا", "إ": "ا", "آ": "آ"})
def norm(t):
    t = unicodedata.normalize("NFC", t).translate(MAP).lower()
    t = re.sub(r"[ً-ٰٟ]", "", t)                       # Arabic diacritics
    t = re.sub(r"[^\w\s']|_", " ", t)                                   # punctuation incl ۔ ، ؟
    return re.sub(r"\s+", " ", t).strip()
proc = WhisperProcessor.from_pretrained(a.model)
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
import os; os.makedirs(a.out, exist_ok=True); summary = {}
for path in a.sets:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if a.limit: rows = rows[: a.limit]
    hyps = []
    for i in range(0, len(rows), a.bs):
        b = rows[i:i + a.bs]; aud, owner = [], []
        for k, r in enumerate(b):
            y, sr = sf.read(r["audio"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
            y = soxr.resample(y, sr, 16000) if sr != 16000 else y
            for s0 in range(0, max(1, len(y)), 30 * 16000): aud.append(y[s0:s0 + 30 * 16000]); owner.append(k)
        feats = proc.feature_extractor(aud, sampling_rate=16000, return_tensors="pt").input_features.half().cuda()
        with torch.no_grad():
            out = model.generate(feats, language="ur", task="transcribe", num_beams=a.beams, max_new_tokens=220)
        dec = proc.batch_decode(out, skip_special_tokens=True); parts = [[] for _ in b]
        for k, t in zip(owner, dec): parts[k].append(t.strip())
        hyps += [" ".join(p) for p in parts]
    refs = [norm(r["text"]) for r in rows]; hy = [norm(h) for h in hyps]
    keep = [i for i, r in enumerate(refs) if r]
    R = [refs[i] for i in keep]; H = [hy[i] for i in keep]
    wer, cer = jiwer.wer(R, H), jiwer.cer(R, H)
    def looped(h, r):
        w = h.split(); return len(w) > 1.8 * max(4, len(r.split())) or (len(w) >= 8 and len(set(w[-8:])) <= 2)
    ok = [k for k in range(len(R)) if not looped(H[k], R[k])]
    wer_nl = jiwer.wer([R[k] for k in ok], [H[k] for k in ok]) if ok else 1.0
    # English-term recall: every Latin-script word in the reference must appear in the hypothesis
    tot = hit = 0
    for r, h in zip(R, H):
        hw = set(h.split())
        for w in re.findall(r"[a-z][a-z0-9']+", r): tot += 1; hit += w in hw
    name = os.path.basename(path).replace(".jsonl", "")
    summary[name] = {"n": len(R), "wer": round(wer, 4), "loop_rate": round(1 - len(ok) / len(R), 4), "wer_no_loops": round(wer_nl, 4), "cer": round(cer, 4), "english_word_recall": round(hit / max(1, tot), 4), "english_words": tot}
    print(a.tag, name, summary[name], flush=True)
    with open(f"{a.out}/{a.tag}_{name}.jsonl", "w", encoding="utf-8") as f:
        for r, h in zip(rows, hyps): f.write(json.dumps({"ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
json.dump(summary, open(f"{a.out}/{a.tag}_summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))
