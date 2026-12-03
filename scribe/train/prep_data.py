"""Pick ~N hours of code-switched Urdu/English clips from ASLP-lab/UrduSpeech and download only those.
python prep_data.py --out /workspace/data --hours 40
"""
import argparse, json, random, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

p = argparse.ArgumentParser()
p.add_argument("--out", default="/workspace/data"); p.add_argument("--hours", type=float, default=40)
p.add_argument("--cs_share", type=float, default=0.8); p.add_argument("--min_conf", type=float, default=0.9)
a = p.parse_args()
R = "ASLP-lab/UrduSpeech"
root = Path(snapshot_download(R, repo_type="dataset", local_dir=f"{a.out}/urduspeech",
        allow_patterns=["corpus/US-CS/short/*/*_final_transcription.jsonl", "corpus/US-Std/short/*/*_final_transcription.jsonl"]))
rows = []
for jl in root.glob("corpus/*/short/*/*_final_transcription.jsonl"):
    for line in jl.read_text(encoding="utf-8").splitlines():
        try: r = json.loads(line)
        except Exception: continue
        t = (r.get("Transcription") or "").strip(); d = float(r.get("Duration_seconds") or 0)
        if not t or not (1.0 <= d <= 29.5) or float(r.get("Confidence_score") or 0) < a.min_conf: continue
        rel = f"corpus/{jl.parts[-4]}/short/{jl.parent.name}/audio/{r['Audio_Clip']}"
        rows.append({"rel": rel, "text": re.sub(r"\s+", " ", t), "dur": d, "spk": r.get("Speaker_id"), "cs": jl.parts[-4] == "US-CS"})
random.seed(0); random.shuffle(rows)
spk = sorted({r["spk"] for r in rows}); random.shuffle(spk); val_spk = set(spk[: max(3, len(spk) // 25)])
def take(pool, secs):
    out, tot = [], 0.0
    for r in pool:
        if tot >= secs: break
        out.append(r); tot += r["dur"]
    return out
tr = [r for r in rows if r["spk"] not in val_spk]
train = take([r for r in tr if r["cs"]], a.hours * 3600 * a.cs_share) + take([r for r in tr if not r["cs"]], a.hours * 3600 * (1 - a.cs_share))
val = take([r for r in rows if r["spk"] in val_spk and r["cs"]], 3000)
need = train + val
def get(r):
    for _ in range(3):
        try: r["audio"] = hf_hub_download(R, r["rel"], repo_type="dataset", local_dir=f"{a.out}/urduspeech"); return True
        except Exception: pass
    return False
with ThreadPoolExecutor(128) as ex:
    ok = list(ex.map(get, need))
print("downloaded", sum(ok), "of", len(need))
for name, rs in (("train", train), ("val", val)):
    good = [r for r in rs if r.get("audio")]
    with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in good: f.write(json.dumps({k: r[k] for k in ("audio", "text", "dur", "spk")}, ensure_ascii=False) + "\n")
    print(name, len(good), "clips", round(sum(r["dur"] for r in good) / 3600, 1), "h")
