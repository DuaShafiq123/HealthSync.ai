"""LoRA fine-tune Whisper large-v3-turbo on mixed Urdu/English manifests.
python train_lora.py --data /workspace/data --out /workspace/out [--extra med_train.jsonl]
"""
import argparse, json, random, torch, soundfile as sf, librosa
from dataclasses import dataclass
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)
from peft import LoraConfig, get_peft_model

p = argparse.ArgumentParser()
p.add_argument("--data", default="/workspace/data"); p.add_argument("--out", default="/workspace/out")
p.add_argument("--model", default="openai/whisper-large-v3-turbo")
p.add_argument("--extra", nargs="*", default=[]); p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--bs", type=int, default=16)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--ts_frac", type=float, default=0.5); p.add_argument("--med_repeat", type=int, default=2)
p.add_argument("--workers", type=int, default=16); p.add_argument("--eval_steps", type=int, default=500)
p.add_argument("--val_n", type=int, default=300)
p.add_argument("--full", action="store_true", help="full fine-tune instead of LoRA")
p.add_argument("--grad_ckpt", type=int, default=1)
a = p.parse_args()

proc = WhisperProcessor.from_pretrained(a.model, language="urdu", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32 if a.full else torch.bfloat16)
model.config.forced_decoder_ids = None; model.generation_config.language = "ur"; model.generation_config.task = "transcribe"
if not a.full:
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    model.print_trainable_parameters()
    for n, p_ in model.named_parameters():
        if p_.requires_grad: p_.data = p_.data.float()
else:
    model.model.encoder.conv1.requires_grad_(False); model.model.encoder.conv2.requires_grad_(False)  # keep the audio front-end stable

tok = proc.tokenizer
SOT, UR, TR, NOTS, EOT = (tok.convert_tokens_to_ids(t) for t in ("<|startoftranscript|>", "<|ur|>", "<|transcribe|>", "<|notimestamps|>", "<|endoftext|>"))
def ts(sec): return tok.convert_tokens_to_ids(f"<|{min(30.0, round(sec / 0.02) * 0.02):.2f}|>")
def labels(r):
    body = tok.encode(" " + r["text"], add_special_tokens=False)
    if random.random() < a.ts_frac and r["dur"] <= 29.5:
        ids = [SOT, UR, TR, ts(0.0)] + body + [ts(r["dur"]), EOT]
    else:
        ids = [SOT, UR, TR, NOTS] + body + [EOT]
    return ids[:448]
import numpy as np
from scipy.signal import fftconvolve
def augment(y):
    if random.random() < .3: y = librosa.effects.time_stretch(y, rate=random.uniform(.9, 1.1))
    if random.random() < .3:  # small synthetic room: exponentially decaying noise impulse response
        n = int(16000 * random.uniform(.1, .4)); ir = np.random.randn(n).astype("float32") * np.exp(-np.linspace(0, 8, n)).astype("float32")
        ir[0] = 1; y = fftconvolve(y, ir)[: len(y)].astype("float32"); y /= max(1e-6, np.abs(y).max())
    if random.random() < .5:  # brown/pink-ish background noise at 10-30 dB SNR
        nz = np.cumsum(np.random.randn(len(y))).astype("float32"); nz -= nz.mean(); nz /= max(1e-6, nz.std())
        snr = random.uniform(10, 30); y = y + nz * (np.sqrt((y ** 2).mean()) / 10 ** (snr / 20))
    return (y * random.uniform(.4, 1.0) / max(1e-6, np.abs(y).max())).astype("float32")
def load(path): return [json.loads(l) for l in open(path, encoding="utf-8")]
class DS(torch.utils.data.Dataset):
    def __init__(s, rows, aug): s.rows, s.aug = rows, aug
    def __len__(s): return len(s.rows)
    def __getitem__(s, i):
        r = s.rows[i]; y, sr = sf.read(r["audio"], dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        if sr != 16000: y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        if s.aug: y = augment(y)
        return {"f": proc.feature_extractor(y, sampling_rate=16000).input_features[0], "l": labels(r)}
@dataclass
class Collate:
    def __call__(s, b):
        x = torch.from_numpy(np.stack([i["f"] for i in b])).to(torch.float32 if a.full else torch.bfloat16)
        lab = proc.tokenizer.pad({"input_ids": [i["l"] for i in b]}, return_tensors="pt")
        ids = lab["input_ids"].masked_fill(lab["attention_mask"].eq(0), -100)
        if (ids[:, 0] == model.config.decoder_start_token_id).all(): ids = ids[:, 1:]
        return {"input_features": x, "labels": ids}

train = load(f"{a.data}/train.jsonl")
for e in a.extra: train += load(e) * a.med_repeat
random.shuffle(train); print("train clips", len(train))
val = load(f"{a.data}/val.jsonl")[: a.val_n]
args = Seq2SeqTrainingArguments(output_dir=a.out, per_device_train_batch_size=a.bs, per_device_eval_batch_size=8,
    learning_rate=a.lr, warmup_steps=100, num_train_epochs=a.epochs, max_steps=a.max_steps, bf16=True,
    gradient_checkpointing=bool(a.grad_ckpt), gradient_checkpointing_kwargs={"use_reentrant": False}, eval_strategy="steps", eval_steps=a.eval_steps, save_steps=a.eval_steps, save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
    logging_steps=25, remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=a.workers,
    report_to="none", lr_scheduler_type="cosine", weight_decay=0.01,
    optim="adamw_torch_fused", dataloader_prefetch_factor=4, dataloader_persistent_workers=True)
if not a.full: model.enable_input_require_grads()
Seq2SeqTrainer(model=model, args=args, train_dataset=DS(train, True), eval_dataset=DS(val, False),
               data_collator=Collate()).train()
if a.full:
    model.save_pretrained(f"{a.out}/merged"); proc.save_pretrained(f"{a.out}/merged")
else:
    model.save_pretrained(f"{a.out}/lora"); proc.save_pretrained(f"{a.out}/lora")
    merged = model.merge_and_unload(); merged.save_pretrained(f"{a.out}/merged"); proc.save_pretrained(f"{a.out}/merged")
print("done")
