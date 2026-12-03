"""
diarize.py - who spoke when: tells the doctor's voice apart from the patient's.

Without this, the note AI has to guess from the words which lines the doctor said. With it:
  1. a speaker-segmentation model (pyannote segmentation 3.0, MIT) finds where voices change,
  2. a speaker-embedding model (3D-Speaker ERes2Net, Apache-2.0) turns each stretch into a voiceprint,
     and stretches with similar voiceprints are grouped into one speaker,
  3. each word Whisper heard is given to the speaker talking at that moment,
  4. if the doctor recorded a short voice sample once (their "voiceprint"), the speaker whose voice
     matches it is labelled Doctor and the others Patient / Speaker N. Without a voiceprint the lines
     are labelled Speaker 1, Speaker 2, ... and the note AI decides which voice is the doctor's, once
     per voice instead of once per sentence.

Both models run on the CPU through onnxruntime (sherpa-onnx), no PyTorch, about 40 MB together.
Download them once:  python -m app.diarize /models/diarize
"""
from __future__ import annotations

import os
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from typing import Optional, Sequence

SEGMENTATION_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
                    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
EMBEDDING_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
                 "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
SEGMENTATION = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
EMBEDDING = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
RATE = 16000
MATCH = 0.5            # cosine similarity above which a voice is taken to be the enrolled doctor


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Turn:
    start: float
    end: float
    speaker: int


def models_present(models_dir: str) -> bool:
    return all(os.path.exists(os.path.join(models_dir, p)) for p in (SEGMENTATION, EMBEDDING))


def download(models_dir: str) -> None:
    os.makedirs(models_dir, exist_ok=True)
    if not os.path.exists(os.path.join(models_dir, SEGMENTATION)):
        archive = os.path.join(models_dir, "segmentation.tar.bz2")
        urllib.request.urlretrieve(SEGMENTATION_URL, archive)
        with tarfile.open(archive) as t:
            t.extractall(models_dir, filter="data")
        os.remove(archive)
    if not os.path.exists(os.path.join(models_dir, EMBEDDING)):
        urllib.request.urlretrieve(EMBEDDING_URL, os.path.join(models_dir, EMBEDDING))


class Diarizer:
    def __init__(self, models_dir: str, threshold: float = 0.6):
        import sherpa_onnx                      # optional dependency, only needed here
        if not models_present(models_dir):
            raise FileNotFoundError(f"Speaker models not found in {models_dir}. Run: python -m app.diarize {models_dir}")
        self._sherpa = sherpa_onnx
        self.models_dir = models_dir
        self.threshold = threshold
        self._embedder = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=os.path.join(models_dir, EMBEDDING), num_threads=2))

    def _pipeline(self, num_speakers: int = -1):
        s = self._sherpa
        cfg = s.OfflineSpeakerDiarizationConfig(
            segmentation=s.OfflineSpeakerSegmentationModelConfig(
                pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(model=os.path.join(self.models_dir, SEGMENTATION)),
                num_threads=2),
            embedding=s.SpeakerEmbeddingExtractorConfig(model=os.path.join(self.models_dir, EMBEDDING), num_threads=2),
            clustering=s.FastClusteringConfig(num_clusters=num_speakers, threshold=self.threshold),
            min_duration_on=0.3, min_duration_off=0.5)
        return s.OfflineSpeakerDiarization(cfg)

    def turns(self, samples, num_speakers: int = -1) -> list[Turn]:
        result = self._pipeline(num_speakers).process(samples).sort_by_start_time()
        return [Turn(t.start, t.end, t.speaker) for t in result]

    def voiceprint(self, samples) -> list[float]:
        stream = self._embedder.create_stream()
        stream.accept_waveform(RATE, samples)
        stream.input_finished()
        return list(self._embedder.compute(stream))

    def speaker_prints(self, samples, turns: Sequence[Turn]) -> dict[int, list[float]]:
        """One voiceprint per speaker, from that speaker's longest stretches (up to 30 s)."""
        import numpy as np
        out = {}
        for spk in {t.speaker for t in turns}:
            mine = sorted((t for t in turns if t.speaker == spk), key=lambda t: t.end - t.start, reverse=True)
            parts, total = [], 0.0
            for t in mine:
                if total >= 30:
                    break
                parts.append(samples[int(t.start * RATE):int(t.end * RATE)])
                total += t.end - t.start
            if total >= 1.0:
                out[spk] = self.voiceprint(np.concatenate(parts))
        return out


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def speaker_names(turns: Sequence[Turn], prints: dict[int, list[float]],
                  doctor_print: Optional[Sequence[float]]) -> tuple[dict[int, str], Optional[float]]:
    """Speaker number -> label. Returns the labels and the doctor match score (None: no voiceprint)."""
    order = []                                   # speakers in order of first appearance
    for t in turns:
        if t.speaker not in order:
            order.append(t.speaker)
    names = {s: f"Speaker {i + 1}" for i, s in enumerate(order)}
    if not doctor_print or not prints:
        return names, None
    scores = {s: cosine(p, doctor_print) for s, p in prints.items()}
    best = max(scores, key=scores.get)
    if scores[best] < MATCH:
        return names, scores[best]
    others = [s for s in order if s != best]
    names = {best: "Doctor"}
    if len(others) == 1:
        names[others[0]] = "Patient"
    else:
        for i, s in enumerate(others):
            names[s] = f"Speaker {i + 2}"           # patient or companion: the note AI decides
    return names, scores[best]


def assign(words: Sequence[Word], turns: Sequence[Turn], names: dict[int, str]) -> str:
    """Give each word to the speaker talking at its midpoint (or the nearest one) and join the words
    into labelled lines: 'Doctor: ...', 'Patient: ...'."""
    lines: list[list] = []
    for w in words:
        mid = (w.start + w.end) / 2
        spk = None
        for t in turns:
            if t.start <= mid <= t.end:
                spk = t.speaker
                break
        if spk is None and turns:
            spk = min(turns, key=lambda t: min(abs(mid - t.start), abs(mid - t.end))).speaker
        label = names.get(spk, "Speaker ?")
        if lines and lines[-1][0] == label:
            lines[-1][1].append(w.text)
        else:
            lines.append([label, [w.text]])
    return "\n".join(f"{label}: {''.join(ws).strip()}" for label, ws in lines if ''.join(ws).strip())


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "/models/diarize"
    download(target)
    print("speaker models ready in", target)
