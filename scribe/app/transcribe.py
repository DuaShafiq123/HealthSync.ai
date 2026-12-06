"""
transcribe.py - audio file -> text, using Whisper (faster-whisper, runs on the CPU, no PyTorch).

The model is set by SCRIBE_WHISPER_MODEL. Default "large-v3-turbo" handles Urdu mixed with
English medical words. For pure Urdu try "kingabzpro/whisper-large-v3-urdu-ct2" (Hugging Face,
Apache-2.0). The model is downloaded once and cached (in Docker: the hf-cache volume).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from . import spelling
from .config import Settings


@dataclass
class Transcript:
    text: str
    confidence: float      # 0..1, rough: mean token probability of the spoken segments
    language: str
    duration_s: float
    # how the lines were split between speakers: None (not attempted), or
    # {"method": "voice", "speakers": 2, "doctor_match": 0.71 | None}
    speakers: Optional[dict] = None


class Transcriber(Protocol):
    def transcribe(self, audio_path: str, doctor_print: Optional[Sequence[float]] = None,
                   diarize: bool = True) -> Transcript: ...


class WhisperTranscriber:
    def __init__(self, settings: Settings):
        from faster_whisper import WhisperModel   # optional dependency, only needed here
        device = settings.whisper_device
        compute = "int8" if device in ("cpu", "auto") else "float16"
        self.model = WhisperModel(settings.whisper_model, device=device, compute_type=compute)
        self.language = settings.whisper_language or None
        self.prompt = settings.whisper_prompt
        self.hotwords = settings.whisper_hotwords.strip()
        self.diarizer = None
        if settings.diarize == "on":
            from .diarize import Diarizer, download, models_present
            if not models_present(settings.diarize_models):
                logging.getLogger("scribe").info("downloading the speaker models (40 MB) to %s", settings.diarize_models)
                download(settings.diarize_models)
            self.diarizer = Diarizer(settings.diarize_models)

    def voiceprint(self, audio_path: str) -> list[float]:
        """The doctor's voiceprint from a short sample of them speaking (enrolment)."""
        if self.diarizer is None:
            raise RuntimeError("Speaker separation is off (SCRIBE_DIARIZE=on to use it)")
        from faster_whisper import decode_audio
        return self.diarizer.voiceprint(decode_audio(audio_path, sampling_rate=16000))

    def transcribe(self, audio_path: str, doctor_print: Optional[Sequence[float]] = None,
                   diarize: bool = True) -> Transcript:
        use_voices = diarize and self.diarizer is not None
        audio = audio_path
        if use_voices:
            from faster_whisper import decode_audio
            audio = decode_audio(audio_path, sampling_rate=16000)   # decoded once, used by both models
        segments, info = self.model.transcribe(
            audio, word_timestamps=use_voices,
            language=self.language, vad_filter=True, beam_size=5,
            # A short, neutral Urdu-script prompt keeps the output in Urdu script. Tested 18 Nov 2026:
            # an English prompt full of medical words made large-v3-turbo write Hindi (Devanagari)
            # script, and a long Urdu prompt with medical words leaked its words into the transcript.
            initial_prompt=self.prompt or None,
            hotwords=self.hotwords or None,       # medicine names (see config)
            # do not feed earlier text back in: stops repeated sentences on long recordings
            condition_on_previous_text=False)
        texts, weights, probs, words = [], [], [], []
        for s in segments:
            t = s.text.strip()
            if not t:
                continue
            texts.append(t)
            words += [(w.start, w.end, w.word) for w in (s.words or [])]
            length = max(s.end - s.start, 0.1)
            spoken = 1.0 - min(max(s.no_speech_prob, 0.0), 1.0)
            weights.append(length)
            probs.append(math.exp(s.avg_logprob) * spoken)
        conf = sum(p * w for p, w in zip(probs, weights, strict=True)) / sum(weights) if weights else 0.0
        text, speakers = "\n".join(texts), None
        if use_voices and words:
            try:
                text, speakers = self._by_speaker(audio, words, doctor_print)
            except Exception:                    # speaker separation is a bonus: never lose the transcript
                logging.getLogger("scribe").exception("speaker separation failed; using the plain transcript")
                speakers = {"method": "failed"}
        text = spelling.fix(text)                # known mishearings: "بکھار" -> "بخار", "پینڈول" -> Panadol
        return Transcript(text=text, confidence=round(conf, 3), language=info.language,
                          duration_s=round(info.duration, 1), speakers=speakers)

    def _by_speaker(self, samples, words, doctor_print) -> tuple[str, dict]:
        from .diarize import Word, assign, speaker_names
        turns = self.diarizer.turns(samples)
        prints = self.diarizer.speaker_prints(samples, turns) if doctor_print else {}
        names, match = speaker_names(turns, prints, doctor_print)
        text = assign([Word(a, b, t) for a, b, t in words], turns, names)
        return text, {"method": "voice", "speakers": len(names),
                      "doctor_match": None if match is None else round(match, 2),
                      "doctor_found": "Doctor" in names.values()}


class FakeTranscriber:
    """Returns a fixed code-mixed Urdu consultation. Used by tests and for UI work without a model."""
    TEXT = ("Doctor: Assalam o alaikum, batayein kya masla hai?\n"
            "Patient: Doctor sahab teen hafte se thakawat hai aur khare hone pe chakkar aata hai.\n"
            "Doctor: Seene mein dard ya saans phoolna?\n"
            "Patient: Nahi, seene mein dard nahi.\n"
            "Doctor: BP 100/60 hai. CBC karwa lein. Tablet ferrous sulphate 200 mg din mein do baar, ek mahina. "
            "Do hafte baad report ke saath aayein.")

    def transcribe(self, audio_path: str, doctor_print=None, diarize: bool = True) -> Transcript:
        return Transcript(text=self.TEXT, confidence=0.9, language="ur", duration_s=42.0)

    def voiceprint(self, audio_path: str) -> list[float]:
        return [0.1, 0.2, 0.3]


def make_transcriber(settings: Settings) -> Transcriber:
    if settings.transcriber == "fake":
        return FakeTranscriber()
    if settings.transcriber == "whisper":
        return WhisperTranscriber(settings)
    raise ValueError(f"SCRIBE_TRANSCRIBER must be 'whisper' or 'fake', got {settings.transcriber!r}")
