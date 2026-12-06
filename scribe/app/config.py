"""
config.py - every setting comes from an environment variable, so Docker can change it
without touching the code. Defaults are safe for a laptop demo.
"""
import os
from dataclasses import dataclass, field


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    data_dir: str = field(default_factory=lambda: os.environ.get("SCRIBE_DATA_DIR", "data"))
    # "whisper" (real speech-to-text) or "fake" (tests and UI work without a model)
    transcriber: str = field(default_factory=lambda: os.environ.get("SCRIBE_TRANSCRIBER", "whisper"))
    whisper_model: str = field(default_factory=lambda: os.environ.get("SCRIBE_WHISPER_MODEL", "large-v3-turbo"))
    whisper_language: str = field(default_factory=lambda: os.environ.get("SCRIBE_WHISPER_LANGUAGE", "ur"))
    whisper_prompt: str = field(default_factory=lambda: os.environ.get("SCRIBE_WHISPER_PROMPT", "ڈاکٹر اور مریض کی گفتگو۔"))
    # Medicine names Whisper should favour. Tested 4 Dec 2026 on synthetic visits: fixed "Ferus Sulfate" ->
    # "Ferrous sulphate" and moved "Perseumol" to "Peracetamol", with no Hindi script or leaked words.
    # Keep it short (it shares the 224-token prompt space). Empty: off.
    whisper_hotwords: str = field(default_factory=lambda: os.environ.get("SCRIBE_WHISPER_HOTWORDS", "Paracetamol, Panadol, Calpol, syrup, ml, mg, ferrous sulphate, metformin, amoxicillin, Augmentin, azithromycin, ciprofloxacin, omeprazole, Risek, ibuprofen, Brufen, mefenamic acid, Ponstan, cetirizine, salbutamol, amlodipine, atorvastatin, insulin, CBC, HbA1c"))
    # the hospital's own formulary, added to app/data/medicines.txt for the medicine-name check
    medicines_file: str = field(default_factory=lambda: os.environ.get("SCRIBE_MEDICINES_FILE", ""))
    whisper_device: str = field(default_factory=lambda: os.environ.get("SCRIBE_WHISPER_DEVICE", "auto"))
    # who writes the note: "claude" (Anthropic API), "local" (open model on the hospital's server) or "fake"
    note_writer: str = field(default_factory=lambda: os.environ.get("SCRIBE_NOTE_WRITER", "claude"))
    claude_model: str = field(default_factory=lambda: os.environ.get("SCRIBE_CLAUDE_MODEL", "claude-opus-5-5"))
    # "local": an OpenAI-compatible server inside the hospital (vLLM, Ollama, llama.cpp) running an open model
    local_llm_url: str = field(default_factory=lambda: os.environ.get("SCRIBE_LOCAL_LLM_URL", "http://localhost:8000/v1"))
    local_llm_model: str = field(default_factory=lambda: os.environ.get("SCRIBE_LOCAL_LLM_MODEL", "Qwen/Qwen3-32B"))
    local_llm_key: str = field(default_factory=lambda: os.environ.get("SCRIBE_LOCAL_LLM_KEY", ""))
    # Where approved notes go: "fhir" (POST a FHIR transaction bundle), "webhook" (POST our JSON), "none"
    erp_mode: str = field(default_factory=lambda: os.environ.get("SCRIBE_ERP_MODE", "fhir"))
    erp_url: str = field(default_factory=lambda: os.environ.get("SCRIBE_ERP_URL", "http://localhost:8091/fhir"))
    erp_token: str = field(default_factory=lambda: os.environ.get("SCRIBE_ERP_TOKEN", ""))
    # Audio is deleted as soon as it is transcribed, unless this is switched on
    keep_audio: bool = field(default_factory=lambda: _bool("SCRIBE_KEEP_AUDIO", False))
    # Load the speech model at start-up instead of on the first recording (on in docker-compose)
    preload: bool = field(default_factory=lambda: _bool("SCRIBE_PRELOAD", False))
    max_audio_mb: int = field(default_factory=lambda: int(os.environ.get("SCRIBE_MAX_AUDIO_MB", "100")))
    hospital_system: str = field(default_factory=lambda: os.environ.get("SCRIBE_MRN_SYSTEM", "urn:healthsync:mrn"))
    access_code: str = field(default_factory=lambda: os.environ.get("SCRIBE_ACCESS_CODE", ""))
    # First admin account, created at start-up only when no account exists yet
    admin_username: str = field(default_factory=lambda: os.environ.get("SCRIBE_ADMIN_USERNAME", ""))
    admin_name: str = field(default_factory=lambda: os.environ.get("SCRIBE_ADMIN_NAME", "Administrator"))
    admin_password: str = field(default_factory=lambda: os.environ.get("SCRIBE_ADMIN_PASSWORD", ""))
    timezone: str = field(default_factory=lambda: os.environ.get("SCRIBE_TIMEZONE", "Asia/Karachi"))
    # timed work (retention, follow-up call scheduler); tests switch it off and run it by hand
    background_jobs: bool = field(default_factory=lambda: _bool("SCRIBE_JOBS", True))
    # ---- compliance ----
    # base64 of 32 random bytes (python -m app.crypto). Empty: a key file in the data folder.
    data_key: str = field(default_factory=lambda: os.environ.get("SCRIBE_DATA_KEY", ""))
    # days after a note is sent (or a visit fails) before transcript, note and patient details are
    # removed from the scribe; the hospital system keeps the approved note. 0 = keep.
    retention_days: int = field(default_factory=lambda: int(os.environ.get("SCRIBE_RETENTION_DAYS", "30")))
    # ---- follow-up calls (see calls.py) ----
    # "off", "fake" (simulated calls, for demos and tests) or "twilio" (real calls: Twilio + OpenAI voice)
    call_provider: str = field(default_factory=lambda: os.environ.get("SCRIBE_CALLS", "off"))
    wellbeing_after_days: int = field(default_factory=lambda: int(os.environ.get("SCRIBE_WELLBEING_AFTER_DAYS", "3")))
    call_hours: str = field(default_factory=lambda: os.environ.get("SCRIBE_CALL_HOURS", "10-19"))
    call_attempts: int = field(default_factory=lambda: int(os.environ.get("SCRIBE_CALL_ATTEMPTS", "3")))
    hospital_name: str = field(default_factory=lambda: os.environ.get("SCRIBE_HOSPITAL_NAME", "the hospital"))
    hospital_phone: str = field(default_factory=lambda: os.environ.get("SCRIBE_HOSPITAL_PHONE", ""))
    public_url: str = field(default_factory=lambda: os.environ.get("SCRIBE_PUBLIC_URL", ""))
    twilio_sid: str = field(default_factory=lambda: os.environ.get("TWILIO_ACCOUNT_SID", ""))
    twilio_token: str = field(default_factory=lambda: os.environ.get("TWILIO_AUTH_TOKEN", ""))
    twilio_from: str = field(default_factory=lambda: os.environ.get("TWILIO_FROM_NUMBER", ""))
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    openai_live_url: str = field(default_factory=lambda: os.environ.get("OPENAI_LIVE_URL", "wss://api.openai.com/v1/live/sessions"))
    openai_live_model: str = field(default_factory=lambda: os.environ.get("OPENAI_LIVE_MODEL", "gpt-live-1.1"))
    openai_delegate_model: str = field(default_factory=lambda: os.environ.get("OPENAI_DELEGATE_MODEL", "gpt-6-luna"))
    openai_live_voice: str = field(default_factory=lambda: os.environ.get("OPENAI_LIVE_VOICE", "marin"))
    # ---- speaker separation (see diarize.py) ----
    # "on": tell doctor and patient apart by voice; "off": the note AI works it out from the words
    diarize: str = field(default_factory=lambda: os.environ.get("SCRIBE_DIARIZE", "off"))
    diarize_models: str = field(default_factory=lambda: os.environ.get("SCRIBE_DIARIZE_MODELS", "/models/diarize"))
    # staff checks: folder with Dua's 5 ECG weight files (ecg_parth3_fold0-4.pt); heart rate needs no files
    ecg_models: str = field(default_factory=lambda: os.environ.get("SCRIBE_ECG_MODELS", "/finetuned/ecg"))


def get_settings() -> Settings:
    return Settings()
