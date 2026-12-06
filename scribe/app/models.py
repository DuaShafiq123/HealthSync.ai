"""
models.py - the shapes of the data that move through the scribe.

ConsultNote is what the AI drafts from the conversation and what the doctor edits and approves.
Only what was actually said in the consultation goes in. Anything the AI is unsure about goes
in `uncertain`, never into the note as a fact.
"""
from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

MAX_QUESTIONS = 10


# ---------------- what the doctor types before recording ----------------
class Patient(BaseModel):
    # str_strip_whitespace: " MR-1 " and "MR-1" must be the same patient everywhere
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1)
    mrn: str = Field(min_length=1, description="Hospital medical record number")
    age: Optional[int] = Field(default=None, ge=0, le=130)
    sex: Optional[Literal["male", "female", "other"]] = None
    phone: Optional[str] = None


class PatientIn(Patient):
    """Registering a patient at reception: the MR number may be left empty, then one is made (HS-123456)."""
    mrn: Optional[str] = None


class ManualCheck(BaseModel):
    """A reading typed in by staff: a heart rate from an oximeter or by hand, or an ECG result read from
    the machine's printout. Saved next to the camera and model results, marked as entered."""
    model_config = ConfigDict(str_strip_whitespace=True)
    kind: Literal["heart_rate", "ecg"]
    bpm: Optional[int] = Field(default=None, ge=20, le=250)
    result: Optional[Literal["NORMAL", "ABNORMAL", "NOT SURE"]] = None
    finding: Optional[str] = Field(default=None, max_length=300)    # e.g. "sinus tachycardia" from the printout
    source: str = Field(min_length=1, max_length=60)                # oximeter, pulse by hand, ECG machine ...
    note: Optional[str] = Field(default=None, max_length=300)


class ConsentIn(BaseModel):
    """What the patient (or their guardian) agreed to, after the consent text was read to them."""
    recording: bool = Field(description="Record the conversation and have an AI write the draft note")
    doctor_agreed: bool = True
    follow_up_calls: bool = False        # an automated call after the visit (wellbeing, next appointment)
    given_by: Literal["patient", "guardian"] = "patient"
    guardian_name: Optional[str] = Field(default=None, max_length=120)
    guardian_relation: Optional[str] = Field(default=None, max_length=60)
    language: Literal["ur", "en"] = "ur"  # the language the consent text was read in


class SessionCreate(BaseModel):
    patient: Patient
    doctor: str = Field(min_length=1)
    department: Optional[str] = None
    # True (older clients: recording only) or the full consent record
    consent: Union[ConsentIn, bool] = Field(description="Patient AND doctor agreed to the recording")


# ---------------- the note the AI drafts ----------------
class Turn(BaseModel):
    speaker: Literal["doctor", "patient", "other"]
    text: str


class Symptom(BaseModel):
    name: str
    present: bool = True
    duration: Optional[str] = None      # as said, e.g. "3 weeks"
    detail: Optional[str] = None        # e.g. "worse on standing"


class Diagnosis(BaseModel):
    name: str
    certainty: Literal["confirmed", "suspected", "ruled_out"] = "suspected"
    icd10: Optional[str] = None


class Medication(BaseModel):
    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    instructions: Optional[str] = None


class FollowUp(BaseModel):
    needed: bool = False
    in_days: Optional[int] = Field(default=None, ge=0, le=3650)
    reason: Optional[str] = None


class Question(BaseModel):
    """A question for the doctor after the visit, about something the conversation left unclear
    or unsaid. The doctor's answer goes back to the AI, which updates the note (see note.revise)."""
    id: str
    question: str                       # in English, one fact per question
    why: str = ""                       # which part of the note it completes
    answer_type: Literal["text", "yes_no", "number", "choice"] = "text"
    options: list[str] = []             # only for "choice"
    answer: Optional[str] = None        # the doctor's answer (typed or dictated); None = not answered


class ConsultNote(BaseModel):
    chief_complaint: str = ""
    history: str = ""
    symptoms: list[Symptom] = []
    examination: str = ""
    assessment: list[Diagnosis] = []
    medications: list[Medication] = []
    tests_ordered: list[str] = []
    advice: list[str] = []
    follow_up: FollowUp = FollowUp()
    red_flags: list[str] = []
    patient_summary_urdu: str = ""      # plain Urdu summary the patient can take home
    uncertain: list[str] = []           # things the AI could not make out; the doctor checks these
    dialogue: list[Turn] = []           # transcript split into doctor / patient turns
    questions: list[Question] = []      # after-visit questions for the doctor (working material)


class Answers(BaseModel):
    """The doctor's answers to the after-visit questions, by question id. Empty text = no answer."""
    answers: dict[str, str]


# ---------------- the shape sent to Claude ----------------
# The API rejects ConsultNote as "Schema is too complex" (nine Optional fields = nine unions).
# So Claude fills this flat version: empty text "" and in_days -1 mean "not said", and
# to_note() turns them back into None. Keep the two in step.
class _SymptomOut(BaseModel):
    name: str
    present: bool
    duration: str
    detail: str


class _DiagnosisOut(BaseModel):
    name: str
    certainty: Literal["confirmed", "suspected", "ruled_out"]
    icd10: str


class _MedicationOut(BaseModel):
    name: str
    dose: str
    frequency: str
    duration: str
    instructions: str


class _FollowUpOut(BaseModel):
    needed: bool
    in_days: int
    reason: str


class _QuestionOut(BaseModel):
    question: str
    why: str
    answer_type: Literal["text", "yes_no", "number", "choice"]
    options: list[str]


class ConsultNoteOut(BaseModel):
    chief_complaint: str
    history: str
    symptoms: list[_SymptomOut]
    examination: str
    assessment: list[_DiagnosisOut]
    medications: list[_MedicationOut]
    tests_ordered: list[str]
    advice: list[str]
    follow_up: _FollowUpOut
    red_flags: list[str]
    patient_summary_urdu: str
    uncertain: list[str]
    dialogue: list[Turn]
    questions: list[_QuestionOut] = []

    def to_note(self) -> ConsultNote:
        n = lambda v: (v or "").strip() or None
        f = self.follow_up
        in_days = f.in_days if 0 <= f.in_days <= 3650 else None
        return ConsultNote(
            chief_complaint=self.chief_complaint, history=self.history,
            symptoms=[Symptom(name=x.name, present=x.present, duration=n(x.duration), detail=n(x.detail))
                      for x in self.symptoms],
            examination=self.examination,
            assessment=[Diagnosis(name=x.name, certainty=x.certainty, icd10=n(x.icd10)) for x in self.assessment],
            medications=[Medication(name=x.name, dose=n(x.dose), frequency=n(x.frequency),
                                    duration=n(x.duration), instructions=n(x.instructions))
                         for x in self.medications],
            tests_ordered=self.tests_ordered, advice=self.advice,
            follow_up=FollowUp(needed=f.needed, in_days=in_days, reason=n(f.reason)),
            red_flags=self.red_flags, patient_summary_urdu=self.patient_summary_urdu,
            uncertain=self.uncertain, dialogue=self.dialogue,
            questions=[Question(id=f"q{i + 1}", question=q.question.strip(), why=q.why.strip(),
                                answer_type=q.answer_type,
                                options=[o.strip() for o in q.options if o.strip()] if q.answer_type == "choice" else [])
                       for i, q in enumerate([q for q in self.questions if q.question.strip()][:MAX_QUESTIONS])])


# ---------------- what the API returns ----------------
SessionStatus = Literal[
    "waiting_for_audio", "transcribing", "drafting", "review",
    "sending", "sent", "send_failed", "failed",
    "withdrawn",                         # the patient withdrew consent; recording, transcript and note deleted
]


class SessionView(BaseModel):
    id: str
    status: SessionStatus
    patient: Patient
    doctor: str
    department: Optional[str]
    created_at: str
    transcript: Optional[str]
    transcript_confidence: Optional[float]
    note: Optional[ConsultNote]
    approved_at: Optional[str]
    erp_reference: Optional[str]
    error: Optional[str]
    ready_at: Optional[str] = None       # when the draft was ready for review
    sent_at: Optional[str] = None
    edit_stats: Optional[dict] = None    # what the doctor changed in the AI draft (see edits.py)
    doctor_id: Optional[str] = None      # the doctor's account, when accounts are in use
    consent: Optional[dict] = None       # the consent record (see consent.py)
    purged_at: Optional[str] = None      # patient data removed by the retention rule
    speakers: Optional[dict] = None      # how the transcript was split by voice (see diarize.py)


class StaffVisit(BaseModel):
    """What reception / nursing staff see: who, when, with whom, and when to come back.
    No transcript, no note, no diagnosis, no follow-up reason."""
    id: str
    status: SessionStatus
    created_at: str
    patient_name: str
    mrn: str
    phone: Optional[str]
    doctor: str
    department: Optional[str]
    follow_up_due: Optional[str] = None  # date, only once the doctor approved a note with a follow-up


# ---------------- accounts ----------------
class LoginBody(BaseModel):
    username: str = ""
    password: str = ""
    code: str = ""                       # the old shared access code (before accounts exist)


class UserCreate(BaseModel):
    username: str
    name: str
    role: Literal["admin", "doctor", "staff"]
    password: str


class UserUpdate(BaseModel):
    name: Optional[str] = None
    role: Optional[Literal["admin", "doctor", "staff"]] = None
    active: Optional[bool] = None
    password: Optional[str] = None
