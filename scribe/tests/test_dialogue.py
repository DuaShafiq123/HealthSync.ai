"""The transcript on screen is every line of the real transcript, even when the note AI's own
dialogue leaves turns out."""
from app.dialogue import rebuild
from app.models import Turn

TRANSCRIPT = """Speaker 1: السلام علیکم، کیا مسئلہ ہے؟
Speaker 2: چار دن سے بخار ہے۔
Speaker 1: سردرد کے علاوہ کوئی اور چیز ہے؟
Speaker 2: ہاتھ میں درد ہوتا ہے۔
Speaker 1: ٹھیک ہے۔"""


def test_turns_the_ai_dropped_are_shown():
    ai = [Turn(speaker="doctor", text="السلام علیکم، کیا مسئلہ ہے؟"), Turn(speaker="patient", text="چار دن سے بخار ہے۔"),
          Turn(speaker="doctor", text="ٹھیک ہے۔")]                       # AI left out two turns
    turns = rebuild(TRANSCRIPT, ai)
    assert len(turns) == 5
    assert [t.speaker for t in turns] == ["doctor", "patient", "doctor", "patient", "doctor"]
    assert turns[3].text == "ہاتھ میں درد ہوتا ہے۔"


def test_voice_recognition_labels_are_kept():
    turns = rebuild("Doctor: کیسے ہیں؟\nPatient: ٹھیک ہوں۔", [])
    assert [t.speaker for t in turns] == ["doctor", "patient"]


def test_the_ai_decides_which_voice_is_the_doctor():
    ai = [Turn(speaker="patient", text="السلام علیکم، کیا مسئلہ ہے؟"), Turn(speaker="doctor", text="چار دن سے بخار ہے۔")]
    turns = rebuild(TRANSCRIPT, ai)
    assert turns[0].speaker == "patient" and turns[1].speaker == "doctor" and turns[3].speaker == "doctor"


def test_unlabelled_transcript_keeps_the_ai_dialogue():
    assert rebuild("السلام علیکم\nبخار ہے", [Turn(speaker="doctor", text="x")]) is None
