"""Speaker separation: words go to the voice speaking at that moment; the enrolled doctor's voice is
labelled Doctor. The models themselves are tested in eval (they need the model files)."""
import sqlite3

from app.diarize import Turn, Word, assign, cosine, speaker_names
from conftest import make_scribe, start_visit, upload

TURNS = [Turn(0.0, 2.0, 1), Turn(2.2, 4.0, 0), Turn(4.1, 6.0, 1)]
WORDS = [Word(0.1, 0.5, " Assalam"), Word(0.6, 1.0, " o"), Word(1.1, 1.8, " alaikum,"),
         Word(2.3, 2.9, " sar"), Word(3.0, 3.5, " dard"), Word(3.6, 3.9, " hai."),
         Word(4.05, 4.15, " BP"),                   # midpoint 4.1: inside the third turn
         Word(4.5, 5.0, " check"), Word(5.1, 5.5, " karte"), Word(5.6, 5.9, " hain.")]


def test_words_go_to_the_speaker_talking_then():
    names, match = speaker_names(TURNS, {}, None)
    assert names == {1: "Speaker 1", 0: "Speaker 2"} and match is None     # numbered in order of speaking
    assert assign(WORDS, TURNS, names) == ("Speaker 1: Assalam o alaikum,\nSpeaker 2: sar dard hai.\n"
                                           "Speaker 1: BP check karte hain.")


def test_word_in_a_gap_goes_to_the_nearest_speaker():
    names = {0: "A", 1: "B"}
    assert assign([Word(2.15, 2.18, " ji")], TURNS, names) == "A: ji"


def test_enrolled_doctor_voice_is_labelled_doctor():
    prints = {1: [1.0, 0.0, 0.1], 0: [0.0, 1.0, 0.0]}
    names, match = speaker_names(TURNS, prints, [0.9, 0.05, 0.1])
    assert names == {1: "Doctor", 0: "Patient"} and match > 0.9
    assert assign(WORDS, TURNS, names).startswith("Doctor: Assalam")


def test_no_match_keeps_numbered_speakers():
    prints = {1: [1.0, 0.0], 0: [0.0, 1.0]}
    names, match = speaker_names(TURNS, prints, [-1.0, -1.0])
    assert names == {1: "Speaker 1", 0: "Speaker 2"} and match < 0.5


def test_three_voices_with_doctor():
    turns = TURNS + [Turn(6.5, 8.0, 2)]
    prints = {1: [1.0, 0.0, 0.0], 0: [0.0, 1.0, 0.0], 2: [0.0, 0.0, 1.0]}
    names, _ = speaker_names(turns, prints, [1.0, 0.0, 0.0])
    assert names == {1: "Doctor", 0: "Speaker 2", 2: "Speaker 3"}     # patient or companion: AI decides


def test_cosine():
    assert round(cosine([1, 0], [1, 0]), 3) == 1.0 and cosine([1, 0], [0, 1]) == 0 and cosine([0, 0], [1, 1]) == 0


# ---------------- voiceprint enrolment ----------------
def test_voiceprint_enrol_is_encrypted_and_can_be_deleted(tmp_path, erp):
    c = make_scribe(tmp_path, erp, diarize="on")
    q = {"doctor": "Dr. Sana Malik"}
    assert c.get("/api/voiceprint", params=q).json()["enrolled"] is False
    r = c.post("/api/voiceprint", params=q, files={"audio": ("v.webm", b"voice", "audio/webm")})
    assert r.status_code == 200 and r.json()["enrolled"] is True
    raw = "\n".join(str(x) for x in sqlite3.connect(tmp_path / "scribe" / "scribe.db").execute("SELECT * FROM voiceprints"))
    assert "0.1" not in raw and "enc1:" in raw
    assert c.delete("/api/voiceprint", params=q).json()["enrolled"] is False
    acts = [x["action"] for x in c.get("/api/audit").json()]
    assert "voiceprint_enrol" in acts and "voiceprint_delete" in acts


def test_voiceprint_refused_when_separation_is_off(scribe):
    r = scribe.post("/api/voiceprint", params={"doctor": "Dr"}, files={"audio": ("v.webm", b"voice", "audio/webm")})
    assert r.status_code == 409


class Recorder:
    """Remembers the voiceprint the scribe passed in."""
    def __init__(self):
        self.seen = []

    def transcribe(self, path, doctor_print=None, diarize=True):
        from app.transcribe import FakeTranscriber, Transcript
        self.seen.append(doctor_print)
        return Transcript(FakeTranscriber.TEXT, 0.9, "ur", 10.0, {"method": "voice", "speakers": 2,
                                                                  "doctor_match": 0.8, "doctor_found": True})

    def voiceprint(self, path):
        return [0.5, 0.5]


def test_the_doctors_voiceprint_is_used_for_their_visits(tmp_path, erp):
    rec = Recorder()
    c = make_scribe(tmp_path, erp, transcriber=rec, diarize="on")
    c.post("/api/voiceprint", params={"doctor": "dr. sana  malik"}, files={"audio": ("v.webm", b"v", "audio/webm")})
    sid = start_visit(c).json()["id"]                     # doctor "Dr. Sana Malik": same person
    upload(c, sid)
    assert rec.seen == [[0.5, 0.5]]
    assert c.get(f"/api/sessions/{sid}").json()["speakers"]["doctor_found"] is True
