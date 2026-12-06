"""Medicine names the speech model or the AI may have got wrong are flagged for the doctor, never
changed by the scribe itself."""
import pytest

from app.medicines import PREFIX, check, suggest
from app.models import Medication
from app.note import FakeNoteWriter
from conftest import make_scribe, start_visit, upload


@pytest.mark.parametrize("name", ["Paracetamol", "Ferrous sulphate 200 mg", "Tab. Panadol Extra", "Augmentin 625",
                                  "Co-amoxiclav", "Metformin 1000mg", "Paracetamol + caffeine", "ORS sachet",
                                  "Insulin glargine 10 units", "Brufen syrup", "Amoxycillin", "Vitamin D3 drops"])
def test_known_names_pass(name):
    assert check([name]) == []


def test_misheard_name_gets_the_closest_known_name():
    [line] = check(["Ferus Sulfate"])
    assert line.startswith(PREFIX) and "Did you mean Ferrous sulphate?" in line
    assert suggest("Peracetamol syrup") == "Paracetamol"


def test_unknown_name_without_a_close_match_is_still_flagged():
    [line] = check(["Xyzolimab"])
    assert "not in the medicine list" in line and "Did you mean" not in line


def test_a_test_filed_under_medicines_is_pointed_out():
    [line] = check(["CBC test"])
    assert "looks like a test" in line


def test_hospital_formulary_is_added(tmp_path):
    f = tmp_path / "formulary.txt"
    f.write_text("# our list\nZyxomed = Paracetamol\n")
    assert check(["Zyxomed"], str(f)) == [] and check(["Zyxomed"]) != []


class MisheardWriter(FakeNoteWriter):
    def write(self, transcript, context):
        note = super().write(transcript, context)
        note.medications = [Medication(name="Ferus Sulfate", dose="200 mg")]
        note.uncertain = ["BP reading unclear"]
        return note


def test_draft_note_flags_the_name_and_a_save_rechecks_it(tmp_path, erp):
    c = make_scribe(tmp_path, erp, note_writer=MisheardWriter())
    sid = start_visit(c).json()["id"]
    upload(c, sid)
    note = c.get(f"/api/sessions/{sid}").json()["note"]
    assert note["medications"][0]["name"] == "Ferus Sulfate"              # never changed by the scribe
    assert any("Did you mean Ferrous sulphate" in u for u in note["uncertain"])
    assert "BP reading unclear" in note["uncertain"]
    note["medications"][0]["name"] = "Ferrous sulphate"                   # the doctor fixes it
    saved = c.put(f"/api/sessions/{sid}/note", json=note).json()["note"]
    assert saved["uncertain"] == ["BP reading unclear"]                   # flag gone, other items kept
