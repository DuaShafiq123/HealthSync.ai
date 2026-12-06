from app.models import ConsultNote, Diagnosis, FollowUp, Medication, Symptom
from app.tidy import tidy


def test_certainty_words_are_not_diagnoses():
    n = tidy(ConsultNote(assessment=[Diagnosis(name="confirmed", certainty="confirmed", icd10="R55.9"),
                                     Diagnosis(name="ruled_out", certainty="ruled_out"),
                                     Diagnosis(name="viral fever", certainty="suspected")]))
    assert [d.name for d in n.assessment] == ["viral fever"]


def test_placeholders_become_empty():
    n = tidy(ConsultNote(examination="Not specified", advice=["N/A", "Drink water"],
                         medications=[Medication(name="Panadol", dose="not mentioned", frequency="twice daily")],
                         follow_up=FollowUp(needed=True, reason="none")))
    assert n.examination == "" and n.advice == ["Drink water"]
    assert n.medications[0].dose is None and n.medications[0].frequency == "twice daily"
    assert n.follow_up.needed and n.follow_up.reason is None


def test_urdu_in_english_fields_is_flagged_not_changed():
    n = tidy(ConsultNote(chief_complaint="پیاس بہت لگتی ہے", patient_summary_urdu="آپ کو شوگر ہے",
                         symptoms=[Symptom(name="thirst")]))
    assert n.chief_complaint == "پیاس بہت لگتی ہے"
    assert len(n.uncertain) == 1 and "chief complaint" in n.uncertain[0]
    assert "symptoms" not in n.uncertain[0]          # the Urdu summary is meant to be Urdu


def test_duplicate_medicines():
    same = Medication(name="Metformin", dose="500 mg")
    n = tidy(ConsultNote(medications=[same, same.model_copy()]))
    assert len(n.medications) == 1 and not n.uncertain
    n = tidy(ConsultNote(medications=[Medication(name="Metformin", dose="500 mg"),
                                      Medication(name="Metformin", dose="1000 mg")]))
    assert len(n.medications) == 2 and "more than once" in n.uncertain[0]


def test_running_twice_adds_no_duplicate_flags():
    n = ConsultNote(history="پرانی شوگر")
    tidy(tidy(n))
    assert len(n.uncertain) == 1


def test_schema_not_said_values_and_underscores():
    n = tidy(ConsultNote(symptoms=[Symptom(name="body_ache", present=False, duration="-1")],
                         assessment=[Diagnosis(name="viral_fever")]))
    assert n.symptoms[0].name == "body ache" and n.symptoms[0].duration is None
    assert n.assessment[0].name == "viral fever"


def test_medicine_course_mistaken_for_follow_up_is_flagged():
    n = tidy(ConsultNote(medications=[Medication(name="Cetirizine", dose="10 mg", duration="5 days")],
                         follow_up=FollowUp(needed=True, in_days=5)))
    assert n.follow_up.in_days == 5 and "come back" in n.uncertain[0]
    n = tidy(ConsultNote(medications=[Medication(name="Cetirizine", duration="5 days")],
                         follow_up=FollowUp(needed=True, in_days=14)))
    assert not n.uncertain
