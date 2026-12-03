"""After-visit questionnaire: the AI asks, the doctor answers (typed or spoken), the AI updates the note.
Also the switchable note writer: Claude, a local open model, or the fake one."""
import json
import os
from types import SimpleNamespace

import httpx
import pytest

from app.config import Settings
from app.models import ConsultNote, ConsultNoteOut, Medication, Question
from app.note import (REVISE_PROMPT, ClaudeNoteWriter, FakeNoteWriter, LocalNoteWriter, NoteError,
                      make_note_writer)
from conftest import make_scribe, start_visit, upload


def visit_in_review(client):
    sid = start_visit(client).json()["id"]
    upload(client, sid)
    s = client.get(f"/api/sessions/{sid}").json()
    assert s["status"] == "review"
    return sid, s


# ---------------- the flow through the API ----------------
def test_draft_comes_with_questions(scribe):
    _, s = visit_in_review(scribe)
    qs = s["note"]["questions"]
    assert [q["id"] for q in qs] == ["q1", "q2", "q3"]
    assert all(q["answer"] is None for q in qs)
    assert qs[1]["answer_type"] == "choice" and "After meals" in qs[1]["options"]


def test_answers_are_saved_and_unknown_ids_refused(scribe):
    sid, _ = visit_in_review(scribe)
    r = scribe.put(f"/api/sessions/{sid}/answers", json={"answers": {"q9": "x"}})
    assert r.status_code == 400 and "q9" in r.json()["detail"]
    r = scribe.put(f"/api/sessions/{sid}/answers", json={"answers": {"q1": "  Penicillin ", "q3": "   "}})
    assert r.status_code == 200
    qs = {q["id"]: q["answer"] for q in r.json()["note"]["questions"]}
    assert qs == {"q1": "Penicillin", "q2": None, "q3": None}


def test_revise_puts_answers_into_the_note_and_keeps_the_rest(scribe, erp):
    sid, before = visit_in_review(scribe)
    assert scribe.post(f"/api/sessions/{sid}/revise").status_code == 400   # nothing answered yet
    scribe.put(f"/api/sessions/{sid}/answers", json={"answers": {"q1": "Penicillin", "q2": "After meals", "q3": "yes"}})
    r = scribe.post(f"/api/sessions/{sid}/revise")
    assert r.status_code == 200, r.text
    n = r.json()["note"]
    assert "Allergies: Penicillin." in n["history"]
    assert n["medications"][0]["instructions"] == "After meals"
    assert n["tests_ordered"] == ["CBC (urgent)"]
    assert n["dialogue"] == before["note"]["dialogue"]                     # transcript turns kept
    assert [q["answer"] for q in n["questions"]] == ["Penicillin", "After meals", "yes"]
    # the approved note carries the answers to the hospital system
    s = scribe.post(f"/api/sessions/{sid}/approve").json()
    assert s["status"] == "sent", s["error"]
    comp = erp.get("/fhir/Composition").json()["entry"][0]["resource"]
    assert "Penicillin" in comp["text"]["div"]


def test_revise_after_approval_is_refused(scribe):
    sid, _ = visit_in_review(scribe)
    scribe.put(f"/api/sessions/{sid}/answers", json={"answers": {"q1": "None"}})
    assert scribe.post(f"/api/sessions/{sid}/approve").json()["status"] == "sent"
    assert scribe.post(f"/api/sessions/{sid}/revise").status_code == 409
    assert scribe.put(f"/api/sessions/{sid}/answers", json={"answers": {"q1": "x"}}).status_code == 409


class BrokenReviser(FakeNoteWriter):
    def revise(self, transcript, note, context):
        raise NoteError("Claude API rate limit reached, try again in a minute")


def test_failed_revise_leaves_the_note_untouched(tmp_path, erp):
    client = make_scribe(tmp_path, erp, note_writer=BrokenReviser())
    sid, _ = visit_in_review(client)
    before = client.put(f"/api/sessions/{sid}/answers", json={"answers": {"q1": "None"}}).json()["note"]
    r = client.post(f"/api/sessions/{sid}/revise")
    assert r.status_code == 502 and "rate limit" in r.json()["detail"]
    s = client.get(f"/api/sessions/{sid}").json()
    assert s["note"] == before and s["status"] == "review"


def test_dictated_answer_is_transcribed_and_the_clip_deleted(scribe, tmp_path):
    sid, _ = visit_in_review(scribe)
    r = scribe.post(f"/api/sessions/{sid}/dictate", files={"audio": ("a.webm", b"spoken", "audio/webm")})
    assert r.status_code == 200 and "chakkar" in r.json()["text"]
    assert os.listdir(tmp_path / "scribe" / "audio") == []
    bad = scribe.post(f"/api/sessions/{sid}/dictate", files={"audio": ("a.exe", b"x", "application/x-msdownload")})
    assert bad.status_code == 415
    empty = scribe.post(f"/api/sessions/{sid}/dictate", files={"audio": ("a.webm", b"", "audio/webm")})
    assert empty.status_code == 400


def test_dictation_only_while_in_review(scribe):
    sid = start_visit(scribe).json()["id"]
    r = scribe.post(f"/api/sessions/{sid}/dictate", files={"audio": ("a.webm", b"spoken", "audio/webm")})
    assert r.status_code == 409


# ---------------- the AI's output shape ----------------
def out(**kw):
    base = dict(chief_complaint="Fever", history="", symptoms=[], examination="", assessment=[], medications=[],
                tests_ordered=[], advice=[], follow_up={"needed": False, "in_days": -1, "reason": ""}, red_flags=[],
                patient_summary_urdu="", uncertain=[], dialogue=[])
    return ConsultNoteOut(**(base | kw))


def test_questions_are_cleaned_numbered_and_capped():
    qs = [{"question": " ", "why": "", "answer_type": "text", "options": []},
          {"question": "Dose?", "why": "meds", "answer_type": "choice", "options": ["250 mg", " ", "500 mg"]},
          {"question": "Allergies?", "why": "history", "answer_type": "text", "options": ["stray"]}]
    qs += [{"question": f"Q{i}?", "why": "", "answer_type": "yes_no", "options": []} for i in range(12)]
    n = out(questions=qs).to_note()
    assert len(n.questions) == 10
    assert [q.id for q in n.questions[:3]] == ["q1", "q2", "q3"]
    assert n.questions[0].options == ["250 mg", "500 mg"]
    assert n.questions[1].options == []                                    # options only for "choice"


# ---------------- local open model (OpenAI-compatible server) ----------------
def local_writer(handler):
    s = Settings(note_writer="local", local_llm_url="http://llm:8000/v1/", local_llm_model="Qwen/Qwen3-32B",
                 local_llm_key="secret")
    return LocalNoteWriter(s, http=httpx.Client(transport=httpx.MockTransport(handler)))


def chat(content, finish="stop"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": finish}]})


def test_local_writer_request_shape_and_fenced_json():
    seen = {}

    def handler(req):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers.get("authorization"), json.loads(req.content)
        return chat("```json\n" + out(questions=[{"question": "Dose?", "why": "", "answer_type": "number",
                                                   "options": []}]).model_dump_json() + "\n```")

    n = local_writer(handler).write("Patient: bukhar hai", "department: OPD")
    assert n.chief_complaint == "Fever" and n.questions[0].question == "Dose?"
    b = seen["body"]
    assert seen["url"] == "http://llm:8000/v1/chat/completions" and seen["auth"] == "Bearer secret"
    assert b["model"] == "Qwen/Qwen3-32B" and b["temperature"] == 0
    assert b["response_format"]["json_schema"]["name"] == "consult_note"
    assert "chief_complaint" in json.dumps(b["response_format"]["json_schema"]["schema"])
    assert "<transcript>\nPatient: bukhar hai\n</transcript>" in b["messages"][1]["content"]


@pytest.mark.parametrize("response, msg", [
    (httpx.Response(500, text="CUDA out of memory"), "error 500"),
    (chat("{}", finish="length"), "too long"),
    (chat("not json at all"), "wrong format"),
    (httpx.Response(200, json={"oops": 1}), "unexpected shape"),
])
def test_local_writer_errors_are_clear(response, msg):
    with pytest.raises(NoteError, match=msg):
        local_writer(lambda req: response).write("x", "y")


def test_local_writer_unreachable():
    def handler(req):
        raise httpx.ConnectError("refused")
    with pytest.raises(NoteError, match="Could not reach the local AI server at http://llm:8000/v1"):
        local_writer(handler).write("x", "y")


def test_factory_picks_the_backend():
    assert isinstance(make_note_writer(Settings(note_writer="local")), LocalNoteWriter)
    assert isinstance(make_note_writer(Settings(note_writer="fake")), FakeNoteWriter)
    with pytest.raises(ValueError, match="'claude', 'local' or 'fake'"):
        make_note_writer(Settings(note_writer="gpt"))


# ---------------- Claude revise ----------------
def test_claude_revise_sends_note_and_answers_and_keeps_working_material():
    calls = []

    class Msgs:
        def parse(self, **kw):
            calls.append(kw)
            return SimpleNamespace(stop_reason="end_turn", parsed_output=out(history="Allergies: none."))

    w = ClaudeNoteWriter(Settings(), client=SimpleNamespace(beta=SimpleNamespace(messages=Msgs())))
    note = ConsultNote(chief_complaint="Fever", medications=[Medication(name="Panadol")],
                       dialogue=[{"speaker": "patient", "text": "bukhar hai"}],
                       questions=[Question(id="q1", question="Any allergies?", answer="None"),
                                  Question(id="q2", question="Panadol dose?")])
    new = w.revise("Patient: bukhar hai", note, "department: OPD")
    k = calls[0]
    assert k["system"] == REVISE_PROMPT
    msg = k["messages"][0]["content"]
    assert "Q: Any allergies?\n  A: None" in msg and "Panadol dose?" not in msg   # only answered questions
    assert '"in_days": -1' in msg and '"dialogue"' not in msg
    assert new.history == "Allergies: none."
    assert new.dialogue == note.dialogue and new.questions == note.questions
