"""Words the speech model reliably mishears are corrected after transcription, whole words only."""
from app.spelling import fix


def test_fever_spelt_right():
    assert fix("چار دن سے مجھے بکھار ہوا ہوا ہے") == "چار دن سے مجھے بخار ہوا ہوا ہے"


def test_medicine_in_urdu_script_becomes_the_english_name():
    assert fix("روز کی دو پینڈول کھاتا ہوں") == "روز کی دو Panadol کھاتا ہوں"
    assert fix("دو پینڈولز کھا رہے ہیں") == "دو Panadol کھا رہے ہیں"


def test_only_whole_words_change():
    assert fix("بکھاری") == "بکھاری"                 # part of a longer word: left alone
    assert fix("Speaker 1: ٹھیک ہے") == "Speaker 1: ٹھیک ہے"


def test_hospital_list_is_added(tmp_path):
    f = tmp_path / "spell.txt"
    f.write_text("# ours\nزنٹیک = Zantac\n", encoding="utf-8")
    assert fix("زنٹیک لیں", str(f)) == "Zantac لیں"
