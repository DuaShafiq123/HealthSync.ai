"""
HealthSync ECG module: PDF report of one ECG check (fpdf2, English only).
"""
import os
from datetime import datetime

from fpdf import FPDF
from PIL import Image

TEAL = (15, 82, 87)
TEAL_LIGHT = (227, 250, 248)
RESULT_COLOURS = {"NORMAL": (22, 130, 70), "ABNORMAL": (200, 50, 55), "NOT SURE": (190, 120, 20), "RETAKE": (110, 110, 110)}


EMERGENCY_TEXT = ("If you have chest pain, trouble breathing, or you faint, "
                  "go to the nearest emergency department now.")


def next_step_text(check):
    """What the patient should do next, from the AI result and the doctor's review (shown in the app and the PDF)."""
    result, decision = check.get("result"), check.get("review_decision")
    if not decision:
        return {"ABNORMAL": "A doctor will review this result. Please also book a visit with a doctor soon "
                            "and take this report with you.",
                "NOT SURE": "A doctor will review this result. The AI was not sure, so please show this ECG to a doctor.",
                }.get(result, "A doctor will review this result. No urgent action is needed from this result.")
    if decision == "Agree with AI":
        return {"ABNORMAL": "Your doctor agrees there are signs of a heart problem. Please book a visit with a "
                            "heart doctor (cardiologist) soon and take this report with you.",
                "NOT SURE": "Your doctor agrees this ECG needs a closer look. Please book a visit with a doctor.",
                }.get(result, "Your doctor agrees your ECG looks normal. No action is needed now. "
                              "See a doctor if you feel unwell.")
    return {"Disagree - looks normal": "Your doctor checked your ECG and it looks normal. No action is needed now. "
                                       "See a doctor if you feel unwell.",
            "Disagree - looks abnormal": "Your doctor found signs of a heart problem. Please book a visit with a "
                                         "heart doctor (cardiologist) soon and take this report with you.",
            "Repeat the ECG": "Your doctor asks for a new ECG. Please get a new ECG done at a clinic and upload "
                              "a clear photo of it.",
            "Refer to cardiologist": "Please book an appointment with a heart doctor (cardiologist) and take this "
                                     "report with you.",
            }.get(decision, "Please follow your doctor's advice.")


def needs_emergency_note(check):
    """The emergency line is shown for abnormal results, unless the doctor has said the ECG looks normal."""
    decision = check.get("review_decision")
    if decision in ("Disagree - looks abnormal", "Refer to cardiologist"):
        return True
    return check.get("result") == "ABNORMAL" and decision != "Disagree - looks normal"


def hr_next_text(hr):
    """What to do after a webcam heart-rate check (shown in the app and the PDF)."""
    if not hr or hr.get("verdict") != "Reliable" or hr.get("bpm") is None:
        return ("The reading was not reliable. Sit still in good light, face the camera, and try again.")
    band = hr.get("band") or ""
    if band.startswith("Above"):
        return ("Your heart rate was above the usual resting range. Rest quietly for 5 minutes and check again. "
                "If it stays high, or you feel unwell, see a doctor.")
    if band.startswith("Below"):
        return ("Your heart rate was below the usual resting range. This can be normal for fit people. "
                "If you feel dizzy, weak or faint, see a doctor.")
    return "Your heart rate was within the usual resting range (60-100 beats per minute)."


def _safe(text):
    """The built-in PDF fonts only know Latin-1 characters."""
    return str(text if text is not None else "-").encode("latin-1", "replace").decode("latin-1")


def check_report_pdf(check, model_name, hr=None):
    """hr = the patient's latest reliable webcam heart-rate check (hs_store.latest_hr), or None."""
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # header band
    pdf.set_fill_color(*TEAL)
    pdf.rect(0, 0, 210, 30, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_xy(12, 8)
    pdf.cell(0, 8, "HealthSync - ECG photo check report")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(12, 18)
    pdf.cell(0, 6, _safe(f"Report made {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Check #{check['id']}"))

    # patient block
    pdf.set_text_color(0, 0, 0)
    pdf.set_xy(12, 38)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "Patient")
    pdf.ln(7)
    pdf.set_font("Helvetica", "", 11)
    age = check.get("age")
    pdf.set_x(12)
    pdf.cell(0, 6, _safe(f"Name: {check['patient_name']}    Age: {age if age else '-'}    Sex: {check.get('sex') or '-'}"))
    pdf.ln(6)
    pdf.set_x(12)
    pdf.cell(0, 6, _safe(f"ECG photo checked on: {check['created']}    Photos used: {check.get('n_photos') or 1}"))
    pdf.ln(10)

    # result block
    colour = RESULT_COLOURS.get(check["result"], (60, 60, 60))
    pdf.set_fill_color(*colour)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_x(12)
    pdf.cell(186, 12, _safe(f"  AI result: {check['result']}"), fill=True)
    pdf.ln(14)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 11)
    if check.get("p_abnormal") is not None:
        pdf.set_x(12)
        pdf.cell(0, 6, _safe(f"Chance of abnormal: {check['p_abnormal']:.0%}"))
        pdf.ln(6)
    if check.get("likely_group"):
        pdf.set_x(12)
        pdf.cell(0, 6, _safe(f"Most likely group: {check['likely_group']}"))
        pdf.ln(6)
    if check.get("message"):
        pdf.set_x(12)
        pdf.multi_cell(186, 6, _safe(check["message"]))
    pdf.ln(2)

    # group chances
    groups = check.get("groups") or {}
    if groups:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_x(12)
        pdf.cell(0, 7, "Chance of each group")
        pdf.ln(8)
        pdf.set_font("Helvetica", "", 10)
        for name, value in groups.items():
            y = pdf.get_y()
            pdf.set_xy(12, y)
            pdf.cell(55, 6, _safe(name))
            pdf.set_fill_color(*TEAL_LIGHT)
            pdf.rect(68, y + 1, 110, 4, style="F")
            pdf.set_fill_color(*TEAL)
            pdf.rect(68, y + 1, 110 * max(0.0, min(1.0, value)), 4, style="F")
            pdf.set_xy(181, y)
            pdf.cell(0, 6, f"{value:.0%}")
            pdf.ln(7)
        pdf.ln(2)

    # heart rate from the webcam (hr_module), if the patient has done one
    if hr:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_x(12)
        pdf.cell(0, 7, "Heart rate (webcam check)")
        pdf.ln(8)
        pdf.set_font("Helvetica", "", 11)
        pdf.set_x(12)
        pdf.cell(0, 6, _safe(f"{hr.get('bpm')} beats per minute  |  trust {hr.get('trust')}/100 ({hr.get('label')})"
                             f"  |  measured {hr.get('created')}"))
        pdf.ln(6)
        pdf.set_x(12)
        pdf.multi_cell(186, 6, _safe(f"{hr.get('band') or ''}. {hr_next_text(hr)}"))
        pdf.ln(2)

    # pictures
    y = pdf.get_y()
    if y > 200:
        pdf.add_page()
        y = 15
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_xy(12, y)
    pdf.cell(0, 7, "Photo and the part the AI read")
    y += 9
    box_w, box_h = 90, 62  # each picture fits inside this box, so it never covers the text below
    for i, key in enumerate(["photo_path", "crop_path"]):
        path = check.get(key)
        if path and os.path.exists(path):
            with Image.open(path) as im:
                w, h = im.size
            scale = min(box_w / w, box_h / h)
            pdf.image(path, x=12 + i * 96, y=y, w=w * scale, h=h * scale)
    pdf.set_y(y + box_h + 4)

    # doctor review
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_x(12)
    pdf.cell(0, 7, "Doctor review")
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_x(12)
    if check.get("review_decision"):
        pdf.multi_cell(186, 6, _safe(f"{check['review_decision']} - {check.get('doctor_name') or ''} "
                                     f"({check.get('review_time') or ''})\n{check.get('review_note') or ''}"))
    else:
        pdf.cell(0, 6, "Not reviewed by a doctor yet.")
        pdf.ln(6)

    # what to do next
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_x(12)
    pdf.cell(0, 7, "What to do next")
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_x(12)
    pdf.multi_cell(180, 6, _safe(next_step_text(check)), align="L")
    if needs_emergency_note(check):
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(200, 50, 55)
        pdf.set_x(12)
        pdf.multi_cell(180, 6, _safe(EMERGENCY_TEXT), align="L")
        pdf.set_text_color(0, 0, 0)

    # footer note
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.set_x(12)
    pdf.multi_cell(180, 5, _safe(
        "HealthSync is a student project (FAST NUCES Karachi, CS-FYP-1074). This report is a screening aid "
        "made by an AI from a photo of a paper ECG. It is NOT a diagnosis. Always show the ECG to a doctor."))
    return bytes(pdf.output())
