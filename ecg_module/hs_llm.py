"""
HealthSync - AI helper (large language model, LLM).

What it does
  1. Patient: explains the latest ECG result and heart rate in simple words, and answers short questions.
  2. Doctor: writes a short draft summary of a check (the doctor decides).

Safety rules (in the prompt and in the code)
  - It never gives a diagnosis, medicine names or doses. It only explains the screening result.
  - Danger words (chest pain, cannot breathe, fainting...) always get the emergency line first, from the code itself.
  - It only uses the facts we give it (result, chances, heart rate, profile). It must not invent numbers.

Which LLM
  The key goes in ecg_module/.streamlit/secrets.toml (never on GitHub):
      LLM_PROVIDER = "gemini"        # gemini, groq, openai or claude
      LLM_API_KEY  = "your key"
      LLM_MODEL    = ""              # optional, empty = the default below
  No key, no internet, or any error: a fixed offline helper answers instead, so the demo never breaks.
"""
import os
import re

import requests

import hs_report

LAST_ERROR = {"text": ""}     # why the last LLM call failed (shown small in the app, to help fix the key)

DEFAULT_MODEL = {"gemini": "gemini-2.5-flash", "groq": "llama-3.3-70b-versatile",
                 "openai": "gpt-4o-mini", "claude": "claude-haiku-4-5"}
PROVIDER_NAME = {"gemini": "Google Gemini", "groq": "Groq (Llama)", "openai": "OpenAI", "claude": "Anthropic Claude"}
GROUP_MEANING = {
    "Myocardial Infarction": "the pattern of a heart attack (part of the heart muscle not getting enough blood)",
    "Abnormal Heartbeat": "an unusual heart rhythm (the heart beating in an irregular way)",
    "History of MI": "signs that can stay after an old heart attack",
}
EMERGENCY = ("If you have chest pain, trouble breathing, or you faint, call 1122 or go to the nearest "
             "emergency department now.")
DANGER_WORDS = ["chest pain", "chest hurts", "pain in my chest", "can't breathe", "cannot breathe", "short of breath",
                "breathless", "faint", "fainted", "passed out", "unconscious", "collapse", "severe pain",
                "seene mein dard", "saans", "behosh"]

PATIENT_RULES = """You are the HealthSync AI helper, inside a heart screening app made by a student team in Pakistan.
The app reads a photo of a paper ECG with an AI model (answers: Normal, Abnormal, Not sure) and measures heart rate
from the webcam. A doctor reviews every result.
Rules you must always follow:
- You are not a doctor. Never say the person HAS a disease. Say "signs that may point to", "the AI found signs of".
- Never name medicines, doses or treatments. Never tell the person to stop or change a medicine.
- Use only the facts given below. Never invent numbers, results or dates.
- Abnormal or Not sure: always say a doctor should check it, and suggest taking the PDF report to the visit.
- If the person mentions chest pain, trouble breathing or fainting: first tell them to call 1122 or go to the
  emergency department now.
- Simple, warm, short: plain words a 12-year-old understands, at most 110 words, no lists unless asked, no markdown headings.
- If asked to explain in Urdu, answer in simple Urdu written in English letters (Roman Urdu).
- If the question is not about their heart results, say kindly that you can only help with their results here."""

DOCTOR_RULES = """You write a short draft summary for a doctor who reviews screening results in the HealthSync app.
The ECG result comes from an AI model reading a phone photo of a paper ECG (EfficientNet-B0, 5 models averaged;
answers Normal / Abnormal / Not sure, plus the most likely group). Heart rate comes from the webcam (rPPG, POS method)
with a trust score 0-100.
Rules: 3 to 4 short sentences, factual, use only the facts given, never invent values. Mention the AI result with its
chance, the likely group, the heart rate with its trust, and anything relevant from the profile. End with one
sentence of suggested next steps written as considerations (for example "consider a 12-lead ECG at the clinic"),
and say it is an AI draft for the doctor to confirm. No markdown."""


# ------------------------------------------------------------------ settings
def settings():
    """(provider, api_key, model) from Streamlit secrets or environment variables. Key '' = offline helper."""
    conf = {}
    try:
        import streamlit as st
        conf = {k: st.secrets[k] for k in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL") if k in st.secrets}
    except Exception:
        pass
    provider = str(conf.get("LLM_PROVIDER") or os.environ.get("LLM_PROVIDER") or "gemini").lower().strip()
    key = str(conf.get("LLM_API_KEY") or os.environ.get("LLM_API_KEY") or "").strip()
    model = str(conf.get("LLM_MODEL") or os.environ.get("LLM_MODEL") or "").strip() or DEFAULT_MODEL.get(provider, "")
    return provider, key, model


def helper_name():
    provider, key, _ = settings()
    return PROVIDER_NAME.get(provider, provider) if key else "offline helper"


def offline_reason():
    """Short reason when the offline helper answered although a key is set ('' when all is fine)."""
    return LAST_ERROR["text"] if settings()[1] else ""


# ------------------------------------------------------------------ facts given to the LLM
def facts(profile=None, check=None, hr=None):
    lines = []
    if profile:
        lines.append(f"Person: {profile.get('full_name')}, age {profile.get('age') or 'unknown'}, {profile.get('sex') or ''}.")
        if profile.get("notes"):
            lines.append(f"Profile note: {profile['notes']}")
    if check:
        p = check.get("p_abnormal")
        lines.append(f"Latest ECG photo check ({check.get('created')}): AI result {check.get('result')}"
                     + (f", chance of abnormal {p:.0%}" if p is not None else "") + ".")
        if check.get("result") == "ABNORMAL" and check.get("likely_group"):
            lines.append(f"Most likely group: {check['likely_group']}.")
        groups = check.get("groups") or {}
        if groups:
            lines.append("Group chances: " + ", ".join(f"{k} {v:.0%}" for k, v in groups.items()) + ".")
        if check.get("review_decision"):
            lines.append(f"Doctor's review: {check['review_decision']}. Note: {check.get('review_note') or 'none'}.")
        else:
            lines.append("Not reviewed by a doctor yet.")
    else:
        lines.append("No ECG photo check yet.")
    if hr:
        lines.append(f"Latest webcam heart rate ({hr.get('created')}): {hr.get('bpm')} beats per minute, "
                     f"trust {hr.get('trust')}/100 ({hr.get('label')}), {hr.get('band') or ''}.")
    else:
        lines.append("No reliable webcam heart rate yet.")
    return "\n".join(lines)


# ------------------------------------------------------------------ calling the LLM
def _call(system, messages, max_tokens=350):
    """messages = [{"role": "user"|"assistant", "content": text}]. Returns text, or raises on any problem."""
    try:
        text = _call_raw(system, messages, max_tokens)
        LAST_ERROR["text"] = ""
        return text
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        LAST_ERROR["text"] = {400: "the key or request was not accepted (400)", 401: "the key was not accepted (401)",
                              403: "the key has no access (403)", 404: "model name not found (404)",
                              429: "too many requests or free limit reached (429)"}.get(code, f"server error {code}")
        raise
    except Exception as e:
        LAST_ERROR["text"] = "no API key" if str(e) == "no API key" else f"no connection ({type(e).__name__})"
        raise


def _call_raw(system, messages, max_tokens):
    provider, key, model = settings()
    if not key:
        raise RuntimeError("no API key")
    if provider == "gemini":
        return _gemini(system, messages, max_tokens, key, model)
    if provider in ("groq", "openai"):
        base = "https://api.groq.com/openai/v1" if provider == "groq" else "https://api.openai.com/v1"
        body = {"model": model, "temperature": 0.3, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}] + messages}
        r = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=30)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    if provider == "claude":
        body = {"model": model, "system": system, "max_tokens": max_tokens, "temperature": 0.3, "messages": messages}
        r = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=30,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        return r.json()["content"][0]["text"].strip()
    raise RuntimeError(f"unknown LLM_PROVIDER {provider}")


GEMINI_MODELS = ["gemini-2.5-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite",
                 "gemini-3.7-flash", "gemini-2.5-flash-lite"]
GEMINI_URLS = ["https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",       # Google AI Studio keys
               "https://aiplatform.googleapis.com/v1/publishers/google/models/{m}:generateContent"]  # Vertex AI express keys (AQ.)
GEMINI_WORKING = {}            # the first (url, model) that worked, remembered while the app runs


def _gemini(system, messages, max_tokens, key, model):
    """Tries the chosen model first, then other current Gemini models, on both Google addresses, and remembers
    the first one that works. Model names change over time, so this saves trying names by hand."""
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                         for m in messages],
            # newer Gemini models "think" before they answer, and the thinking counts towards this limit, so the
            # limit is set high (the prompt itself keeps the answer short); a low limit cut answers off mid-sentence
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": max(4096, max_tokens)}}
    models = [model] + [m for m in GEMINI_MODELS if m != model]
    urls = GEMINI_URLS[::-1] if key.startswith("AQ.") else GEMINI_URLS
    tries = [GEMINI_WORKING[key]] if key in GEMINI_WORKING else [(u, m) for u in urls for m in models]
    last = None
    for url, m in tries:
        try:
            r = requests.post(url.format(m=m), params={"key": key}, json=body, timeout=30)
        except requests.RequestException as e:
            last = e
            break                                   # no internet: trying more names will not help
        if r.status_code == 200:
            GEMINI_WORKING[key] = (url, m)
            cand = r.json()["candidates"][0]
            text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought")).strip()
            if not text:
                raise RuntimeError("empty answer")
            if cand.get("finishReason") == "MAX_TOKENS":             # still cut off: end at the last full sentence
                text = text[: max(text.rfind(". "), text.rfind(".\n")) + 1] or text
            return text
        last = requests.HTTPError(response=r)
        if r.status_code == 429:                    # limit reached: stop, the next call can try again
            break
    GEMINI_WORKING.pop(key, None)
    raise last if last else RuntimeError("no Gemini model worked")


def _clean(text):
    text = re.sub(r"^#+\s*", "", text, flags=re.M)              # no markdown headings
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text).strip()


def has_danger(text):
    t = (text or "").lower()
    return any(w in t for w in DANGER_WORDS)


# ------------------------------------------------------------------ offline helper (no key, no internet, errors)
def offline_explain(check, hr):
    parts = []
    if check:
        result, p = check.get("result"), check.get("p_abnormal")
        if result == "ABNORMAL":
            group = GROUP_MEANING.get(check.get("likely_group"), "a possible heart problem")
            parts.append(f"Your ECG photo shows signs that may point to a heart problem. The AI's best guess is {group}.")
        elif result == "NOT SURE":
            parts.append("The AI was not sure about your ECG photo, so a doctor needs to look at it.")
        elif result == "NORMAL":
            parts.append(f"The AI found no clear sign of a problem in your ECG photo"
                         + (f" ({1 - p:.0%} chance of normal)." if p is not None else "."))
        parts.append(hs_report.next_step_text(check))
    else:
        parts.append("You have no ECG check yet. Start one with a clear photo of your paper ECG.")
    if hr:
        parts.append(f"Your heart rate from the webcam was {hr['bpm']} beats per minute. {hs_report.hr_next_text(hr)}")
    parts.append("This is a screening result, not a diagnosis.")
    if check and hs_report.needs_emergency_note(check):
        parts.append(EMERGENCY)
    return " ".join(parts)


def offline_answer(question, check, hr):
    q = (question or "").lower()
    if "urdu" in q:
        if check and check.get("result") == "ABNORMAL":
            return ("Aap ki ECG photo mein dil ki kisi takleef ke nishaan mil sakte hain. Yeh pakki tashkhees nahi hai. "
                    "Is hafte dil ke doctor (cardiologist) ko zaroor dikhayein aur apni PDF report saath le jayein. "
                    "Agar seene mein dard ho, saans lene mein mushkil ho ya behoshi ho, to foran 1122 par call karein.")
        return ("Aap ki ECG photo mein AI ko koi wazeh masla nazar nahi aaya. Yeh pakki tashkhees nahi hai. "
                "Agar tabiyat kharab lage to doctor ko zaroor dikhayein.")
    if "serious" in q or "dangerous" in q or "worry" in q:
        if check and check.get("result") in ("ABNORMAL", "NOT SURE"):
            return ("It needs attention, but it is not a diagnosis. The AI found signs that a doctor should check. "
                    "Please book a visit with a heart doctor soon and take your PDF report. " + EMERGENCY)
        return "The AI found no clear sign of a problem. If you feel unwell, still see a doctor."
    if "today" in q or "should i do" in q or "next" in q:
        return (hs_report.next_step_text(check) if check else "Start with an ECG photo check.") + (
            " Rest, avoid heavy exercise until a doctor has seen your result, and keep your report ready."
            if check and check.get("result") == "ABNORMAL" else "")
    return ("I can explain your ECG result and heart rate here. For anything else, please ask your doctor. "
            "Try: \"Is this serious?\" or \"What should I do today?\".")


# ------------------------------------------------------------------ what the app calls
def explain(profile, check, hr):
    """Returns (text, source). source = helper name, or 'offline helper'."""
    try:
        text = _call(PATIENT_RULES + "\n\nFacts:\n" + facts(profile, check, hr),
                     [{"role": "user", "content": "Explain my latest results to me in simple words, and tell me what to do next."}])
        text = _clean(text)
        if check and hs_report.needs_emergency_note(check) and "1122" not in text:
            text += " " + EMERGENCY
        return text, helper_name()
    except Exception:
        return offline_explain(check, hr), "offline helper"


def answer(profile, check, hr, history, question):
    """history = earlier [{"role", "content"}] of this chat. Danger words always get the emergency line first."""
    lead = (EMERGENCY + " ") if has_danger(question) else ""
    try:
        msgs = [m for m in history if m["role"] in ("user", "assistant")][-8:] + [{"role": "user", "content": question}]
        text = _clean(_call(PATIENT_RULES + "\n\nFacts:\n" + facts(profile, check, hr), msgs))
        return (lead + text) if lead and "1122" not in text else text, helper_name()
    except Exception:
        return lead + offline_answer(question, check, hr), "offline helper"


def doctor_summary(check, hr):
    profile = {"full_name": check.get("patient_name"), "age": check.get("age"), "sex": check.get("sex"),
               "notes": check.get("patient_notes")}
    try:
        return _clean(_call(DOCTOR_RULES + "\n\nFacts:\n" + facts(profile, check, hr),
                            [{"role": "user", "content": "Write the draft summary."}], max_tokens=300)), helper_name()
    except Exception:
        p = check.get("p_abnormal")
        text = (f"{profile['full_name']}, {profile['age'] or '?'} {profile['sex'] or ''}. "
                + (f"Profile: {profile['notes']}. " if profile.get("notes") else "")
                + f"ECG photo: {check['result'].title()}" + (f" ({p:.0%} chance of abnormal)" if p is not None else "")
                + (f", most likely {check['likely_group']}" if check.get("likely_group") and check["result"] == "ABNORMAL" else "")
                + ". "
                + (f"Webcam heart rate {hr['bpm']} BPM (trust {hr['trust']}/100, {hr['label']}). " if hr else "No webcam heart rate. ")
                + ("Consider a 12-lead ECG at the clinic and clinical review. " if check["result"] != "NORMAL" else
                   "No urgent action suggested by the screening. ")
                + "Draft made without the LLM, for the doctor to confirm.")
        return text, "offline helper"
