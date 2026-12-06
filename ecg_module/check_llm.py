"""
HealthSync - test the AI helper key (Gemini) without starting the app.

Run from the ecg_module folder (with .venv-ecg active):
    python check_llm.py

It reads .streamlit/secrets.toml (the same file the app uses), sends one tiny question to Google on every
address and model the app would try, and prints Google's answer or its error message. The key itself is never
printed, only its first 4 characters and its length.
"""
import os
import sys
import tomllib

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hs_llm import DEFAULT_MODEL, GEMINI_MODELS, GEMINI_URLS   # same names and addresses as the app

SECRETS = os.path.join(HERE, ".streamlit", "secrets.toml")


def main():
    print("Folder you started from:", os.getcwd())
    if os.path.abspath(os.getcwd()) != HERE:
        print("  WARNING: the app reads .streamlit/secrets.toml from the folder it is STARTED from.")
        print("  Start the app from:", HERE, "(HealthSync.bat does this)")
    if not os.path.exists(SECRETS):
        print("No secrets file at", SECRETS)
        return
    conf = tomllib.load(open(SECRETS, "rb"))
    provider = str(conf.get("LLM_PROVIDER", "gemini")).lower().strip()
    key = str(conf.get("LLM_API_KEY", "")).strip()
    model = str(conf.get("LLM_MODEL", "")).strip() or DEFAULT_MODEL.get(provider, "")
    print(f"Provider: {provider} | key: {key[:4]}... ({len(key)} characters) | model: {model}")
    if provider != "gemini":
        print("This test only checks Gemini keys.")
        return
    if not key:
        print("The key is empty.")
        return
    try:
        requests.get("https://www.google.com", timeout=10)
    except requests.RequestException as e:
        print("No internet connection:", type(e).__name__)
        return

    body = {"contents": [{"role": "user", "parts": [{"text": "Reply with the single word OK."}]}],
            "generationConfig": {"maxOutputTokens": 4096}}
    urls = GEMINI_URLS[::-1] if key.startswith("AQ.") else GEMINI_URLS
    models = [model] + [m for m in GEMINI_MODELS if m != model]
    for url in urls:
        place = "Vertex AI (aiplatform)" if "aiplatform" in url else "Google AI Studio"
        print(f"\n--- {place} ---")
        for m in models:
            try:
                r = requests.post(url.format(m=m), params={"key": key}, json=body, timeout=30)
            except requests.RequestException as e:
                print(f"  {m}: no connection ({type(e).__name__})")
                continue
            if r.status_code == 200:
                print(f"  {m}: WORKS (200). The AI helper should use this.")
                return
            try:
                message = r.json().get("error", {}).get("message", r.text)
            except ValueError:
                message = r.text
            print(f"  {m}: error {r.status_code} - {message[:200].replace(key, '<key>')}")
    print("\nNo address and model worked. Send the lines above (they do not contain the key).")


if __name__ == "__main__":
    main()
