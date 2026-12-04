@echo off
REM HealthSync ECG photo check - opens the app in its own window like a desktop app.
REM Double-click this file. Close the black window to stop the app.
cd /d "%~dp0"
call ".venv-ecg\Scripts\activate.bat"
start "" /min cmd /c "timeout /t 8 >nul && start msedge --app=http://localhost:8501 --window-size=1400,900"
python -m streamlit run healthsync_app.py --server.headless true --server.port 8501
