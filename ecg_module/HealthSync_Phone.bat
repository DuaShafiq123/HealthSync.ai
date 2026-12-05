@echo off
REM HealthSync ECG photo check - for PHONES on the same Wi-Fi (or the phone's hotspot).
REM Double-click this file. It shows the address to type on the phone and also opens the app on this laptop.
REM Close the black window to stop the app.
cd /d "%~dp0"
call ".venv-ecg\Scripts\activate.bat"
python phone_address.py
start "" /min cmd /c "timeout /t 8 >nul && start msedge --app=http://localhost:8501 --window-size=1400,900"
python -m streamlit run healthsync_app.py --server.headless true --server.port 8501 --server.address 0.0.0.0
pause
