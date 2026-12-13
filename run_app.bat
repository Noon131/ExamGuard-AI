@echo off
cd /d "%~dp0"
echo Installing packages (first time only, takes a few minutes)...
python -m pip install -r requirements.txt
echo Starting ExamGuard AI...
python -m streamlit run app.py
pause
