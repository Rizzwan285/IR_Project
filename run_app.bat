@echo off
rem Launch FinSearch on Windows from the repository root, using the project's virtualenv.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found at .venv - see docs\NEW_MACHINE_SETUP.md
  exit /b 1
)
if exist "%USERPROFILE%\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2" (
  set HF_HUB_OFFLINE=1
  set TRANSFORMERS_OFFLINE=1
)
echo FinSearch -^> http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run src\ui\app.py --server.port 8501 %*
