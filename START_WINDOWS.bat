@echo off
setlocal
cd /d "%~dp0dashboard"
if not exist "app.py" goto incomplete
if not exist "data\e10.joblib" goto incomplete
echo RideScope - CSC4600 Group 08
echo Keep this window open during your demo. Use Ctrl+C to stop.
if exist ".venv\Scripts\python.exe" goto packages
echo Creating the local Python environment...
for %%V in (3.12 3.11 3.13) do (
  py -%%V -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
  if not errorlevel 1 (
    py -%%V -m venv .venv
    if errorlevel 1 goto failed
    goto packages
  )
)
python -c "import sys; assert (3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto nopy
python -m venv .venv
if errorlevel 1 goto failed
:packages
".venv\Scripts\python.exe" -c "from importlib.metadata import version; assert all(version(k)==v for k,v in [l.strip().split('==') for l in open('requirements.txt') if l.strip()])" >nul 2>&1
if not errorlevel 1 goto run
echo Installing packages. Internet is needed for first use.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
:run
echo Open http://localhost:8501 if the browser does not open.
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --server.address localhost --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:nopy
echo Install the 64-bit version of Python 3.12 from python.org, then run this file again.
pause
exit /b 1
:incomplete
echo Extract the entire ZIP first. Keep this launcher beside the dashboard folder.
pause
exit /b 1
:failed
echo Please check the message above. See README.md for the manual commands.
pause
exit /b 1
