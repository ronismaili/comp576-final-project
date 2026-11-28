@echo off
rem One-click run of the FHNN pipeline on Windows: double-click, or run "run_all.bat --list" etc.
rem Creates the conda env vci-fhnn from environment.yml when it is missing, then runs run_all.py in it.
cd /d "%~dp0"
where conda >nul 2>nul || set "PATH=%ProgramData%\anaconda3\condabin;%USERPROFILE%\anaconda3\condabin;%USERPROFILE%\miniconda3\condabin;%PATH%"
where conda >nul 2>nul || (echo conda not found. Install Anaconda or Miniconda first. & pause & exit /b 1)
call conda run -n vci-fhnn python -c "import torch" >nul 2>nul || call conda env create -f environment.yml
call conda run --no-capture-output -n vci-fhnn python -X utf8 run_all.py %*
set RC=%ERRORLEVEL%
if "%~1"=="" pause
exit /b %RC%
