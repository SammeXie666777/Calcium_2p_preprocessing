@echo off
rem Runs batch_2p_pipeline.py with the suite2p virtual environment.
cd /d "%~dp0"
"%USERPROFILE%\.venvs\suite2p\Scripts\python.exe" -u batch_2p_pipeline.py %*
pause
