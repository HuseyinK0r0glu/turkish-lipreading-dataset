@echo off
REM Thin wrapper: every option is run_pipeline.py's (see its --help).
REM   scripts\phase4\run_all.cmd --stage all --budget full
setlocal
cd /d "%~dp0..\.."
set PYTHONUTF8=1
uv run python scripts\phase4\run_pipeline.py %*
exit /b %ERRORLEVEL%
