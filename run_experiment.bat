@echo off
:: ============================================================================
::  Unified experiment launcher - guarantees bit-reproducible backtests
:: ============================================================================
::  WHY THIS EXISTS:/r/n::    The qlib backtest iterates over sets internally (Exchange.get_all_stock
::    returns a set). Set iteration order depends on Python's hash
::    randomization, which differs between processes. Different order ->
::    different float accumulation order -> ~1e-16 differences -> amplified by
::    the cash -> position -> turnover -> cost -> cash feedback loop, which can
::    move the final annualised return by ~0.3 percentage points.
::
::    PYTHONHASHSEED must be set BEFORE the interpreter starts. Setting
::    os.environ inside Python is NOT enough (the hash seed is fixed during
::    interpreter initialisation). That is why it is set here, in the .bat.
::
::  USAGE:/r/n::    run_experiment.bat <config_name>            e.g. lightgbm_alpha158
::    run_experiment.bat <config_name> --force    re-run even if results exist
:: ============================================================================
chcp 936 >nul
setlocal enabledelayedexpansion

set "PYTHONHASHSEED=0"
set "PYTHONIOENCODING=utf-8"

set "ROOT=%~dp0"
pushd "%ROOT%"

set "QPY=%USERPROFILE%\.conda\envs\qlib\python.exe"
if not exist "%QPY%" set "QPY=%LOCALAPPDATA%\miniconda3\envs\qlib\python.exe"
if not exist "%QPY%" (
  echo [ERROR] qlib env python.exe not found
  popd
  exit /b 1
)

if "%~1"=="" (
  echo USAGE: run_experiment.bat ^<config_name^> [--force]
  echo AVAILABLE CONFIGS:/r/n  dir /b configs\*.yaml
  popd
  exit /b 1
)

echo PYTHONHASHSEED=%PYTHONHASHSEED%
REM Allow shorthand: run_experiment.bat lightgbm_alpha158
set "FIRST=%~1"
set "REST=%~2 %~3 %~4 %~5 %~6 %~7 %~8 %~9"
set "ARGS=%*"
echo %ARGS% | findstr /C:"--config" >nul
if errorlevel 1 set "ARGS=--config configs\%FIRST%.yaml %REST%"
echo ARGS=%ARGS%
"%QPY%" scripts\run_experiment.py %ARGS%
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
