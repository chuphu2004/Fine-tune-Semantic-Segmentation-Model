@echo off
rem Unattended notebook queue (scripts/run_queue.py). Usage: run_queue.cmd configs\queue\<name>.yaml
rem Stop: Ctrl+C in this window. Log: checkpoints\run_queue.log
rem No pause at the end: a window left waiting keeps the Task Scheduler task "Running", so the next start is ignored.
title M33 run queue
cd /d "%~dp0.."
set PYTHONUTF8=1
"F:\AI20k\venv-yolo\Scripts\python.exe" -u scripts\run_queue.py %1
