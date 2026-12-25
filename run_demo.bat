@echo off
rem Chay demo tren Windows: cai thu vien (neu thieu) roi mo backend + frontend.
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
python -m api
pause
