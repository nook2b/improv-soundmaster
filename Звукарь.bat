@echo off
rem Двойной клик (Windows): запуск звукаря с настройками, выбранными на пульте.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
git pull --no-rebase --quiet
python -m soundmaster run
pause
