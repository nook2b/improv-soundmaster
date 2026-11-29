@echo off
chcp 65001 >nul
rem Двойной клик (Windows): только пульт - режим просмотра (звук, камера, распознавание и "мозг" выключены).
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -m soundmaster run --standby
pause
