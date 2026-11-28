@echo off
chcp 65001 >nul
rem Двойной клик (Windows): запуск звукаря с настройками, выбранными на пульте.
rem Обновление — только с вашего согласия.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
set BEHIND=0
git fetch --quiet && for /f %%n in ('git rev-list --count HEAD..@{u}') do set BEHIND=%%n
if not "%BEHIND%"=="0" (
  echo На GitHub есть обновление: %BEHIND% изменений.
  git log --format="  - %%s" HEAD..@{u}
  choice /c YN /t 20 /d N /m "Обновить сейчас (через 20 с - без обновления)"
  if not errorlevel 2 git pull --no-rebase --quiet
)
python -m soundmaster run
pause
