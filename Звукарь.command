#!/bin/bash
# Двойной клик (Mac): запуск звукаря с настройками, выбранными на пульте («Запуск и устройства»).
# Обновление — только с вашего согласия: если на GitHub есть новое, покажет что и спросит.
# Окно Терминала откроется само; остановка — Ctrl+C в нём (запись камеры закроется правильно).
cd "$(dirname "$0")" || exit 1
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
if git fetch --quiet 2>/dev/null; then
  behind=$(git rev-list --count HEAD..@{u} 2>/dev/null || echo 0)
  if [ "$behind" -gt 0 ]; then
    echo "На GitHub есть обновление ($behind изменений):"
    git log --format='  • %s' HEAD..@{u} | head -15
    read -t 20 -r -p "Обновить сейчас? (д/Н; через 20 с — запуск без обновления): " answer
    case "$answer" in
      д|Д|y|Y|да|Да) git pull --no-rebase --quiet && echo "Обновлено." || echo "Обновить не удалось — запускаю как есть." ;;
      *) echo; echo "Запускаю без обновления." ;;
    esac
  fi
else
  echo "Нет связи с GitHub — запускаю без проверки обновлений."
fi
PY=python; command -v python >/dev/null 2>&1 || PY=python3
"$PY" -m soundmaster run
echo
read -n 1 -s -r -p "Программа остановлена. Нажмите любую клавишу, чтобы закрыть окно."
