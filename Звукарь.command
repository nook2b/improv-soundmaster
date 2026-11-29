#!/bin/bash
# Двойной клик (Mac): запуск звукаря с настройками, выбранными на пульте («Запуск и устройства»).
# Обновление — только с вашего согласия: если на GitHub есть новое, покажет что и спросит.
# Окно Терминала откроется само; остановка — Ctrl+C в нём (запись камеры закроется правильно).
# Если пульт уже открыт в режиме просмотра (автозапуск) — он уступает место полной программе;
# если звукарь уже работает — просто открывается пульт.
cd "$(dirname "$0")" || exit 1
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
PANEL="http://127.0.0.1:8765"
state=$(curl -s -m 1 "$PANEL/api/power" 2>/dev/null)
case "$state" in
  *'"standby": false'*)
    echo "Звукарь уже запущен — открываю пульт: $PANEL"; open "$PANEL"; exit 0 ;;
esac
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
BROWSER=""
state=$(curl -s -m 1 "$PANEL/api/power" 2>/dev/null)
case "$state" in
  *'"standby": true'*)
    echo "Пульт в режиме просмотра уступает место звукарю…"
    curl -s -m 2 -X POST "$PANEL/api/power/handover" >/dev/null 2>&1
    for _ in $(seq 1 20); do curl -s -m 1 "$PANEL/api/power" >/dev/null 2>&1 || break; sleep 0.5; done
    BROWSER="--no-browser" ;;  # вкладка пульта уже открыта — переподключится сама
esac
PY=python; command -v python >/dev/null 2>&1 || PY=python3
"$PY" -m soundmaster run $BROWSER
# автозапуск пульта включён — после остановки звукаря пульт в режиме просмотра снова доступен
if [ -f "$HOME/Library/LaunchAgents/com.improv-soundmaster.panel.plist" ]; then
  launchctl kickstart "gui/$(id -u)/com.improv-soundmaster.panel" >/dev/null 2>&1
  echo; echo "Пульт снова в режиме просмотра: $PANEL"
fi
echo
read -n 1 -s -r -p "Программа остановлена. Нажмите любую клавишу, чтобы закрыть окно."
