#!/bin/bash
# Двойной клик (Mac): только пульт — режим просмотра (звук, камера, распознавание и «мозг» выключены).
# Посмотреть дизайн, настроить площадку; «Запустить звукаря» на пульте включает всё.
cd "$(dirname "$0")" || exit 1
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
PANEL="http://127.0.0.1:8765"
if curl -s -m 1 "$PANEL/api/power" >/dev/null 2>&1; then
  echo "Пульт уже открыт: $PANEL"; open "$PANEL"; exit 0
fi
PY=python; command -v python >/dev/null 2>&1 || PY=python3
"$PY" -m soundmaster run --standby
echo
read -n 1 -s -r -p "Пульт закрыт. Нажмите любую клавишу, чтобы закрыть окно."
