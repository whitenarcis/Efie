#!/data/data/com.termux/files/usr/bin/bash
# run-termux.sh — обычный запуск Эфи (после setup-termux.sh)
# Использует tmux-сессию 'efi': можно отсоединиться (Ctrl+B, D) и вернуться (tmux attach -t efi).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

VENV="$HOME/.efi-venv"
if [ ! -d "$VENV" ]; then
    echo "❌  Venv не найден. Сначала запусти: ./setup-termux.sh"
    exit 1
fi

if [ ! -f .env ]; then
    echo "❌  .env не найден. Скопируй .env.template и заполни."
    exit 1
fi

source "$VENV/bin/activate"

# Проверка, что конфиг читается
python -c "
from efi.config.schema import get_settings
get_settings()
" >/dev/null 2>&1 || { echo "❌  Конфиг невалиден (проверь .env)"; exit 1; }

SESSION="efi"

# Если сессия уже есть — просто к ней подключаемся
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "🔗  Сессия tmux '$SESSION' уже есть — подключаюсь..."
    exec tmux attach -t "$SESSION"
fi

# Иначе создаём новую сессию и запускаем Эфи
echo "🚀  Запускаю Эфи в tmux-сессии '$SESSION'..."
echo "   (Ctrl+B, D — отсоединиться; tmux attach -t efi — вернуться)"
tmux new-session -d -s "$SESSION" "cd '$REPO_ROOT' && source '$VENV/bin/activate' && python -m efi 2>&1 | tee -a efi.log"
tmux attach -t "$SESSION"