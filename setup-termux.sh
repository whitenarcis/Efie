#!/data/data/com.termux/files/usr/bin/bash
# setup-termux.sh — разовый запуск после git clone
# Устанавливает зависимости, создаёт .env из шаблона, проверяет импорты.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

echo "🔧  Efie Termux setup — $(date)"

# 1. Системные пакеты (нужны для сборки tgcrypto, fastembed, Pillow и т.п.)
echo "📦  Проверяю системные пакеты..."
pkg update -y >/dev/null
pkg install -y python git openssl libffi libjpeg-turbo zlib ffmpeg clang make cmake libsodium >/dev/null

# 2. Python venv (изолированно, не ломаем системный python)
VENV="$HOME/.efi-venv"
if [ ! -d "$VENV" ]; then
    echo "🐍  Создаю venv в $VENV ..."
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip setuptools wheel >/dev/null

# 3. Установка проекта с dev-и local-embeddings extras
echo "📥  Ставлю Efie в dev-режим (включает fastembed)..."
pip install -e ".[dev,local-embeddings]" >/dev/null

# 4. .env из шаблона
if [ ! -f .env ]; then
    if [ -f .env.template ]; then
        cp .env.template .env
        echo "📝  Создан .env из шаблона — открою редактор для заполнения..."
    else
        echo "⚠️  .env.template не найден, создай .env вручную"
    fi
else
    echo "✅  .env уже есть"
fi

# 5. Автооткрытие редактора для заполнения .env (если он всё ещё шаблонный)
if grep -q "your_api_hash_here\|gsk_xxxxxxxxxxxxxxxxxxxx" .env 2>/dev/null; then
    echo "✏️  Открываю редактор (nano/vi) — заполни 5 обязательных строк и сохрани (Ctrl+O, Enter, Ctrl+X)..."
    sleep 1
    if command -v nano >/dev/null; then
        nano .env
    elif command -v vi >/dev/null; then
        vi .env
    else
        echo "⚠️  nano/vi не найдены — открой .env вручную и заполни"
    fi
fi

# 5. Быстрая проверка импортов/конфига (без входа в Telegram)
echo "🧪  Проверяю импорты и конфиг..."
python -c "
import sys
sys.path.insert(0, 'src')
from efi.config.schema import get_settings
s = get_settings()
print(f'   OK: config loaded, diary={s.paths.diary_dir}, db={s.paths.db_path}')
print(f'   LLM roles: {list(s.llm_roles.as_routes().keys())}')
" 2>&1 | sed 's/^/   /'

echo ""
echo "=================================================="
echo "✅  SETUP ГОТОВ"
echo "--------------------------------------------------"
echo "Если редактор открылся — заполни 5 строк, сохрани, выйди."
echo "Если нет — открой вручную: nano .env"
echo ""
echo "Обязательные (минимум):"
echo "   EFI_TELEGRAM__API_ID=1234567"
echo "   EFI_TELEGRAM__API_HASH=abcdef..."
echo "   EFI_TELEGRAM__OWNER_ID=123456789"
echo "   EFI_TELEGRAM__PHONE_NUMBER=+79xxxxxxxxx"
echo "   EFI_LLM_ROLES__MAIN__PRIMARY__API_KEY=gsk_...  (или твой OmniRoute ключ)"
echo ""
echo "2. Запуск Эфи (после заполнения .env):"
echo "   ./run-termux.sh"
echo "=================================================="