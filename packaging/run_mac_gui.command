#!/bin/zsh
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [ -x "/opt/anaconda3/bin/pythonw" ]; then
    exec /opt/anaconda3/bin/pythonw "$SCRIPT_DIR/main.py"
else
    exec /opt/anaconda3/bin/python3 "$SCRIPT_DIR/main.py"
fi
