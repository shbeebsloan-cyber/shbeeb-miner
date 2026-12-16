#!/bin/sh
cd "$(dirname "$0")" || exit 1
if command -v python3.12 >/dev/null; then exec python3.12 bootstrap.py; fi
exec python3 bootstrap.py
