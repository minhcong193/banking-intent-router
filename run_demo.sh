#!/usr/bin/env sh
# Chạy demo trên macOS/Linux: cài thư viện (nếu thiếu) rồi mở backend + frontend.
set -e
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
python3 -m api "$@"
