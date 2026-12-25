"""Chạy demo bằng một lệnh: python -m api [--port 8000] [--no-browser].

Giao diện hiển thị tiến độ khi backend cần huấn luyện.
"""

import argparse
import threading
import webbrowser

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy backend và frontend demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    args = parser.parse_args()

    url = (
        f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    )
    print(f"Demo: {url}    Tài liệu API: {url}/docs    Dừng: Ctrl+C")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run("api.main:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
