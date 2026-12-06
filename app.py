import argparse
import json
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

WEB = Path(__file__).resolve().parent / 'web'
HOST = '127.0.0.1'
MAX_FRAME = 1_000_000
ASSETS = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/app.css': ('app.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
}

def make_handler(classifier, origin):
    inference_lock = Lock()
    allowed_origins = {origin, origin.replace(HOST, "localhost")}

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(12)

        def send_bytes(self, code, mime, content):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, code, data):
            self.send_bytes(code, 'application/json; charset=utf-8',
                            json.dumps(data, ensure_ascii=False).encode('utf-8'))

        def do_GET(self):
            if self.path == "/api/health":
                self.send_json(200, {"service": "webcam-vit", "ready": True})
                return
            if self.path not in ASSETS:
                self.send_json(404, {'error': 'Không tìm thấy đường dẫn.'})
                return
            name, mime = ASSETS[self.path]
            self.send_bytes(200, mime, (WEB / name).read_bytes())

        def do_POST(self):
            if self.path != '/api/predict':
                self.send_json(404, {'error': 'Không tìm thấy đường dẫn.'})
                return
            if self.headers.get('Origin', origin) not in allowed_origins:
                self.send_json(403, {'error': 'Nguồn yêu cầu không hợp lệ.'})
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_FRAME:
                self.send_json(413, {'error': 'Kích thước ảnh không hợp lệ.'})
                return
            if self.headers.get_content_type() != 'image/jpeg':
                self.send_json(415, {'error': 'Hãy gửi ảnh JPEG.'})
                return
            try:
                frame = self.rfile.read(length)
                if len(frame) != length:
                    raise ValueError('Khung hình gửi thiếu dữ liệu.')
                start = time.perf_counter()
                with inference_lock:
                    result = classifier.predict(frame)
                result['latency_ms'] = round((time.perf_counter() - start) * 1000)
            except (ValueError, OSError) as error:
                self.send_json(400, {'error': f'Không đọc được ảnh: {error}'})
                return
            except Exception:
                traceback.print_exc()
                self.send_json(500, {'error': 'Model lỗi khi xử lý ảnh. Xem traceback trong cửa sổ PowerShell.'})
                return
            self.send_json(200, result)

        def log_message(self, fmt, *args):
            if self.path != '/api/predict':
                super().log_message(fmt, *args)

    return Handler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints', type=Path, default=Path(r'D:\Train\ptt'))
    parser.add_argument('--base-weights', type=Path)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--single-fold', action='store_true')
    parser.add_argument('--tta', action='store_true')
    args = parser.parse_args()

    from model import WebcamClassifier
    classifier = WebcamClassifier(args.checkpoints, args.base_weights, args.tta, args.single_fold)
    origin = f'http://{HOST}:{args.port}'
    with ThreadingHTTPServer((HOST, args.port), make_handler(classifier, origin)) as server:
        print(f'Mở {origin} rồi bấm Bật camera.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == '__main__':
    main()
