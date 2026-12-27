"""speed.py against a small server whose answer takes a known time. SPDX-License-Identifier: GPL-3.0-or-later"""
import http.server
import json
import threading
import time
import unittest

import speed


class Speed(unittest.TestCase):
    def test_thinking_counts_as_text(self):
        class Slow(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                for delta in ({"role": "assistant"}, {"reasoning_content": "Hm"}, {"reasoning_content": "so"}, {"content": "Yes"}):
                    self.say({"choices": [{"delta": delta}]})
                    time.sleep(0.2)
                self.say({"choices": [], "usage": {"completion_tokens": 40}})

            def say(self, piece):
                self.wfile.write(b"data: " + json.dumps(piece).encode() + b"\n\n")

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Slow)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        got = speed.ask(f"http://127.0.0.1:{server.server_port}", None, "?", 40)
        self.assertEqual(got["tokens"], 40)
        self.assertTrue(70 < got["tokens_per_second"] <= 100.5, got)  # 0.4 s from "Hm" to "Yes", not nothing


if __name__ == "__main__":
    unittest.main()
