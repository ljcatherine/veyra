"""speed.py against a small server whose answer takes a known time. SPDX-License-Identifier: GPL-3.0-or-later"""
import http.server
import json
import threading
import time
import unittest

import speed


class Speed(unittest.TestCase):
    def test_all_thinking_counts(self):
        class Slow(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                for delta in ({"role": "assistant"}, {"reasoning_content": "Hm"}, {"content": "Yes"}, {"content": "."}):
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
        self.assertTrue(45 < got["tokens_per_second"] <= 67, got)  # 0.6 s from the role to the end: thinking may be hidden before "Hm"
        self.assertTrue(0.2 <= got["first_token_s"] < 0.35, got)


if __name__ == "__main__":
    unittest.main()
