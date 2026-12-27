#!/usr/bin/env python3
"""HTTPS servers with every fault the client in fetch.cpp has to live with: fetch_server.py TEST-PROGRAM

Makes an authority of its own with the openssl command, starts the servers on this machine, and runs the program with
the authority's file and the ports.
SPDX-License-Identifier: GPL-3.0-or-later
"""
import http.server
import pathlib
import random
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

BLOCK = random.Random(1).randbytes(1048573)  # the file /file is this, over and over
seen = {}  # how often each address was asked for
lock = threading.Lock()


def content(start, end):
    out = bytearray()
    while start < end:
        at = start % len(BLOCK)
        some = BLOCK[at:at + end - start]
        out += some
        start += len(some)
    return bytes(out)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *_):
        pass

    def answer(self, status, body=b"", **headers):
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        ask = dict(urllib.parse.parse_qsl(url.query))
        with lock:
            times = seen[self.path] = seen.get(self.path, 0) + 1
        what = url.path
        if what == "/file":
            size, start, end, status = int(ask["size"]), 0, int(ask["size"]), 200
            if m := re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")):
                start, end, status = int(m[1]), min(size, int(m[2]) + 1 if m[2] else size), 206
            fault = random.random()
            if "faults" in ask and fault < 0.15:
                return self.answer(503)
            self.send_response(status)
            self.send_header("Content-Length", str(end - start))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end - 1}/{size}")
            self.end_headers()
            if "faults" in ask and fault < 0.45:  # the line breaks in the middle
                end = random.randrange(start, end)
                self.close_connection = True
            while start < end:
                self.wfile.write(content(start, min(end, start + 262144)))
                start += 262144
        elif what == "/agent":
            self.answer(200, self.headers["User-Agent"].encode())
        elif what == "/chunked":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for text in ("one, ", "two", "", ", three"):
                if text:
                    self.wfile.write(b"%x;note=1\r\n%s\r\n" % (len(text), text.encode()))
            self.wfile.write(b"0\r\nTrailer: yes\r\n\r\n")
        elif what in ("/until-the-end", "/cut-off"):  # neither a length nor chunks: only TLS says whether that was all
            self.send_response(200)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"all of it")
            self.close_connection = True
            if what == "/until-the-end":
                self.connection.unwrap()
        elif what == "/moved":
            self.answer(302, b"see there", Location="/agent")
        elif what == "/round":
            self.answer(302, b"", Location="/round")
        elif what == "/unsafe":
            self.answer(302, b"", Location="http://localhost/agent")
        elif what == "/signed":  # a new address for every question, and each good for two requests
            self.answer(302, b"", Location=f"https://localhost:{self.server.server_port}/key?n={times}")
        elif what == "/key":
            self.answer(200, b"open") if times <= 2 else self.answer(403, b"this address is too old")
        elif what == "/count":
            with lock:
                self.answer(200, str(seen.get(url.query, 0)).encode())
        elif what == "/refused":
            self.answer(404, b"x" * 1000000, X_Error_Message="Repository not found")
        elif what == "/no-parts":
            self.answer(200, b"everything")
        elif what == "/short":  # fewer bytes than announced
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"ten bytes.")
            self.close_connection = True
        elif what == "/hang-up":  # answers, then closes without saying so
            self.answer(200, b"done")
            self.close_connection = True
        elif what == "/silence":
            time.sleep(30)
        else:
            self.answer(404)


def openssl(*args):
    subprocess.run(["openssl", *map(str, args)], check=True, capture_output=True)


def main():
    socket.setdefaulttimeout(60)
    with tempfile.TemporaryDirectory() as name:
        folder = pathlib.Path(name)

        def authority(who):
            openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", folder / f"{who}.key", "-out", folder / f"{who}.pem",
                    "-days", "30", "-subj", f"/CN={who}", "-addext", "keyUsage=critical,keyCertSign,cRLSign")

        def certificate(who, by, host, *dates, key=("rsa:2048",)):
            openssl("req", "-newkey", *key, "-nodes", "-keyout", folder / f"{who}.key", "-out", folder / f"{who}.csr", "-subj", f"/CN={host}")
            (folder / "ext").write_text(f"subjectAltName=DNS:{host}\n")
            openssl("x509", "-req", "-in", folder / f"{who}.csr", "-CA", folder / f"{by}.pem", "-CAkey", folder / f"{by}.key", "-CAcreateserial",
                    "-extfile", folder / "ext", "-out", folder / f"{who}.pem", *(dates or ("-days", "20")))

        authority("ours")
        authority("other")
        certificate("good", "ours", "localhost")
        certificate("curve", "ours", "localhost", key=("ec", "-pkeyopt", "ec_paramgen_curve:P-256"))
        certificate("name", "ours", "example.com")
        certificate("unknown", "other", "localhost")
        certificate("old", "ours", "localhost", "-days", "0")  # good for this second

        def serve(who, version):
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            server.daemon_threads = True
            server.handle_error = lambda *_: None  # broken connections are the point
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = context.maximum_version = version
            context.load_cert_chain(folder / f"{who}.pem", folder / f"{who}.key")

            def accept(listener=server.socket):  # the handshake on the connection's own thread
                sock, address = listener.accept()
                return context.wrap_socket(sock, server_side=True, do_handshake_on_connect=False), address

            server.get_request = accept
            threading.Thread(target=server.serve_forever, daemon=True).start()
            return str(server.server_port)

        new, old = ssl.TLSVersion.TLSv1_3, ssl.TLSVersion.TLSv1_2
        ports = [serve("good", new), serve("curve", old), serve("name", new), serve("unknown", new), serve("old", old)]
        (folder / "block").write_bytes(BLOCK)
        sys.exit(subprocess.run([sys.argv[1], folder / "ours.pem", folder / "block", *ports], timeout=300).returncode)


if __name__ == "__main__":
    main()
