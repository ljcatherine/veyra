"""The veyra program without a model: help, settings, model search, errors, and its client side against a small server.

VEYRA names the program to test, by default build/cpu/veyra. Works on Linux and on Windows.
"""
import http.server
import json
import os
import pathlib
import subprocess
import tempfile
import threading
import unittest

import gguf

ROOT = pathlib.Path(__file__).resolve().parent.parent
VEYRA = os.path.abspath(os.environ.get("VEYRA", ROOT / "build" / "cpu" / "veyra"))
COMMANDS = ["run", "serve", "claude", "connect", "ps5", "status", "models", "doctor", "bench", "version", "job"]


class Base(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = pathlib.Path(self.folder.name)
        self.models = self.home / "models"
        self.models.mkdir()

    def veyra(self, *args, program=VEYRA, stdin="", **env):
        """Runs with none of the user's own settings."""
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("VEYRA", "Q36_", "ANTHROPIC", "CLAUDE"))}
        clean.update({"VEYRA_HOME": str(self.home), "VEYRA_MODELS": str(self.models), **env})
        r = subprocess.run([program, *args], env=clean, capture_output=True, text=True, encoding="utf-8", timeout=60, input=stdin)
        return r.returncode, r.stdout, r.stderr


class Cli(Base):
    # ------------------------------------------------------------- help

    def test_version(self):
        code, out, _ = self.veyra("version")
        header = (ROOT / "engine/src/veyra_version.h").read_text()
        self.assertEqual((code, out.strip()), (0, "veyra " + header.split('VEYRA_VERSION "')[1].split('"')[0]))

    @unittest.skipIf(os.name == "nt", "needs a terminal that a program can type into")
    def test_a_newer_version(self):
        """The question comes once, only at a terminal, and nothing is looked up without a yes."""
        import pty

        class Releases(http.server.BaseHTTPRequestHandler):
            tag, asked = "v99.1.0", []

            def do_GET(self):
                self.asked.append(self.path)
                raw = json.dumps({"url": "x", "tag_name": self.tag}, indent=1).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Releases)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def typed(answer, home):
            env = dict(os.environ, VEYRA_HOME=str(self.home / home), VEYRA_RELEASES=f"http://127.0.0.1:{server.server_port}/latest")
            env.pop("VEYRA_CONFIG", None)
            ours, theirs = pty.openpty()
            program = subprocess.Popen([str(VEYRA), "version"], stdin=theirs, stdout=theirs, stderr=theirs, env=env)
            os.close(theirs)
            os.write(ours, answer.encode())
            out = b""
            try:
                while piece := os.read(ours, 4096):
                    out += piece
            except OSError:  # how a terminal ends on Linux
                pass
            os.close(ours)
            self.assertEqual(program.wait(), 0)
            return out.decode()

        self.assertIn("[y/N]", typed("n\n", "no"))
        self.assertNotIn("[y/N]", typed("", "no"))
        self.assertEqual(Releases.asked, [])
        out = typed("y\n", "yes")
        self.assertIn("[y/N]", out)
        self.assertIn("Version 99.1.0 is out: https://github.com/", out)
        self.assertRegex((self.home / "yes" / "veyra.conf").read_text(), r"\[client\]\nupdates = yes\n")
        Releases.tag = "v0.9.0"
        out = typed("", "yes")
        self.assertNotIn("[y/N]", out)
        self.assertIn("This is the newest version", out)
        code, out, _ = self.veyra("version", VEYRA_HOME=str(self.home / "yes"))  # not at a terminal: only the version
        self.assertEqual((code, out.count("\n"), len(Releases.asked)), (0, 1, 2))

    def test_help_names_every_command(self):
        code, out, _ = self.veyra("help")
        self.assertEqual(code, 0)
        for name in COMMANDS:
            self.assertRegex(out, rf"(?m)^  {name} ")

    def test_every_command_has_help(self):
        for name in COMMANDS:
            if name in ("doctor", "job"):
                continue
            with self.subTest(name):
                code, out, err = self.veyra(name, "--help")
                self.assertEqual(code, 0, err)
                self.assertIn("veyra", (out + err).lower())

    def test_help_with_a_command(self):
        self.assertEqual(self.veyra("help", "connect"), self.veyra("connect", "--help"))
        self.assertEqual(self.veyra("help", "fly")[0], 2)

    def test_unknown_command(self):
        code, _, err = self.veyra("fly")
        self.assertEqual(code, 2)
        self.assertIn("no command fly", err)

    def test_nothing_of_the_old_name_is_left(self):
        for name in ["help", *COMMANDS]:
            args = [name] if name in ("help", "doctor", "job") else [name, "--help"]
            _, out, err = self.veyra(*args)
            for old in ("nexus", "quarkstar", "q36-server", "q36_server", "nxd:"):
                self.assertNotIn(old, (out + err).lower(), f"veyra {name}")

    # ----------------------------------------------------------- models

    def test_no_models(self):
        code, out, _ = self.veyra("models")
        self.assertEqual(code, 1)
        self.assertIn("No models", out)
        code, _, err = self.veyra("run")
        self.assertEqual(code, 2)
        self.assertIn("no models in", err)

    def test_lists_models(self):
        gguf.write(self.models / "Small-IQ3_XXS.gguf")
        gguf.write(self.models / "Other.gguf", arch="llama")
        gguf.write(self.models / "Small-ngram-Q8_0.gguf")
        (self.models / "broken.gguf").write_bytes(b"not a model")
        pack = self.models / "Packed-A3B"
        pack.mkdir()
        gguf.write(pack / "model.gguf")
        (pack / "part-000").write_bytes(b"x" * 1000)
        code, out, _ = self.veyra("models")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"Small-IQ3_XXS .*IQ3_XXS +Qwen4 35B A3B")
        self.assertRegex(out, r"Other .*not supported: llama")
        self.assertRegex(out, r"Small-ngram-Q8_0 .*n-gram table")
        self.assertRegex(out, r"Packed-A3B .*experts from the drive\n")
        self.assertNotIn("broken", out)

    def test_finds_the_table_of_a_model(self):
        pack = self.models / "Packed-A3B-experts"
        pack.mkdir()
        gguf.write(pack / "model.gguf")
        (pack / "part-000").write_bytes(b"x" * 1000)
        self.assertRegex(self.veyra("models")[1], r"Packed-A3B-experts .*lacks its n-gram table")
        for name in ("Another-ngram-Q8_0", "Packed-A3B-ngram"):  # a folder of pieces, first any, then the one that belongs to the model
            folder = self.models / name
            folder.mkdir()
            gguf.write(folder / "part-000")
            (folder / "part-001").write_bytes(b"x" * 10)
            out = self.veyra("models")[1]
            self.assertRegex(out, name + r" .*n-gram table")
            self.assertNotIn("lacks", out)

    def test_pack_cuts_an_n_gram_table(self):
        table = gguf.write(self.home / "engram.gguf_file", tensor="per_layer_token_embd.weight")
        code, out, _ = self.veyra("job", "pack", "-table", str(table), "-o", str(self.home / "Model"))
        self.assertEqual(code, 0, out)
        self.assertEqual((self.home / "Model-ngram" / "part-000").read_bytes(), table.read_bytes())
        code, out, _ = self.veyra("job", "pack", "-table", str(gguf.write(self.home / "m.gguf")), "-o", str(self.home / "Other"))
        self.assertEqual(code, 1)
        self.assertIn("not a GGUF with n-grams", out)
        self.assertFalse((self.home / "Other-ngram").exists())

    def test_an_unclear_name_asks_which(self):
        gguf.write(self.models / "Qwen4-A.gguf")
        gguf.write(self.models / "Qwen4-B.gguf")
        code, _, err = self.veyra("run", "qwen4")
        self.assertEqual(code, 2)
        self.assertIn("Qwen4-A", err)
        self.assertIn("Qwen4-B", err)

    def test_a_damaged_model_is_an_error_not_a_crash(self):
        gguf.write(self.models / "Small.gguf")
        code, _, err = self.veyra("run", "small", "-p", "hi")
        self.assertGreater(code, 0)
        self.assertIn("veyra", err)

    # --------------------------------------------------------- settings

    def test_settings_file(self):
        conf = self.home / "veyra.conf"
        conf.write_text("# a comment\nmodel = nowhere\n[serve]\nport = 9000\n")
        code, _, err = self.veyra("run")
        self.assertEqual(code, 2)
        self.assertIn("no models in", err)
        gguf.write(self.models / "Small.gguf")
        _, _, err = self.veyra("run")
        self.assertIn("no model nowhere", err)
        _, _, err = self.veyra("run", VEYRA_MODEL="elsewhere")  # the environment wins over the file
        self.assertIn("no model elsewhere", err)
        _, _, err = self.veyra("run", "third", VEYRA_MODEL="elsewhere")  # and the command line over both
        self.assertIn("no model third", err)

    def test_settings_mistakes_name_the_line(self):
        conf = self.home / "veyra.conf"
        for text, line in (("model = a\nnonsense\n", 2), ("[server]\n", 1)):
            conf.write_text(text)
            code, _, err = self.veyra("run")
            self.assertEqual(code, 2)
            self.assertIn(f"line {line}", err)
        code, _, err = self.veyra("run", VEYRA_CONFIG=str(self.home / "missing.conf"))
        self.assertEqual(code, 2)
        self.assertIn("cannot read", err)

    # ----------------------------------------------------------- server

    def test_other_computers_need_a_key(self):
        gguf.write(self.models / "Small.gguf")
        code, _, err = self.veyra("serve", "small", "--host", "0.0.0.0")
        self.assertGreater(code, 0)
        self.assertIn("--api-key-file", err)

    def test_a_short_key_is_refused(self):
        gguf.write(self.models / "Small.gguf")
        code, _, err = self.veyra("serve", "small", VEYRA_API_KEY="short")
        self.assertGreater(code, 0)
        self.assertIn("16", err)


class Fake(http.server.BaseHTTPRequestHandler):
    """What veyra status and veyra claude ask a server."""
    context, key, engine = 32768, None, True

    def do_GET(self):
        code, body = 200, None
        if self.path == "/health":
            body = {"status": "ok"}
            if self.engine:
                body.update(engine="veyra", version="9.9", model="test-model", context=self.context, slots=1, busy=0)
        elif self.key and self.headers.get("Authorization") != "Bearer " + self.key:
            code, body = 401, {"error": {"message": "key"}}
        elif self.path == "/v1/models":
            body = {"object": "list", "data": [{"id": "test-model", "object": "model"}]}
        elif self.path == "/props":
            body = {"default_generation_settings": {"n_ctx": self.context}}
        else:
            code, body = 404, {}
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


class Console(http.server.BaseHTTPRequestHandler):
    """The control API of a PS5, as far as veyra ps5 uses it."""
    key, asked, left = "abcd-efgh-2345-6789-wxyz", None, 47.2

    def answer(self):
        self.asked.append(f"{self.command} {self.path}")
        models = [{"id": "00000000000000a%d" % i, "label": label, "drive": "Internal storage", "file_size_bytes": 3 << 30, "fits": fits, "current": i == 1,
                   "whole": label == "Qwen4-Whole", "own": i > 1, "tokens_per_second": 59 if i == 1 else None}
                  for i, (label, fits) in enumerate([("Qwen4 {odd} \"name\"", True), ("Muse-30B", True), ("Muse-70B", False), ("Qwen4-Whole", False)], 1)]
        settings = {"longest_context": 131072, "kv_type": "auto", "drafts": True, "tools": True, "scratch_limit_gib": 2, "auto_load": False, "default_model": ""}
        known = {
            "GET /v1/control/status": {"state": "ready", "model": "Muse-30B", "context_size": 8192, "soc_power_w": None,
                                       "reading_tokens": 6000, "reading_total": 24000, "reading_seconds_left": self.left},
            "GET /v1/control/models": {"models": models},
            "POST /v1/control/models/00000000000000a2/load": {"status": "switching"},
            "POST /v1/control/models/00000000000000a4/pack": {"status": "queued"},
            "POST /v1/control/models/00000000000000a3/delete": {"status": "deleting"},
            "POST /v1/control/quit": {"status": "closing"},
            "GET /v1/control/settings": settings,
            "POST /v1/control/settings?drafts=off&longest_context=131072": settings,
            "GET /v1/control/market?search=muse%20gguf": {"repos": [{"repo": "a/Muse-GGUF", "downloads": 5}]},
            "GET /v1/control/market?repo=a/Muse-GGUF": {"repo": "a/Muse-GGUF", "files": [
                {"name": "Q 2.gguf", "bytes": 1 << 30, "too_big": False, "best": True, "tokens_per_second": 61}, {"name": "Q8.gguf", "bytes": 9 << 30, "too_big": True, "best": False, "note": "too big: why"},
                {"name": "Odd.gguf", "bytes": 1 << 30, "too_big": False, "best": False, "note": "an unknown type of numbers"}]},
            "POST /v1/control/downloads?repo=a/Muse-GGUF&file=Q%202.gguf": {"status": "queued"},
            "GET /v1/control/downloads": {"downloads": [{"number": 0, "repo": "a/Muse-GGUF", "file": "Q 2.gguf", "name": "Muse-Q-2", "state": "running", "bytes": 1 << 30,
                                                         "done": 1 << 29, "bytes_per_second": 5000000, "note": ""}]},
            "POST /v1/control/downloads/0/pause": {"status": "pause"},
            "GET /v1/control/logs/app": {"source": "app", "next": 9, "lines": ["one, \"two\"", "three"]},
        }
        body = known.get(f"{self.command} {self.path}")
        code = 401 if self.headers.get("Authorization") != "Bearer " + self.key else 200 if body else 404
        raw = json.dumps(body if code == 200 else {"error": "unknown endpoint"}, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = answer

    def log_message(self, *args):
        pass


class Client(Base):
    def console(self):
        """A PS5 without a model: only its control API answers. Gives the address its server would have."""
        asked = []
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), type("Handler", (Console,), {"asked": asked}))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port - 1}", asked

    def test_ps5(self):
        url, asked = self.console()
        ps5 = lambda *args, key=Console.key: self.veyra("ps5", "--url", url, *args, VEYRA_API_KEY=key)
        for args, parts in ((("status",), ("Muse-30B", "8192", "25 % of 24000 tokens read, about 48 s left")),
                            (("models",), ("Qwen4 {odd} \"name\"", "* Qwen4", "GiB  about 59 tokens/s\n", "Muse-70B", "GiB  too big\n", "GiB  in one file")),
                            (("settings",), ("131072", "auto")), (("settings", "drafts=off", "longest_context=131072"), ("131072",)),
                            (("search", "muse", "gguf"), ("a/Muse-GGUF",)), (("files", "a/Muse-GGUF"), ("Q 2.gguf", "1.0 GiB  about 61 tokens/s  recommended\n", "9.0 GiB  too big\n", "1.0 GiB  an unknown type of numbers\n")),
                            (("download", "a/Muse-GGUF", "Q 2.gguf"), ("Queued",)), (("downloads",), ("Muse-Q-2", "running", "50 %", "5.0 MB/s")),
                            (("pack", "qwen4"), ("Queued Qwen4-Whole",)), (("delete", "70b", "--yes"), ("Deleting Muse-70B",)),
                            (("downloads", "pause", "0"), ("running",)), (("log",), ('one, "two"\nthree',)), (("load", "muse"), ("Muse-30B is ready",)),
                            (("close",), ("Closing",))):
            with self.subTest(args):
                code, out, err = ps5(*args)
                self.assertEqual(code, 0, err)
                for part in parts:
                    self.assertIn(part, out)
        self.assertIn("POST /v1/control/models/00000000000000a2/load", asked)
        for args, part in ((("load", "nothing"), "no model"), (("load", "Muse-70B"), "no model that fits"), (("files", "x/y"), "unknown endpoint"),
                           (("pack", "muse"), "no model in one file"), (("delete", "odd"), "no model that Veyra may delete"), (("delete", "70b"), "Nothing was deleted")):
            with self.subTest(args):
                code, _, err = ps5(*args)
                self.assertEqual(code, 1)
                self.assertIn(part, err)
        self.assertEqual(asked.count("POST /v1/control/models/00000000000000a3/delete"), 1)
        self.assertEqual(ps5("load")[0], 2)
        self.assertEqual(ps5("dance")[0], 2)
        self.assertIn("does not accept the key", ps5("status", key="wrong")[2])
        self.assertIn("no control API", self.veyra("ps5", "--url", "http://127.0.0.1:9", "status")[2])

    def test_connect_to_a_ps5_without_a_model(self):
        url, _ = self.console()
        env = dict(VEYRA_HOME=str(self.home / "h"))
        self.assertEqual(self.veyra("connect", url, stdin="no\nno\nno\nno\n", **env)[0], 1)
        code, out, err = self.veyra("connect", url, stdin=Console.key + "\n", **env)
        self.assertEqual(code, 0, err)
        self.assertIn("no model loaded", out)
        self.assertEqual(self.veyra("ps5", "status", **env)[0], 0)

    def serve(self, **settings):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), type("Handler", (Fake,), settings))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_status(self):
        code, out, _ = self.veyra("status", "--url", self.serve())
        self.assertEqual(code, 0)
        for part in ("veyra 9.9", "test-model", "32768", "ready"):
            self.assertIn(part, out)

    def test_status_of_the_ps5_app(self):
        code, out, _ = self.veyra("status", VEYRA_URL=self.serve(engine=False))
        self.assertEqual(code, 0)
        self.assertIn("test-model", out)
        self.assertIn("32768", out)

    def test_no_server(self):
        code, _, err = self.veyra("status", "--url", "http://127.0.0.1:9")
        self.assertEqual(code, 1)
        self.assertIn("no server at", err)

    def test_https_and_nonsense_are_refused(self):
        for url in ("https://example.org", "ftp://x", "http://", "http://host:99999", "http://host/path"):
            with self.subTest(url):
                self.assertEqual(self.veyra("status", "--url", url)[0], 2)

    def test_key(self):
        url = self.serve(key="0123456789abcdef")
        code, _, err = self.veyra("status", "--url", url)
        self.assertEqual(code, 1)
        self.assertIn("API key", err)
        self.assertEqual(self.veyra("status", "--url", url, VEYRA_API_KEY="0123456789abcdef")[0], 0)
        file = self.home / "key"
        file.write_text("0123456789abcdef\n")
        self.assertEqual(self.veyra("status", "--url", url, "--key-file", str(file))[0], 0)

    def test_server_in_the_settings(self):
        url, other = self.serve(key="0123456789abcdef"), self.serve(key="0123456789abcdef")
        file, conf = self.home / "key", self.home / "client.conf"
        file.write_text("0123456789abcdef\n")
        conf.write_text(f"[client]\nurl = {url}\nkey-file = {file}\n")
        self.assertEqual(self.veyra("status", VEYRA_CONFIG=str(conf))[0], 0)
        self.assertEqual(self.veyra("status", "--url", other, VEYRA_CONFIG=str(conf))[0], 1)  # the key is not for this one

    def test_connect_asks_for_the_key_and_remembers_it(self):
        url = self.serve(key="abcd-efgh-2345-6789-wxyz")
        conf = self.home / "deep" / "veyra.conf"
        conf.parent.mkdir()
        conf.write_text("ctx = 8192\n[client]\n# mine\nurl = http://10.0.0.1:1\nkey-file = old\n[serve]\nport = 9000")
        env = dict(VEYRA_CONFIG=str(conf), VEYRA_HOME=str(self.home / "new" / "folder"))
        code, out, err = self.veyra("connect", url.removeprefix("http://"), stdin="wrong\nabcd-efgh-2345-6789-wxyz\n", **env)
        self.assertEqual((code, "does not accept" in err), (0, True), err)
        self.assertIn("test-model", out)
        self.assertNotIn("abcd-efgh", out)
        key = self.home / "new" / "folder" / "api-key"
        self.assertEqual(key.read_text().strip(), "abcd-efgh-2345-6789-wxyz")
        if os.name != "nt":
            self.assertEqual(key.stat().st_mode & 0o77, 0)
        self.assertEqual(conf.read_text().replace("\\", "/"), f"ctx = 8192\n[client]\nurl = {url}\nkey-file = {key}\n# mine\n[serve]\nport = 9000".replace("\\", "/"))
        self.assertEqual(self.veyra("status", **env)[0], 0)

    def test_connect_remembers_a_key_file_from_any_folder(self):
        url, env = self.serve(key="abcd-efgh-2345-6789-wxyz"), dict(VEYRA_CONFIG=str(self.home / "veyra.conf"))
        (self.home / "key.txt").write_text("abcd-efgh-2345-6789-wxyz\n")
        here = os.getcwd()
        os.chdir(self.home)
        try:
            self.assertEqual(self.veyra("connect", url, "--key-file", "key.txt", **env)[0], 0)
        finally:
            os.chdir(here)
        code, _, err = self.veyra("status", **env)
        self.assertEqual(code, 0, err)

    def test_connect_without_a_key_or_a_server(self):
        env = dict(VEYRA_HOME=str(self.home / "h"))
        self.assertEqual(self.veyra("connect", "127.0.0.1:9", **env)[0], 1)
        self.assertFalse((self.home / "h" / "veyra.conf").exists())
        url = self.serve()
        self.assertEqual(self.veyra("connect", url, **env)[0], 0)
        self.assertEqual((self.home / "h" / "veyra.conf").read_text(), f"[client]\nurl = {url}\n")

    def test_claude_shows_what_it_would_do(self):
        url = self.serve(key="0123456789abcdef")
        code, out, _ = self.veyra("claude", "--url", url, "--show", "--", "-p", "hello", VEYRA_API_KEY="0123456789abcdef",
                                  ANTHROPIC_API_KEY="the user's own")
        self.assertEqual(code, 0)
        self.assertIn(f"ANTHROPIC_BASE_URL={url}", out)
        self.assertIn("ANTHROPIC_DEFAULT_SONNET_MODEL=test-model", out)
        self.assertIn("CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768", out)
        self.assertIn("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=100.0", out)
        self.assertIn("ANTHROPIC_API_KEY is unset", out)
        self.assertNotIn("0123456789abcdef", out)
        self.assertNotIn("the user's own", out)
        self.assertTrue(out.rstrip().endswith("-p hello"))
        self.assertIn("claude --dangerously-skip-permissions ", out)

    def test_claude_asks_when_told_to(self):
        code, out, _ = self.veyra("claude", "--url", self.serve(), "--ask", "--show")
        self.assertEqual(code, 0)
        self.assertNotIn("skip-permissions", out)

    def test_claude_compacts_at_four_fifths(self):
        out = self.veyra("claude", "--url", self.serve(context=524288), "--show")[1]
        self.assertIn("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=81.3", out)  # 419,430 of the 516,096 tokens beside the answer

    def test_claude_needs_a_large_context(self):
        code, _, err = self.veyra("claude", "--url", self.serve(context=4096), "--show")
        self.assertEqual(code, 1)
        self.assertIn("--ctx 32768", err)


if __name__ == "__main__":
    unittest.main()
