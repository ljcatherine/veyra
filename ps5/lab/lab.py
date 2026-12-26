#!/usr/bin/env python3
"""Talk to the engine lab title over FTP.

  lab.py HOST run [NAME=VALUE ...] JOB [ARG ...]   send a job, wait, print its log
  lab.py HOST status | log | quit

Options go before HOST: --out FILE keeps a copy of the log, --timeout SECONDS
limits the wait.
SPDX-License-Identifier: GPL-3.0-or-later
"""
import argparse
import ftplib
import io
import pathlib
import re
import sys
import time

ROOT = "/data/nexus-engine/"


class Lab:
    def __init__(self, host, port=2121):
        self.host, self.port = host, port
        self.connect()

    def connect(self):
        self.ftp = ftplib.FTP()
        self.ftp.connect(self.host, self.port, 15)
        self.ftp.login()
        self.ftp.voidcmd("TYPE I")

    def poll(self, name):
        """get() for the wait loop: a job can keep the console too busy to answer."""
        try:
            return self.get(name)
        except (OSError, EOFError, ftplib.Error):
            try:
                self.ftp.close()
                time.sleep(2)
                self.connect()
            except (OSError, EOFError, ftplib.Error):
                pass
            return None

    def get(self, name):
        data = bytearray()
        try:
            self.ftp.retrbinary("RETR " + ROOT + name, data.extend)
        except ftplib.error_perm:
            return None
        return data.decode("utf-8", "replace")

    def put(self, name, text):
        # The title polls for the final name, so it never reads half a file.
        self.ftp.storbinary("STOR " + ROOT + name + ".part", io.BytesIO(text.encode()))
        self.ftp.rename(ROOT + name + ".part", ROOT + name)

    def run(self, words, timeout):
        state = (self.get("status") or "").strip()
        if state.startswith("running"):
            sys.exit(f"the lab is busy: {state}")
        env = []
        while words and re.match(r"[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            env.append(words.pop(0))
        if not words:
            sys.exit("no job given")
        if self.get("job.log") is not None:
            self.ftp.delete(ROOT + "job.log")
        self.put("job.txt", "\n".join([*env, " ".join(words)]) + "\n")
        start = time.time()
        while time.time() - start < timeout:
            time.sleep(1)
            state = (self.poll("status") or "").strip()
            if state.startswith("done"):
                log = self.poll("job.log")
                if log is not None and "== " in log:
                    return state, log
        return f"timeout after {timeout} s ({state})", self.poll("job.log") or ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("host")
    p.add_argument("command", choices=["run", "status", "log", "quit"])
    p.add_argument("words", nargs=argparse.REMAINDER)
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--timeout", type=float, default=600)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a model's vocabulary is in the log
    lab = Lab(a.host)
    if a.command == "status":
        print((lab.get("status") or "no status").strip())
    elif a.command == "log":
        print(lab.get("job.log") or "no log")
    elif a.command == "quit":
        lab.put("quit", "quit\n")
    else:
        state, log = lab.run(a.words, a.timeout)
        print(log)
        print(state)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(log, encoding="utf-8", newline="\n")
        return 0 if state == "done rc 0" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
