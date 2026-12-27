"""Works Veyra on a PS5 from a computer, without a controller: python veyra_ps5.py HOST COMMAND [ARGUMENT]

  deploy FOLDER     upload build/app-ps5/title/<title ID> to /data/homebrew and compare every byte
  launch FILE       start it, with build/app-ps5/launch-<title ID>.elf
  quit              ask it to end, and wait until it has
  cycle FOLDER      quit, deploy, and launch with the launch-<title ID>.elf of the same build
  press BUTTON      up down left right cross circle triangle square l1 r1 l2 r2; several are pressed one after the other
  screenshot FILE   what the television shows, as a BMP
  say TEXT          send a message in the app's chat
  copy PATH ...     copy models, files or folders, to /data/veyra/models; what is already there in full is skipped
  load PATH         restart with this model; "unload" restarts without one
  log [NAME]        app.log, or engine.log
  key FILE          save the server's key in a file here: veyra connect HOST --key-file FILE
  report | pace | search WORDS
  fetch ADDRESS     how fast the console downloads, in app.log: "8 45 https://..." counts for 45 s over 8 connections
  bench-write HOW   how the drive takes writes, in app.log: "s 4096 8192 512", see ps5/app/probes.hpp
  bench-log HOW     the same for a log's small writes: "10 300 100 1 120 100"

HOST may be the environment variable PS5_HOST instead. The app is asked to end and never killed: killing a title that is
drawing has been followed by consoles that stopped answering. Needs an FTP server (port 2121) and elfldr (port 9021).
SPDX-License-Identifier: GPL-3.0-or-later
"""
import ftplib
import hashlib
import io
import os
import pathlib
import socket
import sys
import time

HOME = "/data/veyra"
BUTTONS = "up down left right cross circle triangle square l1 r1 l2 r2".split()


class Console:
    def __init__(self, host):
        self.host = host
        self.ftp = ftplib.FTP()
        self.ftp.connect(host, int(os.environ.get("PS5_FTP_PORT", 2121)), 10)
        self.ftp.login()
        self.ftp.voidcmd("TYPE I")

    def read(self, path):
        out = io.BytesIO()
        self.ftp.retrbinary("RETR " + path, out.write, 1 << 20)
        return out.getvalue()

    def write(self, path, data):
        self.ftp.storbinary("STOR " + path, io.BytesIO(data), 1 << 20)

    def names(self, folder):
        lines = []
        try:
            self.ftp.dir(folder, lines.append)
        except ftplib.error_perm:
            return set()
        return {line.split()[-1] for line in lines}

    def ask(self, name, text="-", wait=20.0):
        """Leaves a request in the app's folder and waits until the app has taken it."""
        self.write(f"{HOME}/{name}.new", text.encode() + b"\n")
        self.ftp.rename(f"{HOME}/{name}.new", f"{HOME}/{name}")  # or the app could read it half written
        end = time.time() + wait
        while time.time() < end:
            time.sleep(0.25)
            if name not in self.names(HOME):
                return True
        self.ftp.delete(f"{HOME}/{name}")
        return False


def deploy(console, folder):
    title = pathlib.Path(folder).resolve()
    if not (title / "sce_sys" / "param.json").is_file() or not title.name.startswith("PPSA"):
        sys.exit(f"{folder} is no title folder: build it with ps5/app/build.sh")
    base = f"/data/homebrew/{title.name}"
    for made in ["/data/homebrew", base] + [f"{base}/{p.relative_to(title).as_posix()}" for p in sorted(title.rglob("*")) if p.is_dir()]:
        try:
            console.ftp.mkd(made)
        except ftplib.error_perm:
            pass
    # param.json last: the console's scanner waits for it.
    files = sorted((p for p in title.rglob("*") if p.is_file()), key=lambda p: (p.name == "param.json", p))
    # Some FTP servers turn signed files back into ELF files on the way out, which would spoil the comparison.
    if "SELF" in console.ftp.sendcmd("FEAT") and "enabled" in console.ftp.sendcmd("SELF"):
        console.ftp.sendcmd("SELF")
    for path in files:
        name, data = f"{base}/{path.relative_to(title).as_posix()}", path.read_bytes()
        console.write(name, data)
        if path.suffix in (".bin", ".prx", ".elf"):
            console.ftp.sendcmd(f"SITE CHMOD 0755 {name}")
        if hashlib.sha256(console.read(name)).digest() != hashlib.sha256(data).digest():
            sys.exit(f"{name} is not what was sent")
    print(f"{title.name}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB, every byte compared")


def copy(console, paths):
    """Models into the app's folder. A file gets its name when it is complete, so that the app never lists half of one."""
    for path in map(pathlib.Path, paths):
        path = path.resolve()
        # model.gguf last: it makes a folder of pieces a model.
        files = sorted((p for p in path.rglob("*") if p.is_file()), key=lambda p: (p.name == "model.gguf", p)) if path.is_dir() else [path]
        if not files or not files[0].is_file():
            sys.exit(f"nothing to copy in {path}")
        for file in files:
            name, size = f"{HOME}/models/{file.relative_to(path.parent).as_posix()}", file.stat().st_size
            for folder in reversed(pathlib.PurePosixPath(name).parents[:-2]):
                try:
                    console.ftp.mkd(str(folder))
                except ftplib.error_perm:
                    pass  # it is there
            try:
                there = console.ftp.size(name)
            except ftplib.error_perm:
                there = None
            if there != size:
                start = time.time()
                with open(file, "rb") as f:
                    console.ftp.storbinary("STOR " + name + ".part", f, 1 << 20)
                if (sent := console.ftp.size(name + ".part")) != size:
                    sys.exit(f"{name}: {sent} of {size} bytes arrived. Is the drive full?")
                if there is not None:
                    console.ftp.delete(name)
                console.ftp.rename(name + ".part", name)
                print(f"{name}: {size / 1e6:.0f} MB, {size / 1e6 / max(time.time() - start, 0.001):.0f} MB/s", flush=True)
            else:
                print(f"{name}: already there", flush=True)


def wait_for_title(console, title, wait=60.0):
    """A title that is new on this console starts only once its scanner has registered it in /user/app."""
    end = time.time() + wait
    while title not in console.names("/user/app"):
        if time.time() > end:
            sys.exit(f"{title} was sent, but the console has not registered it after {wait:.0f} s: "
                     "does its homebrew loader mount /data/homebrew?")
        time.sleep(1)
    time.sleep(3)


def launch(console, payload):
    with socket.create_connection((console.host, int(os.environ.get("PS5_PORT", 9021))), 5) as s:
        s.sendall(pathlib.Path(payload).read_bytes())
        s.shutdown(socket.SHUT_WR)
        s.settimeout(15)
        answer = b""
        try:
            while part := s.recv(4096):
                answer += part
        except TimeoutError:
            pass
    print(answer.decode("utf-8", "replace").strip())


def end(console):
    if console.ask("quit", wait=30):
        time.sleep(6)  # the system takes a moment to end it
        print("ended")
    else:
        print("the app did not answer: it is not running")


def main():
    args = sys.argv[1:]
    known = "deploy copy launch quit cycle press screenshot say load unload log key report pace search fetch bench-write bench-log".split()
    if args and args[0] in known and os.environ.get("PS5_HOST"):
        args.insert(0, os.environ["PS5_HOST"])
    if len(args) < 2 or args[1] not in known:
        sys.exit(__doc__)
    console, command, rest = Console(args[0]), args[1], args[2:]
    if command in ("deploy", "copy", "launch", "cycle", "press", "screenshot", "say", "load", "key", "search", "fetch", "bench-write", "bench-log") and not rest:
        sys.exit(__doc__)
    taken = True
    if command == "deploy":
        deploy(console, rest[0])
    elif command == "copy":
        copy(console, rest)
    elif command == "launch":
        launch(console, rest[0])
    elif command == "quit":
        end(console)
    elif command == "cycle":
        end(console)
        deploy(console, rest[0])
        title = pathlib.Path(rest[0]).resolve()
        wait_for_title(console, title.name)
        launch(console, title.parent.parent / f"launch-{title.name}.elf")
    elif command == "press":
        for button in rest:
            if button not in BUTTONS:
                sys.exit(f"no button {button}: one of {' '.join(BUTTONS)}")
            taken = taken and console.ask("press", button)
            time.sleep(0.35)
    elif command == "screenshot":
        try:
            console.ftp.delete(f"{HOME}/screen.bmp")  # an older one
        except ftplib.error_perm:
            pass
        taken = console.ask("screenshot")
        picture = b""
        for _ in range(20 if taken else 0):  # its header says how long it is, and a busy drive takes a while
            time.sleep(1.5)
            try:
                picture = console.read(f"{HOME}/screen.bmp")
            except ftplib.error_perm:
                continue
            if len(picture) > 6 and len(picture) >= int.from_bytes(picture[2:6], "little"):
                break
        if taken:
            pathlib.Path(rest[0]).write_bytes(picture)
    elif command == "log":
        print(console.read(f"{HOME}/{rest[0] if rest else 'app.log'}").decode("utf-8", "replace"))
    elif command == "key":
        file = os.open(rest[0], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(file, "wb") as f:
            f.write(console.read(f"{HOME}/api-key"))
        print(f"saved in {rest[0]}")
    elif command in ("say", "load", "search", "fetch", "bench-write", "bench-log"):
        taken = console.ask(command, " ".join(rest))
    else:
        taken = console.ask({"report": "debug-report"}.get(command, command))
    if not taken:
        sys.exit("the app did not answer: is it running?")


if __name__ == "__main__":
    main()
