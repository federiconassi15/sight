"""Start Sight, keep it up to date and go back when a new version fails.

It stays in the background while Sight runs. It uses only the standard library and no
other project file, because it has to work when a new version does not. Its notes are in
.git/sight, so it never touches calibration, faces, settings or models.
"""

import fcntl
import json
import os
import select
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from time import monotonic

ORIGINS = (
    "https://github.com/federiconassi15/sight",
    "git@github.com:federiconassi15/sight",
)
BRANCH = "refs/heads/main"
TRACKED = "refs/remotes/origin/main"
HEALTHY = 60  # Seconds of pictures with working networks that prove a version.
FIRST = 180  # Longest wait for the first good picture, networks load slowly.
SILENT = 60  # Longest break after that.
TRIES = 3  # Starts of a version that never got far enough to be judged.
EXCUSES = 3  # Failures forgiven because the old version did not work either.
SETTINGS = ("-c", "core.fsync=all", "-c", "gc.auto=0")
LOOK, FETCH, PREPARE = 4, 20, 3600  # Time limits in seconds.
# When one of these differs, going back also repeats the installation step.
SETUP = {
    "update.sh",
    "gpu.sh",
    "install.sh",
    "extras.py",
    "prepare_gpu.py",
    "acceleration.py",
    "vocabulary.py",
    "things.txt",
}
SELF = Path(__file__).read_bytes()


class Trouble(Exception):
    """A reason to leave the files as they are."""


def say(*text):
    try:
        print("Sight:", *text, flush=True)
    except OSError:
        pass  # The terminal was closed.


def save(path, data):
    """Replace a file so that a power cut leaves the old or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".new")
    with temp.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)
    sync_folder(path.parent)


def sync_folder(path):
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def end_group(child):
    for sign in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sign)
        except ProcessLookupError:
            break
        try:
            child.wait(3)
        except subprocess.TimeoutExpired:
            pass
    child.wait()
    for pipe in (child.stdin, child.stdout, child.stderr):
        if pipe:
            pipe.close()


class Checkout:
    """The git side. Only ever moves main between commits that origin has."""

    def __init__(self, root):
        self.root = Path(root)
        self.notes = self.root / ".git" / "sight"
        self.journal = self.notes / "switching"
        self.busy = self.notes / "busy"
        self.lock = None
        try:
            self.state = json.loads((self.notes / "state").read_text())
        except (OSError, ValueError):
            self.state = {}
        if not isinstance(self.state, dict):
            self.state = {}

    def remember(self, **values):
        new = {**self.state, **values}
        new = {k: v for k, v in new.items() if v is not None}
        if new != self.state:
            self.state = new
            save(self.notes / "state", json.dumps(new, indent=1).encode())

    def take_lock(self):
        """Held until this program and every git it started are gone."""
        if not (self.root / ".git").is_dir():
            raise Trouble("this is not a plain clone")
        self.notes.mkdir(exist_ok=True)
        self.lock = (self.notes / "lock").open("w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Trouble("another Sight is running") from exc

    def run(self, *args, limit=15, data=None):
        """Exit code and output of one git command, never asking for a password."""
        # These would lead git to another repository.
        moved = {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"}
        env = {k: v for k, v in os.environ.items() if k not in moved}
        env.update(
            GIT_TERMINAL_PROMPT="0",
            GIT_ASKPASS="true",
            GIT_OPTIONAL_LOCKS="0",
            SSH_ASKPASS_REQUIRE="never",
            LC_ALL="C",
        )
        try:
            # A session of its own keeps Ctrl+C from stopping git halfway.
            child = subprocess.Popen(
                ["git", *SETTINGS, *args],
                cwd=self.root,
                env=env,
                stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                pass_fds=[self.lock.fileno()] if self.lock else [],
            )
        except OSError as exc:
            raise Trouble(f"git cannot start, {exc}") from exc
        try:
            out, error = child.communicate(data, limit)
        except subprocess.TimeoutExpired as exc:
            end_group(child)
            raise Trouble(f"git {args[0]} took too long") from exc
        self.error = os.fsdecode(error).strip()
        return child.returncode, out

    def git(self, *args, **options):
        code, out = self.run(*args, **options)
        if code:
            raise Trouble(f"git {args[0]} failed, {self.error[-160:] or code}")
        return os.fsdecode(out).strip()

    def on_main(self):
        # Git itself cannot tell when a power cut damaged the branch.
        text = (self.root / ".git" / "HEAD").read_text()
        return text.strip() == "ref: " + BRANCH

    def head(self):
        return self.git("rev-parse", "--verify", BRANCH + "^{commit}")

    def contains(self, commit, older):
        """Whether older is part of the history of commit. Unknown counts as no."""
        return self.run("merge-base", "--is-ancestor", older, commit)[0] == 0

    def guard(self):
        """Raise unless this is an untouched main checkout of the real origin."""
        folder = self.root / ".git"
        unfinished = ("MERGE_HEAD", "rebase-merge", "rebase-apply", "CHERRY_PICK_HEAD")
        if (
            not self.on_main()
            or any((folder / name).exists() for name in unfinished)
            or self.git("status", "--porcelain", "--untracked-files=no")
            # Files that git was told to ignore changes in.
            or any(v[:1] != "H" for v in self.git("ls-files", "-v").splitlines())
        ):
            raise Trouble("Need clean main checkout")
        url = self.git("config", "--get", "remote.origin.url")
        if url.removesuffix("/").removesuffix(".git").lower() not in ORIGINS:
            raise Trouble("Check origin URL")

    def newer(self, limit=LOOK):
        """Newest commit of origin, or None when there is nothing to do."""
        self.guard()
        row = self.git("ls-remote", "origin", BRANCH, limit=limit).split()
        if len(row) != 2 or row[1] != BRANCH:
            raise Trouble("origin has no main")
        tip, head = row[0], self.head()
        if tip == head or self.contains(head, tip):
            return None
        if tip == self.state.get("bad"):
            raise Trouble("Newest version failed here   Waiting for the next")
        return tip

    def fetch(self, tip):
        """Download without changing any project file."""
        head = self.head()
        save(self.busy, b"fetch")
        self.git("fetch", "--no-tags", "origin", BRANCH, limit=FETCH)
        os.sync()
        self.busy.unlink(missing_ok=True)
        if self.git("rev-parse", TRACKED) != tip:
            raise Trouble("origin changed meanwhile")
        if not self.contains(tip, head):
            raise Trouble("main has commits that origin does not have")

    # Moving the files.

    def changes(self, old, new):
        out = self.git("diff-tree", "-r", "--no-renames", "--raw", "-z", old, new)
        parts = out.strip("\0").split("\0") if out else []
        rows = []
        for info, path in zip(parts[::2], parts[1::2]):
            before, after, a, b, _ = info.lstrip(":").split()
            if not {before, after} <= {"100644", "100755", "000000"} or "\n" in path:
                raise Trouble(f"{path} is not a plain file")
            gone = "000000"
            rows.append(
                (path, None if before == gone else a, None if after == gone else b)
                + (after,)
            )
        return rows

    def untouched(self, rows):
        """Raise if a file is neither the old nor the new version."""
        there = []
        for path, *_ in rows:
            file = self.root / path
            for folder in list(file.parents)[: len(Path(path).parts) - 1]:
                if folder.is_symlink() or folder.exists() and not folder.is_dir():
                    raise Trouble(f"{folder.name} is in the way")
            if file.is_symlink() or file.exists() and not file.is_file():
                raise Trouble(f"{path} is in the way")
            if file.exists():
                there.append(path)
            if file.parent.is_dir() and not os.access(file.parent, os.W_OK):
                raise Trouble(f"{path} cannot be written")
        names = "".join(path + "\n" for path in there)
        found = self.git("hash-object", "--stdin-paths", data=os.fsencode(names))
        found = dict(zip(there, found.split()))
        for path, old, new, _ in rows:
            if found.get(path) not in (old, new):
                raise Trouble(f"{path} was changed by hand")

    def switch(self, old, new, why):
        """Move main and its files. Every step can be repeated after a power cut."""
        if (self.root / ".git" / "index.lock").exists():
            raise Trouble("git is busy")
        rows = self.changes(old, new)
        self.untouched(rows)
        stage = self.notes / "files"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        for i, (path, _, blob, mode) in enumerate(rows):
            if blob is None:
                continue
            code, data = self.run("cat-file", "--filters", f"{new}:{path}")
            if code:
                raise Trouble(f"cannot read {path}, {self.error[-160:]}")
            with (stage / str(i)).open("wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
                allowed = 0o777 if mode == "100755" else 0o666
                os.fchmod(file.fileno(), allowed & ~UMASK)
        save(self.notes / "starter.py", SELF)
        save(self.journal, json.dumps({"from": old, "to": new}).encode())
        for i, (path, _, blob, _) in enumerate(rows):
            file = self.root / path
            if blob is None:
                file.unlink(missing_ok=True)
                self.drop_empty(file.parent)
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / str(i), file)
            # Compiled copies are compared by second and size only.
            for old_code in (file.parent / "__pycache__").glob(file.stem + ".*.pyc"):
                old_code.unlink(missing_ok=True)
        self.git("read-tree", new)
        if self.head() != new:
            self.git("update-ref", "-m", "sight: " + why, BRANCH, new, old)
        self.run("update-index", "-q", "--refresh")
        os.sync()
        self.journal.unlink()
        sync_folder(self.notes)
        shutil.rmtree(stage, ignore_errors=True)

    def drop_empty(self, folder):
        while folder != self.root:
            try:
                folder.rmdir()
            except OSError:
                return
            folder = folder.parent

    def repair(self):
        """Finish a switch that was cut off. Leaves everything alone when in doubt."""
        if self.busy.exists() or self.journal.exists():
            self.drop_locks()
        if not self.journal.exists():
            self.busy.unlink(missing_ok=True)
            return
        try:
            plan = json.loads(self.journal.read_text())
            old, new = plan["from"], plan["to"]
        except (ValueError, KeyError, TypeError):
            self.journal.unlink()
            return
        if not self.on_main():
            self.journal.unlink()
            return
        file = self.root / ".git" / BRANCH
        if file.is_file() and not file.read_bytes().strip(b"\0\n "):
            save(file, new.encode() + b"\n")  # The cut left it empty.
        if self.head() not in (old, new):
            self.journal.unlink()  # Somebody moved on by hand.
            return
        staged = {
            self.run("diff-index", "--cached", "--quiet", c)[0] for c in (old, new)
        }
        if staged == {128}:
            # The cut left the list of files unreadable. It is written again below.
            (self.root / ".git" / "index").replace(self.notes / "damaged-index")
        elif 0 not in staged:
            raise Trouble("an update was cut off and files were added since")
        say("finishing the change that was cut off")
        self.switch(old, new, "finish an interrupted change")

    def drop_locks(self):
        """Remove locks that a git of ours left behind when the power went."""
        for name in Path("/proc").glob("[0-9]*/comm"):
            try:
                if name.read_text().strip().startswith("git"):
                    return
            except OSError:
                pass
        marks = [p.stat().st_mtime for p in (self.busy, self.journal) if p.exists()]
        folder = self.root / ".git"
        for name in ("index", "HEAD", "packed-refs", "shallow", BRANCH, TRACKED):
            lock = folder / (name + ".lock")
            if lock.is_file() and lock.stat().st_mtime >= min(marks) - 1:
                lock.unlink()


class Keeper(Checkout):
    """Decides which version runs and watches it."""

    def __init__(self, root, argv=()):
        super().__init__(root)
        self.argv = list(argv)
        self.stopped = False
        self.child = None
        self.again = True  # Whether Sight should run (once more) right now.
        self.fled = None
        self.note = ""

    def refuge(self, head):
        """The version to return to when this one fails, None for a proven one."""
        if head == self.state.get("good"):
            return None
        for name in ("good", "before"):
            commit = self.state.get(name)
            if commit and commit != head and self.contains(head, commit):
                # Commits made here must never disappear from main.
                return commit if self.contains(TRACKED, head) else None
        return None

    def update(self):
        """Move to the newest version. Returns whether anything changed."""
        try:
            tip = self.newer()
            if tip is None:
                return False
            say("downloading a new version")
            self.fetch(tip)
            head = self.head()
            self.remember(before=head, prepare=tip, tries=None)
            self.switch(head, tip, "update")
        except Trouble as exc:
            say("no update,", exc)
            return False
        return True

    def back(self, head, refuge, why, blame=True):
        """Return to a version that worked. False when it is safer to stay."""
        try:
            self.guard()
            say(f"version {head[:9]} failed, {why}. Going back to {refuge[:9]}")
            setup = {path for path, *_ in self.changes(head, refuge)} & SETUP
            self.remember(
                bad=head if blame else self.state.get("bad"),
                prepare=refuge if setup else None,
                tries=None,
            )
            self.switch(head, refuge, "go back, " + why)
        except Trouble as exc:
            say("staying on this version,", exc)
            return False
        self.fled = head if blame else None
        self.note = "New version failed   Back to the last good one"
        return True

    def prepare(self, forward):
        """Install what this version needs, as the Update button always did."""
        if forward:
            # The next start depends on these two files.
            code, out = self.step(["bash", "run.sh", "--probe"], 30, subprocess.PIPE)
            if code or out.strip() != b"ready":
                return False
        say("installing. This can take minutes when a network has to be rebuilt")
        gpu = ["--gpu"] if "--gpu" in self.argv else []
        return self.step(["bash", "update.sh", "--prepare", *gpu], PREPARE)[0] == 0

    def step(self, command, limit, out=None):
        env = {
            **os.environ,
            "SIGHT_UNATTENDED": "1",
            "PIP_NO_INPUT": "1",
            "PIP_DEFAULT_TIMEOUT": "8",
            "PIP_RETRIES": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        }
        child = subprocess.Popen(
            command,
            cwd=self.root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            start_new_session=True,
            pass_fds=[self.lock.fileno()] if self.lock else [],
        )
        end = monotonic() + limit
        while child.poll() is None:
            if self.stopped or monotonic() > end:
                end_group(child)
                return 1, b""
            try:
                child.wait(0.3)
            except subprocess.TimeoutExpired:
                pass
        if not out:
            return child.returncode, b""
        with child.stdout:
            return child.returncode, child.stdout.read()

    def online(self):
        try:
            return bool(self.git("ls-remote", "origin", BRANCH, limit=LOOK))
        except Trouble:
            return False

    def camera_missing(self):
        """No camera is plugged in, which no version can change."""
        source = "auto"
        for i, word in enumerate(self.argv):
            if word == "--camera" and i + 1 < len(self.argv):
                source = self.argv[i + 1]
            elif word.startswith("--camera="):
                source = word.split("=", 1)[1]
        if source != "auto" and not source.isdigit() and not source.startswith("/dev/"):
            return False
        return not any(Path("/dev").glob("video*"))

    def approve(self, head):
        """Note the version as working, unless files were edited meanwhile."""
        if self.state.get("good") == head:
            return
        try:
            self.guard()
            if self.head() != head:
                raise Trouble("main was moved")
            bad = self.state.get("bad")
            if bad and self.contains(head, bad):
                bad = None
            self.remember(good=head, bad=bad, before=None, tries=None)
        except (Trouble, OSError) as exc:
            say("this version is not noted as working,", exc)

    def on_signal(self, number, _):
        self.stopped = True
        # Ctrl+C already reaches the window from the terminal.
        if number != signal.SIGINT and self.child and self.child.poll() is None:
            self.child.send_signal(number)

    def watch(self, head, refuge):
        """Run Sight. Returns the outcome, its exit code and whether it ever worked."""
        # Only a version that once ran with all networks can ask this of the next one.
        strict = refuge == self.state.get("good")
        ear, mouth = os.pipe()
        env = {**os.environ, "SIGHT_BEAT_FD": str(mouth), "SIGHT_NOTE": self.note}
        self.note = ""
        self.child = child = subprocess.Popen(
            [sys.executable, "sight.py", *self.argv],
            cwd=self.root,
            env=env,
            pass_fds=[mouth],
        )
        os.close(mouth)
        last = monotonic()
        streak, worked, approved, blind = 0, False, False, False
        why, bye = "", b""
        while True:
            if select.select([ear], [], [], 1)[0]:
                beats = os.read(ear, 256)
                if not beats:
                    # Usually it is ending. Without beats it cannot be judged.
                    self.lives(child, 20)
                    break
                if b"+" in beats:
                    last, worked = monotonic(), True
                elif b"." in beats and not strict:
                    last = monotonic()
                if beats[-1:] in (b"q", b"r"):
                    # The user ended it. Whatever happens now is not a failure.
                    bye = beats[-1:]
                    if self.lives(child, 20):
                        self.finish(child)
                    break
                blind = beats.endswith(b"c")
                streak = 0 if b"." in beats else streak + beats.count(b"+")
            elif child.poll() is not None:
                break
            if streak >= HEALTHY and not approved:
                approved, refuge = True, None
                self.approve(head)
            if blind and self.camera_missing():
                last = monotonic()
            if refuge and monotonic() - last > (SILENT if worked else FIRST):
                try:
                    self.guard()
                except Trouble as exc:
                    say("no working picture, but staying,", exc)
                    refuge = None
                    continue
                why = "it shows no working picture"
                self.finish(child)
                break
        os.close(ear)
        code = child.wait()
        self.child = None
        if bye == b"r" and not self.stopped:
            outcome = "restart"
        elif self.stopped or bye or code == 0 and not why:
            outcome = "quit"
        else:
            outcome = "worked before" if approved else why or f"it ended with {code}"
        # Starts without a camera or cut short by the user say nothing.
        if outcome == "quit" and (worked or blind and self.camera_missing()):
            self.remember(tries=None)
        return outcome, code, worked

    @staticmethod
    def lives(child, limit):
        try:
            child.wait(limit)
        except subprocess.TimeoutExpired:
            return True
        return False

    @staticmethod
    def finish(child):
        """End our own window, politely first so that it restores the camera."""
        for sign, limit in ((signal.SIGINT, 8), (signal.SIGTERM, 3)):
            child.send_signal(sign)
            try:
                child.wait(limit)
                return
            except subprocess.TimeoutExpired:
                pass
        child.kill()

    def go(self):
        """Every round ends, goes back once or follows a click on Update."""
        self.update()
        while not self.stopped:
            head = self.head()
            refuge = self.refuge(head)
            if refuge:
                tries = self.state.get("tries", [head, 0])
                count = tries[1] if tries[0] == head else 0
                known = head == self.state.get("bad")
                if known or count >= TRIES:
                    why = "it failed before" if known else "it never ran properly"
                    if self.back(head, refuge, why):
                        continue
                    refuge = None
                else:
                    self.remember(tries=[head, count + 1])
            if self.state.get("prepare") == head:
                fine = self.prepare(forward=refuge is not None)
                if self.stopped:
                    self.remember(tries=None)
                    break
                self.remember(prepare=None)
                if not fine:
                    # Without internet a failed download is not its fault.
                    if refuge and self.back(
                        head, refuge, "it could not be installed", self.online()
                    ):
                        continue
                    say("the installation was not complete, starting anyway")
            self.again = False
            outcome, code, worked = self.watch(head, refuge)
            if outcome == "restart":
                self.again = True
                if self.update() or worked:
                    continue
                return 0
            if outcome in ("quit", "worked before"):
                self.excuse(worked)
                return code if outcome == "worked before" else 0
            if refuge and self.back(head, refuge, outcome):
                self.again = True
                continue
            self.excuse(worked)
            return code or 1
        return 130

    def excuse(self, worked):
        """When the old version does not work either, the new one was not at fault."""
        if self.fled and not worked:
            old = self.state.get("excuses", [self.fled, 0])
            count = old[1] + 1 if old[0] == self.fled else 1
            if count <= EXCUSES:
                self.remember(bad=None, excuses=[self.fled, count])


def look():
    """For the Update button. Says restart when starter.py has something to install."""
    try:
        return "restart" if Keeper(Path.cwd()).newer(20) else "Already up to date"
    except Trouble as exc:
        return str(exc)[:65]


def switched_off(argv):
    value = os.environ.get("SIGHT_UPDATE", "1").strip().lower()
    return "--no-update" in argv or value in ("0", "off", "no", "false")


def main(argv):
    if argv == ["--probe"]:
        print("ready")
        return 0
    plain = [sys.executable, "sight.py", *(a for a in argv if a != "--no-update")]
    alone = {"--check", "-h", "--help"} & {a.split("=")[0] for a in argv}
    screen = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if not alone:
        keeper = Keeper(Path.cwd(), plain[2:])
        try:
            keeper.take_lock()
            keeper.repair()
            if screen and not switched_off(argv):
                for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(number, keeper.on_signal)
                return keeper.go()
        except (Trouble, OSError, ValueError) as exc:
            if keeper.stopped or not keeper.again:
                say(exc)
                return 1
            say("starting without updates,", exc)
    os.execv(sys.executable, plain)


UMASK = os.umask(0)
os.umask(UMASK)

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
