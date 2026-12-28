"""Updating at start and going back, with throwaway repositories and a fake Sight."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import starter
from starter import Keeper, Trouble

HERE = Path(__file__).resolve().parent
URL = "https://github.com/federiconassi15/sight"

# Stands in for sight.py. The first word says what this version does.
FAKE = """
import os, sys, time
sys.stderr = open(os.devnull, "w")
fd = int(os.environ["SIGHT_BEAT_FD"])
with open(os.environ["RUNS"], "a") as log: log.write("{name}\\n")
def beat(text): os.write(fd, text)
def end(text): beat(text); sys.exit()
{body}
"""
WORKS = 'beat(b"+++"); time.sleep(0.1); end(b"q")'
QUITS = 'beat(b"+"); time.sleep(0.1); end(b"q")'
CRASHES = 'raise SystemExit("broken")'
HANGS = "time.sleep(60)"
NO_NETWORKS = """
while True: beat(b"."); time.sleep(0.05)
"""
NO_CAMERA = """
for _ in range(10): beat(b"c"); time.sleep(0.05)
end(b"q")
"""
UPDATE = 'echo "prepare $*" >>"$RUNS"\n'


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        config = self.folder / ".gitconfig"
        self.origin = self.folder / "origin"
        self.runs = self.folder / "runs"
        # The real address leads to the folder, so nothing goes over the network.
        config.write_text(
            f'[url "{self.origin}"]\n insteadOf = {URL}\n'
            "[user]\n name = Test\n email = test@example.com\n"
        )
        env = {
            "GIT_CONFIG_GLOBAL": str(config),
            "GIT_CONFIG_NOSYSTEM": "1",
            "HOME": str(self.folder),
            "RUNS": str(self.runs),
            "DISPLAY": ":0",
            "SIGHT_UPDATE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for change in (
            patch.dict(os.environ, env),
            patch.multiple(starter, HEALTHY=3, FIRST=1.2, SILENT=1.2, SETTINGS=()),
            patch.object(starter, "say"),
            patch.object(starter.os, "sync"),
            patch.object(starter.os, "fsync"),
            patch.object(Keeper, "camera_missing", return_value=False),
        ):
            change.start()
            self.addCleanup(change.stop)
        self.origin.mkdir()
        self.sh("init", "-q", at=self.origin)
        self.sh("symbolic-ref", "HEAD", "refs/heads/main", at=self.origin)
        self.a = self.version("A", WORKS, extra="one\n")
        self.home = self.folder / "sight"
        self.sh("clone", "-q", URL, str(self.home), at=self.folder)

    def sh(self, *args, at=None):
        done = subprocess.run(
            ["git", *args],
            cwd=at or self.home,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def version(self, name, body, **files):
        """Commit a version to origin."""
        text = FAKE.format(name=name, body=body)
        (self.origin / "sight.py").write_text(text)
        (self.origin / "starter.py").write_bytes(starter.SELF)
        (self.origin / "run.sh").write_text('[[ "$1" == --probe ]] && echo ready\n')
        (self.origin / "update.sh").write_text(files.pop("update", UPDATE))
        for file, content in files.items():
            path = self.origin / f"{file}.txt"
            if content is None:
                path.unlink()
            else:
                path.write_text(content)
        self.sh("add", "-A", at=self.origin)
        self.sh("commit", "-q", "-m", name, at=self.origin)
        return self.sh("rev-parse", "HEAD", at=self.origin)

    def start(self, *argv):
        """One start of Sight. Returns the exit code and what ran."""
        self.runs.write_text("")
        keeper = Keeper(self.home, argv)
        keeper.take_lock()
        self.addCleanup(keeper.lock.close)
        try:
            keeper.repair()
            code = keeper.go()
        finally:
            keeper.lock.close()
        return code, self.runs.read_text().split("\n")[:-1]

    def state(self):
        path = self.home / ".git/sight/state"
        return json.loads(path.read_text()) if path.exists() else {}

    def check_clean(self, commit):
        self.assertEqual(self.sh("rev-parse", "HEAD"), commit)
        self.assertEqual(self.sh("symbolic-ref", "HEAD"), "refs/heads/main")
        self.assertEqual(self.sh("status", "--porcelain"), "")
        self.assertFalse((self.home / ".git/sight/switching").exists())


class UpdateTests(Case):
    def test_good_version_is_noted_and_updated(self):
        self.assertEqual(self.start(), (0, ["A"]))
        self.assertEqual(self.state()["good"], self.a)
        b = self.version("B", WORKS, extra=None, other="new\n")
        self.assertEqual(self.start("--gpu"), (0, ["prepare --prepare --gpu", "B"]))
        self.check_clean(b)
        self.assertFalse((self.home / "extra.txt").exists())
        self.assertEqual((self.home / "other.txt").read_text(), "new\n")
        self.assertEqual(self.state(), {"good": b})
        self.assertEqual(self.start(), (0, ["B"]))

    def test_failed_version_goes_back_and_waits_for_a_newer_one(self):
        self.start()
        for name, body in zip("BCD", (CRASHES, HANGS, NO_NETWORKS)):
            with self.subTest(name):
                b = self.version(name, body, other=body)
                code, ran = self.start()
                self.assertEqual((code, ran[-1]), (0, "A"))
                self.assertEqual(len(ran), 3)
                self.check_clean(self.a)
                self.assertEqual(self.state()["bad"], b)
                self.assertFalse((self.home / "other.txt").exists())
                # Not tried again.
                self.assertEqual(self.start(), (0, ["A"]))
        c = self.version("E", WORKS)
        self.assertEqual(self.start()[1], ["prepare --prepare", "E"])
        self.check_clean(c)
        self.assertEqual(self.state(), {"good": c})

    def test_failed_installation(self):
        self.start()
        b = self.version("B", WORKS, update="exit 3\n")
        code, ran = self.start()
        # The step differs, so the old one runs again.
        self.assertEqual((code, ran), (0, ["prepare --prepare", "A"]))
        self.assertEqual(self.state()["bad"], b)

    def test_failed_download_during_installation_is_forgiven(self):
        self.start()
        self.version("B", WORKS, update="exit 3\n")
        with patch.object(Keeper, "online", return_value=False):
            self.start()
        self.assertNotIn("bad", self.state())
        self.check_clean(self.a)

    def test_broken_start_script_goes_back(self):
        self.start()
        self.version("B", WORKS)
        (self.origin / "run.sh").write_text("exit 1\n")
        self.sh("commit", "-qam", "B2", at=self.origin)
        self.assertEqual(self.start()[1], ["A"])
        self.check_clean(self.a)

    def test_no_loop_when_both_versions_fail(self):
        self.start()
        self.version("B", CRASHES)
        # The machine is at fault: the old version stops working too.
        broken = self.folder / "false"
        broken.write_text("#!/bin/sh\nexit 4\n")
        broken.chmod(0o755)
        with patch.object(starter.sys, "executable", str(broken)):
            for turn in range(5):
                self.assertEqual(self.start()[0], 4)
                self.check_clean(self.a)
                self.assertEqual("bad" in self.state(), turn >= 3, turn)

    def test_early_quit_and_crash_at_the_end_are_no_failure(self):
        self.start()
        b = self.version("B", 'beat(b"+q"); os.abort()')
        for _ in range(5):
            self.assertEqual(self.start()[0], 0)
            self.check_clean(b)
        self.assertEqual(self.state()["good"], self.a)

    def test_machine_that_dies_with_the_new_version(self):
        self.start()
        b = self.version("B", QUITS)
        for _ in range(starter.TRIES):
            with (
                patch.object(Keeper, "watch", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.start()
            self.check_clean(b)
        self.assertEqual(self.start()[1][-1], "A")
        self.assertEqual(self.state()["bad"], b)

    def test_missing_camera_is_not_judged(self):
        self.start()
        b = self.version("B", NO_CAMERA)
        with (
            patch.object(Keeper, "camera_missing", return_value=True),
            patch.object(starter, "FIRST", 0.3),
        ):
            for _ in range(5):
                self.assertEqual(self.start()[1][-1], "B")
        self.check_clean(b)

    def test_unproven_old_version_expects_only_a_running_window(self):
        self.version("B", "exec('for i in range(40): beat(b\".\"); time.sleep(.05)')")
        self.assertEqual(self.start(), (0, ["prepare --prepare", "B"]))

    def test_click_on_update(self):
        body = f"""
os.chdir({str(self.home)!r})
import starter
beat(b"+")
if starter.look() == "restart": end(b"r")
beat(b"++"); time.sleep(0.1); end(b"q")
"""
        self.version("B", body)
        self.start()
        keeper = Keeper(self.home)
        update = keeper.update
        made = []

        def late():
            # The first look finds nothing, then a version appears.
            result = update()
            if not made:
                made.append(self.version("C", body, other="c"))
            return result

        self.runs.write_text("")
        with patch.object(keeper, "update", late):
            self.assertEqual(keeper.go(), 0)
        self.assertEqual(
            self.runs.read_text().split(), ["B", "prepare", "--prepare", "C"]
        )
        self.check_clean(made[0])

    def test_restart_without_news_ends(self):
        self.version("B", 'end(b"r")')
        self.assertEqual(self.start(), (0, ["prepare --prepare", "B"]))

    def test_closing_the_terminal(self):
        self.start()
        b = self.version("B", 'beat(b"+"); time.sleep(30)')
        keeper = Keeper(self.home)
        timer = threading.Timer(1.5, keeper.on_signal, (signal.SIGTERM, None))
        timer.start()
        self.addCleanup(timer.cancel)
        self.assertEqual(keeper.go(), 0)
        self.check_clean(b)
        self.assertNotIn("bad", self.state())


class GuardTests(Case):
    def refuse(self, words):
        self.version("B", WORKS, other="b")
        before = self.sh("rev-parse", "HEAD"), self.sh("status", "--porcelain")
        keeper = Keeper(self.home)
        with self.assertRaisesRegex(Trouble, words):
            keeper.newer()
        self.assertFalse(keeper.update())
        after = self.sh("rev-parse", "HEAD"), self.sh("status", "--porcelain")
        self.assertEqual(before, after)

    def test_dirty(self):
        (self.home / "extra.txt").write_text("mine\n")
        self.refuse("clean")
        self.assertEqual((self.home / "extra.txt").read_text(), "mine\n")

    def test_staged(self):
        (self.home / "mine.txt").write_text("mine\n")
        self.sh("add", "mine.txt")
        self.refuse("clean")

    def test_hidden_change(self):
        self.sh("update-index", "--assume-unchanged", "extra.txt")
        (self.home / "extra.txt").write_text("mine\n")
        self.refuse("clean")

    def test_other_branch(self):
        self.sh("checkout", "-q", "-b", "work")
        self.refuse("main")

    def test_detached(self):
        self.sh("checkout", "-q", "--detach")
        self.refuse("main")

    def test_wrong_origin(self):
        self.sh("remote", "set-url", "origin", str(self.origin))
        self.refuse("origin")

    def test_offline(self):
        self.origin.rename(self.folder / "gone")
        with self.assertRaisesRegex(Trouble, "ls-remote"):
            Keeper(self.home).newer()
        self.assertEqual(self.start(), (0, ["A"]))

    def test_slow_network(self):
        tool = self.folder / "bin"
        tool.mkdir()
        script = tool / "git"
        real = subprocess.check_output(["which", "git"], text=True).strip()
        script.write_text(
            f'#!/bin/bash\n[[ "$*" == *ls-remote* ]] && sleep 30\nexec {real} "$@"\n'
        )
        script.chmod(0o755)
        path = {"PATH": f"{tool}:{os.environ['PATH']}"}
        with (
            patch.dict(os.environ, path),
            patch.object(Keeper.newer, "__defaults__", (0.5,)),
        ):
            self.assertEqual(self.start(), (0, ["A"]))

    def test_own_commit(self):
        (self.home / "extra.txt").write_text("mine\n")
        self.sh("commit", "-qam", "mine")
        mine = self.sh("rev-parse", "HEAD")
        self.version("B", WORKS)
        self.assertEqual(self.start(), (0, ["A"]))
        self.check_clean(mine)

    def test_own_commit_is_never_left_behind(self):
        self.start()
        (self.home / "sight.py").write_text(FAKE.format(name="mine", body=CRASHES))
        self.sh("commit", "-qam", "mine")
        mine = self.sh("rev-parse", "HEAD")
        code, ran = self.start()
        self.assertEqual(ran, ["mine"])
        self.assertNotEqual(code, 0)
        self.check_clean(mine)

    def test_untracked_file_in_the_way(self):
        (self.home / "other.txt").write_text("mine\n")
        self.version("B", WORKS, other="theirs\n")
        self.assertEqual(self.start(), (0, ["A"]))
        self.assertEqual((self.home / "other.txt").read_text(), "mine\n")
        self.assertEqual(self.sh("rev-parse", "HEAD"), self.a)

    def test_edit_while_the_new_version_runs(self):
        self.start()
        body = f'open({str(self.home / "extra.txt")!r}, "w").write("mine"); 1 / 0'
        b = self.version("B", body)
        code, ran = self.start()
        self.assertEqual((code, ran), (1, ["prepare --prepare", "B"]))
        self.assertEqual((self.home / "extra.txt").read_text(), "mine")
        self.assertEqual(self.sh("rev-parse", "HEAD"), b)

    def test_ignored_and_untracked_files_stay(self):
        self.start()
        (self.home / "notes.txt").write_text("mine")
        (self.home / "model.pt").write_text("weights")
        self.version("B", CRASHES, other="b")
        self.start()
        self.assertEqual((self.home / "notes.txt").read_text(), "mine")
        self.assertEqual((self.home / "model.pt").read_text(), "weights")

    def test_manual_pull_still_works_after_going_back(self):
        self.start()
        b = self.version("B", CRASHES, other="b")
        self.start()
        self.check_clean(self.a)
        self.sh("pull", "-q", "--ff-only", "origin", "main")
        self.check_clean(b)
        # It is known to fail, so the next start returns once more.
        self.assertEqual(self.start()[1], ["A"])

    def test_second_window(self):
        first = Keeper(self.home)
        first.take_lock()
        with self.assertRaisesRegex(Trouble, "running"):
            Keeper(self.home).take_lock()
        first.lock.close()

    def test_worktree_is_left_alone(self):
        self.sh("worktree", "add", "-q", str(self.folder / "tree"))
        with self.assertRaisesRegex(Trouble, "clone"):
            Keeper(self.folder / "tree").take_lock()


class PowerCut(BaseException):
    pass


class PowerTests(Case):
    """Cut the power before every single step that writes something."""

    def setUp(self):
        super().setUp()
        self.spare = self.folder / "spare"

    def cut(self, step, work):
        """Run work until its given write. Returns False when it had fewer writes."""
        left = [step]

        def limited(real):
            def call(*args, **options):
                if left[0] == 0:
                    raise PowerCut
                left[0] -= 1
                return real(*args, **options)

            return call

        run = Keeper.run

        def git(self, *args, **options):
            if args[0] in ("read-tree", "update-ref", "update-index", "fetch"):
                return limited(run)(self, *args, **options)
            return run(self, *args, **options)

        with (
            patch.object(starter.os, "replace", limited(os.replace)),
            patch.object(starter, "save", limited(starter.save)),
            patch.object(starter.shutil, "rmtree", limited(starter.shutil.rmtree)),
            patch.object(Path, "unlink", limited(Path.unlink)),
            patch.object(Keeper, "run", git),
        ):
            try:
                work()
            except PowerCut:
                return True
        return False

    def reset(self):
        """The main checkout as it was before the update."""
        if not self.spare.exists():
            Keeper(self.home).remember(good=self.a)
            shutil.copytree(self.home, self.spare)
        shutil.rmtree(self.home)
        shutil.copytree(self.spare, self.home)

    def next_start(self):
        """Start without running anything. Returns the version that would run."""
        ran = []

        def watch(keeper, head, _):
            ran.append(head)
            keeper.approve(head)
            return "quit", 0, True

        with (
            patch.object(Keeper, "watch", watch),
            patch.object(Keeper, "prepare", return_value=True) as prepare,
        ):
            keeper = Keeper(self.home)
            keeper.repair()
            keeper.go()
        self.installed = prepare.called
        return ran[-1]

    def test_update(self):
        files = {"extra": None, "other": "b\n", "more": "c\n"}
        b = self.version("B", WORKS, **files)
        for step in range(99):
            self.reset()
            if not self.cut(step, Keeper(self.home).update):
                break
            with self.subTest(step=step):
                self.assertEqual(self.next_start(), b)
                self.assertTrue(self.installed)
                self.check_clean(b)
                self.assertEqual(self.state(), {"good": b})
        self.assertGreater(step, 12)

    def test_going_back(self):
        b = self.version("B", CRASHES, extra=None, other="b\n")
        Keeper(self.home).remember(good=self.a)
        Keeper(self.home).update()
        for step in range(99):
            self.reset()
            if not self.cut(step, lambda: Keeper(self.home).back(b, self.a, "test")):
                break
            with self.subTest(step=step):
                self.check_step(b)
        self.assertGreater(step, 9)

    def check_step(self, b):
        # Cut before the first note, the version simply gets another chance.
        if "bad" not in self.state():
            self.assertEqual(self.next_start(), b)
            return
        self.assertEqual(self.next_start(), self.a)
        self.check_clean(self.a)
        self.assertEqual(self.state()["bad"], b)

    def interrupted(self):
        """An update that stopped after the first of its files."""
        b = self.version("B", WORKS, extra="two\n", other="b\n")
        real, moved = os.replace, []

        def replace(source, target):
            if Path(source).parent.name == "files":
                if moved:
                    raise PowerCut
                moved.append(target)
            real(source, target)

        with patch.object(starter.os, "replace", replace):
            self.assertRaises(PowerCut, Keeper(self.home).update)
        self.assertTrue(self.sh("status", "--porcelain"))
        self.assertTrue((self.home / ".git/sight/switching").exists())
        return b

    def test_locks_and_damaged_files_after_a_cut(self):
        b = self.interrupted()
        git = self.home / ".git"
        for name in ("index.lock", "refs/heads/main.lock"):
            (git / name).write_text("")
        (git / "index").write_bytes(b"")
        (git / "refs/heads/main").write_bytes(b"\0" * 41)
        with patch.object(Path, "glob", lambda *_: iter(())):  # No other git runs.
            Keeper(self.home).repair()
        self.check_clean(b)

    def test_lock_of_a_running_git_stays(self):
        self.interrupted()
        lock = self.home / ".git/index.lock"
        lock.write_text("")
        name = self.folder / "comm"
        name.write_text("git\n")
        with (
            patch.object(Path, "glob", lambda *_: iter((name,))),
            self.assertRaisesRegex(Trouble, "busy"),
        ):
            Keeper(self.home).repair()
        self.assertTrue(lock.exists())

    def test_edit_after_a_cut_is_kept(self):
        self.interrupted()
        (self.home / "extra.txt").write_text("mine\n")
        with self.assertRaisesRegex(Trouble, "by hand"):
            Keeper(self.home).repair()
        self.assertEqual((self.home / "extra.txt").read_text(), "mine\n")

    def test_commit_after_a_cut_is_kept(self):
        self.interrupted()
        self.sh("commit", "-qam", "mine")
        mine = self.sh("rev-parse", "HEAD")
        Keeper(self.home).repair()
        self.assertEqual(self.sh("rev-parse", "HEAD"), mine)

    def test_damaged_notes(self):
        self.start()
        (self.home / ".git/sight/state").write_text("{")
        (self.home / ".git/sight/switching").write_text("")
        self.assertEqual(self.start(), (0, ["A"]))
        self.assertEqual(self.state()["good"], self.a)


class ScriptTests(Case):
    """The real start script with the real starter.py."""

    def setUp(self):
        super().setUp()
        self.scripts = {
            name: (HERE / name).read_text() for name in ("run.sh", "update.sh")
        }
        tools = self.folder / "venv"
        tools.mkdir()
        python = tools / "python"
        # Everything of the installation step is faked by its name.
        python.write_text(
            f"#!/bin/bash\n"
            f'case "$1" in -m|extras.py) echo "$*" >>"$RUNS";;\n'
            f'*) exec {sys.executable} "$@";; esac\n'
        )
        python.chmod(0o755)
        self.python = python

    def publish(self, name, body, **files):
        for script, text in self.scripts.items():
            (self.origin / script).write_text(text)
        (self.origin / "gpu.sh").write_text('echo "gpu.sh" >>"$RUNS"\n')
        (self.origin / ".gitignore").write_text(".venv/\n__pycache__/\n")
        text = FAKE.format(name=name, body=body)
        (self.origin / "sight.py").write_text(
            text.replace("fd = int", 'fd = "SIGHT_BEAT_FD" in os.environ and int')
        )
        for file, content in files.items():
            (self.origin / file).write_text(content)
        self.sh("add", "-A", at=self.origin)
        self.sh("commit", "-q", "-m", name, at=self.origin)
        return self.sh("rev-parse", "HEAD", at=self.origin)

    def launch(self, *argv, **env):
        self.runs.write_text("")
        venv = self.home / ".venv/bin"
        venv.mkdir(parents=True, exist_ok=True)
        if not (venv / "python").exists():
            (venv / "python").symlink_to(self.python)
        done = subprocess.run(
            ["bash", "run.sh", *argv],
            cwd=self.home,
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return done, self.runs.read_text().split("\n")[:-1]

    def test_from_start_script_to_going_back(self):
        a = self.publish("A2", WORKS)
        self.sh("pull", "-q", "--ff-only")
        # Off by flag and by variable.
        b = self.publish("B", CRASHES)
        self.assertEqual(self.launch("--no-update", "--fps", "30")[1], ["A2"])
        self.assertEqual(self.launch(SIGHT_UPDATE="0")[1], ["A2"])
        self.assertEqual(self.launch(DISPLAY="", WAYLAND_DISPLAY="")[1], ["A2"])
        self.check_clean(a)
        Keeper(self.home).remember(good=a)
        done, ran = self.launch()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((ran[-2:], ran[-3]), (["B", "A2"], "gpu.sh"))
        self.assertNotIn("-m unittest -q", ran)
        self.check_clean(a)
        self.assertEqual(self.state()["bad"], b)

    def test_saved_copy_finishes_a_cut_off_update(self):
        a = self.publish("A2", WORKS)
        self.sh("pull", "-q", "--ff-only")
        b = self.publish("B", QUITS, **{"starter.py": "broken("})
        keeper = Keeper(self.home)
        keeper.remember(good=a)
        with patch.object(Keeper, "head", side_effect=[a, a, a, PowerCut]):
            self.assertRaises(PowerCut, keeper.update)
        self.assertEqual((self.home / "starter.py").read_text(), "broken(")
        done, ran = self.launch()
        # B cannot start itself, which the probe notices.
        self.assertEqual((done.returncode, ran), (0, ["A2"]), done.stderr)
        self.check_clean(a)
        self.assertEqual(self.state()["bad"], b)

    def test_update_script_still_launches(self):
        self.publish("A2", WORKS)
        self.sh("pull", "-q", "--ff-only")
        self.launch()
        self.runs.write_text("")
        for argv in (["--gpu", "--resume", "--fps", "30"], ["--gpu"], []):
            done = subprocess.run(
                ["bash", "update.sh", *argv],
                cwd=self.home,
                capture_output=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
        ran = self.runs.read_text().split("\n")
        self.assertEqual([ran.count(v) for v in ("A2", "-m unittest -q")], [3, 3])


class BeatTests(unittest.TestCase):
    def test_heartbeat(self):
        from runtime import Heartbeat

        ear, mouth = os.pipe()
        self.addCleanup(os.close, ear)
        with patch.dict(os.environ, {"SIGHT_BEAT_FD": str(mouth)}):
            beat = Heartbeat()
        for now in (1.0, 1.5, 2.0, 2.1):
            beat(b"+", now)
        beat(b"q")
        os.close(mouth)
        self.assertEqual(os.read(ear, 99), b"++q")
        beat(b"+", 9)  # The other end is gone, which must not matter.

    def test_silent_without_starter(self):
        from runtime import Heartbeat

        with patch.dict(os.environ):
            os.environ.pop("SIGHT_BEAT_FD", None)
            Heartbeat()(b"+", 1)

    def test_camera_arguments(self):
        with patch.object(Path, "glob", lambda *_: iter(())):
            for argv, missing in (
                ([], True),
                (["--camera", "/dev/video0"], True),
                (["--camera=film.mp4"], False),
            ):
                stand_in = SimpleNamespace(argv=argv)
                self.assertEqual(Keeper.camera_missing(stand_in), missing)


if __name__ == "__main__":
    unittest.main()
