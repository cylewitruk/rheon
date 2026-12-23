"""Exercise the qualification command without a device or system CUDA installation."""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import qualify


class Qualification(unittest.TestCase):
    """Model one host with two GPUs and an ignored libtest inventory."""

    def setUp(self):
        """Give each invocation fresh evidence and isolated tools."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.commands = []
        self.fail = None
        self.fixtures = {}
        self.omit = False
        self.inventory = "0, GPU-A, first\n1, GPU-B, second\n"

    def tool(self, command, *, env, **kwargs):
        """Return only the data the launcher consumes from each tool."""
        self.commands.append(command)
        output = ""
        if command == tuple(qualify.QUERY):
            output = self.inventory
        elif command[:2] == ("cargo", "test"):
            package = command[command.index("-p") + 1]
            target = command[command.index("--test") + 1] if "--test" in command else None
            binary = f"{package}/{target or 'lib'}"
            self.fixtures[binary] = qualify.FIXTURES[package, target]
            output = json.dumps(
                {
                    "reason": "compiler-artifact",
                    "profile": {"test": True},
                    "target": {"name": target or package.replace("-", "_")},
                    "executable": binary,
                }
            )
        elif command[0] in self.fixtures and not self.omit:
            output = "".join(f"{name}: test\n" for name in self.fixtures[command[0]])
        elif command[0] == "compute-sanitizer" and "--tool" in command:
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-B")
            output = "test result: ok. 1 passed; 0 failed"
        elif command[0] == "bash" and command[1].endswith("device-tests.sh"):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-B")
        return subprocess.CompletedProcess(command, 7 if self.fail in command else 0, stdout=output)

    def phase(self, name):
        """Exercise argument parsing, command construction and evidence handling."""
        with patch("qualify.subprocess.run", self.tool), contextlib.redirect_stdout(io.StringIO()):
            qualify.main([name, "--out", str(self.root / name), "--device", "1"])

    def test_device(self):
        """Device selection must resolve to one physical device."""
        self.assertEqual(qualify.select(self.inventory, "GPU-A"), "GPU-A")
        self.assertEqual(qualify.select("1, GPU-B", None), "GPU-B")
        for choice in (None, "2", "GPU-"):
            with self.assertRaises(ValueError):
                qualify.select(self.inventory, choice)

    def test_check(self):
        """No timings during checks, no leaked visibility override or overwritten data."""
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-A"),
            patch("qualify.subprocess.Popen") as popen,
        ):
            monitor = popen.return_value.__enter__.return_value
            monitor.poll.return_value = None
            popen.side_effect = lambda *args, **kw: self.sample(popen.return_value, kw["stdout"])
            self.phase("check")
            monitor.terminate.assert_called_once()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-A")
            with self.assertRaises(FileExistsError):
                self.phase("check")
        self.assertIn(("bash", str(qualify.TOOLS / "device-tests.sh")), self.commands)
        self.assertFalse(any("--release" in command for command in self.commands))

    @staticmethod
    def sample(process, stream):
        """Provide a timestamp and sampled device memory."""
        stream.write("2026/01/01 00:00:00, 8192 MiB, 1024 MiB, 7168 MiB\n")
        return process

    def test_sanitizers(self):
        """Exercise every positive fixture under each tool in its own process."""
        self.phase("sanitize")
        checks = [c for c in self.commands if "--tool" in c]
        self.assertEqual(len(checks), 32)
        for c in checks:
            self.assertEqual(c[3:5] + c[6:8], ("--error-exitcode", "86", "--exact", "--ignored"))
            self.assertIn(c[8], self.fixtures[c[5]])

    def test_renamed(self):
        """A changed test name must not produce a false pass."""
        self.omit = True
        with self.assertRaisesRegex(RuntimeError, "missing ignored"):
            self.phase("sanitize")

    def test_failure(self):
        """Stop immediately and retain the failed command."""
        self.fail = "racecheck"
        with self.assertRaises(subprocess.CalledProcessError):
            self.phase("sanitize")
        log = (self.root / "sanitize/run.log").read_text()
        self.assertIn("racecheck", log)
        self.assertNotIn("completed sanitize", log)

    def test_measure(self):
        """The small pilot and full comparison use the same manifest and separate results."""
        for mode in ("ops", "pilot", "bench"):
            self.phase(mode)
        self.assertTrue(any("test(=candidates::time_candidates)" in c for c in self.commands))
        pilot, full = [c for c in self.commands if "bench/cuda-experts.toml" in c]
        self.assertIn("run.blocks=2", pilot)
        self.assertNotIn("--set", full)
        self.assertNotEqual(pilot[-1], full[-1])
