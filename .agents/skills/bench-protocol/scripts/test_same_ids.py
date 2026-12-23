"""Process-level checks for the token comparison command."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("same-ids.py")


class Comparison(unittest.TestCase):
    """Check the exit codes the benchmark runner sees."""

    def test_files_and_prompt_roster(self):
        """Equivalent formats match, missing prompts differ and invalid arguments fail."""
        with tempfile.TemporaryDirectory() as work:
            a, b, prompts = (Path(work) / name for name in ("a", "b", "prompts"))
            for folder in (a, b, prompts):
                folder.mkdir()
            left, right = a / "01.tok", b / "01.tok"
            left.write_text("1 2")
            right.write_text("[1, 2]")
            (prompts / "02.txt").touch()

            for args, code in [
                ([left, right], 0),
                ([a, b, "--set", prompts], 1),
                ([left, right, "--set", prompts], 2),
                ([a, b, "--set"], 2),
                ([a, b, "--se", prompts], 2),
            ]:
                with self.subTest(args=args):
                    run = subprocess.run(
                        [sys.executable, "-I", SCRIPT, *args], capture_output=True, text=True, check=False
                    )
                    self.assertEqual(run.returncode, code, run.stderr)
                    if code == 1:
                        self.assertIn("02.tok: missing", run.stdout)
