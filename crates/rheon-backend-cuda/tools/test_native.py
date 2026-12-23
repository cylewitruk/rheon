"""CLI checks for the script piped into the CUDA compiler container."""

import subprocess
import sys
import unittest
from pathlib import Path


class NativeCommand(unittest.TestCase):
    """Exercise argument handling without installing NVRTC."""

    def test_usage_before_loading_cuda(self):
        """The launcher runs the source on stdin and passes one architecture."""
        source = Path(__file__).with_name("native.py").read_text()
        for args, code in [(["--help"], 0), ([], 2), (["sm_89", "extra"], 2)]:
            with self.subTest(args=args):
                run = subprocess.run(
                    [sys.executable, "-", *args], input=source, text=True, capture_output=True, check=False
                )
                self.assertEqual(run.returncode, code, run.stderr)
                self.assertIn("ARCH", run.stderr if code else run.stdout)
                self.assertFalse(run.stdout if code else run.stderr)
