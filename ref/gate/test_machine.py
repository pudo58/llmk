"""Kiểm khoá mà không mở model hay dùng card."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import machine


class MachineLock(unittest.TestCase):
    def test_empty_lock_stays_exclusive(self):
        with tempfile.TemporaryDirectory() as root, patch.object(tempfile, "gettempdir", return_value=root):
            path = Path(root) / "llmk-check.lock"
            path.touch()
            with machine.lock():
                self.assertEqual(path.stat().st_size, 0)
                with self.assertRaises(SystemExit), machine.lock():
                    self.fail()
            with machine.lock():
                self.assertTrue(path.exists())
