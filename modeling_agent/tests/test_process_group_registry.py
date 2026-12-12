"""The set of process groups process_group.run has started, and ending them."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import process_group  # noqa: E402


class RegistryTests(unittest.TestCase):
    def test_a_finished_command_leaves_no_group(self):
        process_group.run(["true"])
        self.assertEqual(process_group._running_groups, set())

    def test_a_running_command_is_listed(self):
        seen = []
        timer = threading.Timer(0.3, lambda: seen.append(set(process_group._running_groups)))
        timer.start()
        process_group.run(["sleep", "0.8"])
        timer.join()
        self.assertEqual(len(seen[0]), 1)
        self.assertEqual(process_group._running_groups, set())

    def test_a_timeout_leaves_no_group(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            process_group.run(["sleep", "30"], timeout=0.3)
        self.assertEqual(process_group._running_groups, set())

    def test_an_interrupt_leaves_no_group(self):
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
        try:
            timer.start()
            with self.assertRaises(KeyboardInterrupt):
                process_group.run(["sleep", "30"])
        finally:
            timer.cancel()
            signal.signal(signal.SIGINT, previous)
        self.assertEqual(process_group._running_groups, set())

    def test_a_signal_handler_ends_the_running_groups_only(self):
        outside = subprocess.Popen(["sleep", "30"], start_new_session=True)
        previous = signal.signal(signal.SIGALRM, lambda *_: process_group.end_running_groups(grace=0.2))
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.4)
            completed = process_group.run(["sleep", "30"], timeout=20)
            self.assertLess(completed.returncode, 0)  # ended by a signal, not the timeout
            self.assertEqual(process_group._running_groups, set())
            self.assertIsNone(outside.poll())
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            outside.kill()
            outside.wait()

    def test_ending_with_nothing_running_does_nothing(self):
        process_group.end_running_groups()


if __name__ == "__main__":
    unittest.main()
