import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plan_ior
import run_ior


class RunnerTests(unittest.TestCase):
    def test_command_geometry_and_random(self):
        row = plan_ior.case(4096, "random", "write", processes=8)
        command = run_ior.ior_command(row, "/test/data", "/test/summary")
        self.assertIn("-z", command)
        self.assertIn("-e", command)
        self.assertIn("-F", command)
        self.assertEqual(command[command.index("-b") + 1], str(128 * 1024**2))
        self.assertEqual(command[command.index("-np") + 1], "8")

    def test_staging_is_sequential_and_synced(self):
        row = plan_ior.case(4096, "random", "read")
        cmd = run_ior.ior_command(row, "/test/data", "/test/summary", prepare=True)
        self.assertIn("-w", cmd)
        self.assertIn("-e", cmd)
        self.assertNotIn("-z", cmd)

    def test_summary_is_checked(self):
        row = plan_ior.case(4096, "sequential", "read")
        native = {"summary": [{"API": "POSIX", "operation": "read", "numTasks": 1,
                               "blockSize": 1024**3, "transferSize": 4096,
                               "xsizeMiB": 1024, "bwMeanMIB": 20}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text(json.dumps(native))
            self.assertEqual(run_ior.verify_summary(path, row)["bwMeanMIB"], 20)
            native["summary"][0]["transferSize"] = 8192
            path.write_text(json.dumps(native))
            with self.assertRaises(RuntimeError):
                run_ior.verify_summary(path, row)

    def test_probe_must_measure_all_targets(self):
        config = {"fast_mib_s": 25, "cells": {"hdd_A": {"d_fast": [101],
                  "targets": [{"id": 101, "host": "one", "device": "/dev/sda"},
                              {"id": 102, "host": "two", "device": "/dev/sdb"}]}}}
        row = {**plan_ior.case(4096, "random", "read"), "cell": "hdd_A",
               "condition": "D", "ratio": 1.5}
        response = type("Response", (), {"stdout": json.dumps({"101": 26214400})})()
        with patch.object(run_ior.subprocess, "run", return_value=response):
            with self.assertRaises(RuntimeError):
                run_ior.verify_probe("/probe", row, config, {101: "/dev/sda", 102: "/dev/sdb"})


if __name__ == "__main__":
    unittest.main()
