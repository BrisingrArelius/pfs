import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plan_ior
import run_ior
import validate_dxt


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

    def test_dxt_counts_and_bytes(self):
        name = "/mnt/beegfs/pfs/.ior-test/hdd/input.00000000"
        aggregate = (f"POSIX\t0\t1\tPOSIX_READS\t2\t{name}\n"
                     f"POSIX\t0\t1\tPOSIX_BYTES_READ\t8192\t{name}\n")
        trace = (f"# DXT_POSIX module data\n# DXT, file_id: 1, file_name: {name}\n"
                 "X_POSIX 0 read 0 0 4096 0.1 0.2\n"
                 "X_POSIX 0 read 1 4096 4096 0.2 0.3\n")
        self.assertEqual(validate_dxt.parse_aggregate(aggregate, {name}, "read"),
                         {"ops": 2, "bytes": 8192})
        self.assertEqual(validate_dxt.parse_dxt(trace, {name}, "read"),
                         {"ops": 2, "bytes": 8192})

    def test_incomplete_trace_rejected(self):
        with self.assertRaises(ValueError):
            validate_dxt.parse_dxt("# contains incomplete data", {"/data"}, "read")

    def test_restore_attempted_on_preparation_failure(self):
        config = {"fast_mib_s": 25, "cells": {
            m + "_A": {"d_fast": [], "targets": [{"id": i, "host": m,
                                                    "device": "/dev/sda"}]}
            for i, m in enumerate(("hdd", "ssd"), 1)}}
        row = {**plan_ior.case(4096, "sequential", "read"), "media": "hdd",
               "cell": "hdd_A", "condition": "F", "ratio": None,
               "case_id": "test", "rep": 1}
        args = SimpleNamespace(run_id="ior-test", mode="pilot", pool_state=Path("/state"))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            (root / "shared").mkdir()
            with patch.object(run_ior, "RESULTS", root / "results"), \
                 patch.object(run_ior, "SHARED", root / "shared"), \
                 patch.object(run_ior, "ctl", side_effect=RuntimeError("setup failed")), \
                 patch.object(run_ior.throttle, "change") as change, \
                 patch.object(run_ior.throttle, "restore_pools") as restore:
                with self.assertRaisesRegex(RuntimeError, "setup failed"):
                    run_ior.execute(args, config, [row], {"hdd": 10, "ssd": 11},
                                    {"hdd": {1: "/dev/sda"}, "ssd": {2: "/dev/sda"}}, "eth0")
                self.assertEqual(change.call_count, 2)
                self.assertEqual(restore.call_count, 2)
                result = json.loads((root / "results/ior-test/restoration.json").read_text())
                self.assertEqual(result["errors"], [])


if __name__ == "__main__":
    unittest.main()
