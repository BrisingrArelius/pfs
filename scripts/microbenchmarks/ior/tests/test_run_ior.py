import errno
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plan_ior
import pool_layout
import run_ior
import validate_dxt


class RunnerTests(unittest.TestCase):
    def test_failed_command_surfaces_and_preserves_both_streams(self):
        command = [sys.executable, "-c",
                   "import sys; print(sys.stdin.read()); sys.exit('validator failed')"]
        with tempfile.TemporaryDirectory() as folder:
            artifacts = Path(folder)
            with self.assertRaises(RuntimeError) as failure:
                run_ior.run(command, artifacts=artifacts, input_text="DXT diagnostic")
            self.assertIn("exit 1", str(failure.exception))
            self.assertIn("stdout tail:\nDXT diagnostic", str(failure.exception))
            self.assertIn("stderr tail:\nvalidator failed", str(failure.exception))
            self.assertEqual((artifacts / "stdout.txt").read_text(), "DXT diagnostic\n")
            self.assertEqual((artifacts / "stderr.txt").read_text(), "validator failed\n")

    def test_target_health_requires_expected_host_and_online_good(self):
        targets = [{"id": 306, "host": "colva3"}]
        good = "  306  Online  Good  colva3 [ID: 3]\n"
        run_ior.verify_target_health(good, targets)
        for listing in (good.replace("Good", "Needs-resync"),
                        good.replace("Online", "Offline"),
                        good.replace("colva3", "colva4"), "", good + good):
            with self.subTest(listing=listing), self.assertRaisesRegex(RuntimeError, "target 306"):
                run_ior.verify_target_health(listing, targets)

    def test_pool_readiness_retries_remote_error_and_partial_stripe(self):
        create = tempfile.mkstemp
        count = 0

        def delayed_create(**kwargs):
            nonlocal count
            count += 1
            if count == 1:
                raise OSError(errno.EREMOTEIO, "Remote I/O error")
            return create(**kwargs)

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(run_ior.tempfile, "mkstemp", side_effect=delayed_create), \
                patch.object(run_ior.time, "sleep") as sleep, \
                patch.object(run_ior, "ctl", side_effect=[" + 104 @ colva1",
                                                         " + 104 @ colva1\n + 205 @ colva2"]):
            root = Path(folder)
            result = run_ior.wait_for_pool(root, {104, 205})
            self.assertIn("205", result["entryinfo"])
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(list(root.iterdir()), [])

    def test_pool_readiness_reports_persistent_remote_error(self):
        with patch.object(run_ior.tempfile, "mkstemp",
                          side_effect=OSError(errno.EREMOTEIO, "Remote I/O error")):
            with self.assertRaisesRegex(RuntimeError, r"ssd_A_mixed.*104.*Remote I/O error"):
                run_ior.wait_for_pool(Path("ssd_A_mixed"), {104}, timeout=0)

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
                 "X_POSIX 0 read 1 4096 4096 0.2 0.3   N/A\n")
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
                 patch.object(run_ior, "phased_cases", side_effect=RuntimeError("setup failed")), \
                 patch.object(run_ior.throttle, "change") as change, \
                 patch.object(pool_layout, "move_targets") as restore:
                with self.assertRaisesRegex(RuntimeError, "setup failed"):
                    run_ior.execute(args, config, [row], {"hdd": 10, "ssd": 11},
                                    {"hdd": {1: "/dev/sda"}, "ssd": {2: "/dev/sda"}}, "eth0",
                                    {1: 3, 2: 6}, {1: {3, 10}, 2: {6, 11}})
                change.assert_not_called()
                self.assertEqual(restore.call_args.args[-2:], ({1: 3, 2: 6}, {1: {1, 3, 10}, 2: {1, 6, 11}}))
                result = json.loads((root / "results/ior-test/restoration.json").read_text())
                self.assertEqual(result["errors"], [])

    def test_pool_move_routes_non_default_sources_through_default(self):
        before = "1 Default 401\n3 hdd 101\n21 hdd_A_fast\n23 hdd_A_mixed 201\n"
        after = "1 Default 401\n3 hdd\n21 hdd_A_fast 101,201\n23 hdd_A_mixed\n"
        with patch.object(run_ior, "ctl", side_effect=[before, "", "", "", after]) as ctl:
            pool_layout.move_targets(ctl, run_ior.throttle.parse_pools,
                                     run_ior.throttle.ownership,
                                     {101: 21, 201: 21, 401: 1},
                                     {101: {3}, 201: {23}, 401: {1}})
        self.assertEqual([call.args for call in ctl.call_args_list[1:-1]], [
            ("--modifystoragepool", "--id=3", "--rmtargets=101"),
            ("--modifystoragepool", "--id=23", "--rmtargets=201"),
            ("--modifystoragepool", "--id=21", "--addtargets=101,201"),
        ])

    def test_all_layouts_preserve_fast_class_in_mixed_pool(self):
        base = run_ior.throttle.load_config(run_ior.throttle.DEFAULT_CONFIG)
        for cell, (fast, slow, mixed) in pool_layout.LAYOUT.items():
            self.assertFalse(set(fast) & set(slow))
            config = pool_layout.configuration(base, cell, "D")["cells"][cell]
            self.assertEqual({t["id"] for t in config["targets"]}, set(mixed))
            self.assertEqual(set(config["d_fast"]), set(mixed) & set(fast))

    def test_mixed_phase_precedes_fast_and_slow(self):
        rows = [{"cell": "hdd_A", "condition": condition, "operation": "write",
                 "processes": 1, "total_bytes": 1024**3} for condition in "FSD"]
        rows[2].update(plan_ior.case(4096, "random", "read", processes=8,
                                     data=100 * plan_ior.MIB))
        pools = {"hdd_A_fast": 21, "hdd_A_slow": 22, "hdd_A_mixed": 23}
        fast, slow, mixed = pool_layout.LAYOUT["hdd_A"]
        original = dict.fromkeys(fast + slow, 3)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(pool_layout, "move_targets") as move, \
                patch.object(run_ior, "wait_for_pool", return_value={}), \
                patch.object(run_ior, "run") as run, \
                patch.object(run_ior, "verify_summary"), \
                patch.object(run_ior, "actual_files", return_value=[]), \
                patch.object(run_ior, "ctl") as ctl:
            def entryinfo(*args):
                if args[0] == "--getentryinfo":
                    pool = pools[Path(args[1]).name]
                    return f"Storage Pool: {pool}\nChunksize: 512K\nNumber of storage targets: desired: 4"
                return ""

            ctl.side_effect = entryinfo
            root = Path(folder)
            cases = list(run_ior.phased_cases(rows, pools, original, {}, root, root))
            self.assertEqual(cases[0][1].name, "hdd_A_mixed")
            staging_command = run.call_args.args[0]
            self.assertEqual(staging_command[staging_command.index("-t") + 1], str(512 * 1024))
            self.assertEqual({directory.name for _, directory, _ in cases[1:]},
                             {"hdd_A_fast", "hdd_A_slow"})
            self.assertEqual(move.call_args_list[0].args[-2], original | dict.fromkeys(mixed, 23))
            self.assertEqual(move.call_args_list[1].args[-2],
                             dict.fromkeys(fast, 21) | dict.fromkeys(slow, 22))


if __name__ == "__main__":
    unittest.main()
