import argparse
import errno
import json
from pathlib import Path
import sys
import tempfile
import time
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

    def test_pause_stops_running_command_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as folder:
            artifacts = Path(folder)
            ready = artifacts / "ready"

            def check():
                if ready.exists():
                    raise run_ior.PauseRequested("test pause")

            command = [sys.executable, "-c",
                       "from pathlib import Path; import sys, time; "
                       "print('partial output', flush=True); Path(sys.argv[1]).touch(); time.sleep(30)",
                       str(ready)]
            with self.assertRaisesRegex(run_ior.PauseRequested, "test pause"):
                run_ior.run(command, timeout=10, artifacts=artifacts, stop=SimpleNamespace(check=check))
            self.assertEqual((artifacts / "stdout.txt").read_text(), "partial output\n")

    def test_elapsed_deadline_requests_pause(self):
        with self.assertRaisesRegex(run_ior.PauseRequested, "reservation deadline"):
            run_ior.RunControl(time.monotonic() - 1).check()

    def test_reservation_hours_include_cleanup(self):
        with patch.object(run_ior.time, "monotonic", return_value=100):
            self.assertEqual(run_ior.deadline_cutoff("1.5"), 4900)
        for value in ("0.1", "inf", "2026-11-29T18:00:00Z"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                run_ior.deadline_cutoff(value)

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

    def test_dxt_budget_scales_with_transfers_per_rank(self):
        large = plan_ior.case(4096, "random", "read", data=10 * 1024 * plan_ior.MIB)
        self.assertIn("MAX_RECORDS 163840 DXT_POSIX\n", run_ior.darshan_config(large))
        self.assertIn("MAX_RECORDS 65536 DXT_POSIX\n",
                      run_ior.darshan_config({**large, "processes": 8}))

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
        response = SimpleNamespace(stdout=json.dumps({"101": {"cap": 26214400, "workload": 3826353}}))
        with patch.object(run_ior.subprocess, "run", return_value=response):
            with self.assertRaises(RuntimeError):
                run_ior.verify_probe("/probe", row, config, {101: "/dev/sda", 102: "/dev/sdb"})

    def test_seek_bound_probe_passes_when_sequential_cap_is_verified(self):
        config = {"fast_mib_s": 25, "cells": {"hdd_A": {
            "targets": [{"id": 101, "host": "colva1", "device": "/dev/sdb"}]}}}
        row = {**plan_ior.case(4096, "random", "read"), "cell": "hdd_A",
               "condition": "F", "ratio": None}
        rates = {"101": {"cap": 26214400, "workload": 3826353}}
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(run_ior.subprocess, "run") as run:
            evidence = Path(folder) / "probe.json"
            run.return_value.stdout = json.dumps(rates)
            run_ior.verify_probe("/probe", row, config, {101: "/dev/sdb"}, evidence)
            self.assertEqual(json.loads(evidence.read_text())["measured_bytes_per_second"], rates)

            rates["101"]["cap"] = 3826353
            run.return_value.stdout = json.dumps(rates)
            with self.assertRaisesRegex(RuntimeError, "sequential probe"):
                run_ior.verify_probe("/probe", row, config, {101: "/dev/sdb"})

            rates["101"] = {"cap": 26214400, "workload": 32000000}
            run.return_value.stdout = json.dumps(rates)
            with self.assertRaisesRegex(RuntimeError, "workload probe.*exceeds"):
                run_ior.verify_probe("/probe", row, config, {101: "/dev/sdb"})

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
        args = SimpleNamespace(run_id="ior-test", mode="pilot", resume=False)
        def failing_stage(_rows, _pools, _original, _allowed, namespace, _output,
                          _stop, staged_files, _completed):
            partial = namespace / "input-p1-b1073741824.00000000"
            partial.touch()
            staged_files.add(partial)
            raise RuntimeError("setup failed")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            (root / "shared").mkdir()
            with patch.object(run_ior, "RESULTS", root / "results"), \
                 patch.object(run_ior, "SHARED", root / "shared"), \
                 patch.object(run_ior, "check_space"), \
                 patch.object(run_ior, "phased_cases", side_effect=failing_stage), \
                 patch.object(run_ior.throttle, "change") as change, \
                 patch.object(pool_layout, "move_targets") as restore:
                with self.assertRaisesRegex(RuntimeError, "setup failed"):
                    run_ior.execute(args, config, [row], {"hdd": 10, "ssd": 11},
                                    {"hdd": {1: "/dev/sda"}, "ssd": {2: "/dev/sda"}}, "eth0",
                                    {1: 3, 2: 6}, {1: {3, 10}, 2: {6, 11}}, run_ior.RunControl())
                change.assert_not_called()
                self.assertEqual(restore.call_args.args[-2:], ({1: 3, 2: 6}, {1: {1, 3, 10}, 2: {1, 6, 11}}))
                result = json.loads((root / "results/ior-test/restoration.json").read_text())
                self.assertEqual(result["errors"], [])
                self.assertFalse(any((root / "shared/.ior-test").iterdir()))

    def test_pause_and_resume_retries_only_unvalidated_case(self):
        rows = [row for row in plan_ior.plan(True) if row["operation"] == "write"][:2]
        size = rows[0]["total_bytes"]
        empty = {"network": {"tx_bytes": 0}, "targets": {"101": {"written_bytes": 0}}}
        written = {"network": {"tx_bytes": size}, "targets": {"101": {"written_bytes": size}}}
        args = SimpleNamespace(run_id="ior-test", mode="pilot", resume=False, probe=Path("/probe"),
                               darshan=Path("/libdarshan.so"), dxt_validator=Path("/validator"))
        config = run_ior.throttle.load_config(run_ior.throttle.DEFAULT_CONFIG)
        hosts = ("colva1", "colva2", "colva3", "colva4")
        limits = {host: {"/dev/test": 100} for host in hosts}
        attempt = 0

        def cases(plan, _pools, _original, _allowed, namespace, _session, _stop, _staged, completed):
            for row in plan:
                if run_ior.case_key(row) not in completed:
                    yield row, namespace, None

        def fake_run(command, *, artifacts, **_):
            nonlocal attempt
            if command[0] == "mpirun":
                attempt += 1
                base = Path(command[command.index("-o") + 1])
                self.assertEqual(list(base.parent.glob("output-*")), [])
                for path in run_ior.ior_files(base, 8):
                    path.touch()
                if attempt == 2:
                    raise run_ior.PauseRequested("Ctrl+Q")
                (artifacts / "darshan/ior.darshan").touch()
            return '{"valid": true}'

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(run_ior, "RESULTS", Path(folder) / "results"), \
                patch.object(run_ior, "SHARED", Path(folder) / "shared"), \
                patch.object(run_ior, "check_space") as space, \
                patch.object(run_ior, "phased_cases", side_effect=cases), \
                patch.object(run_ior, "ctl", return_value="1 Default 101\n"), \
                patch.object(pool_layout, "move_targets") as restore, \
                patch.object(run_ior.throttle, "desired", return_value=limits), \
                patch.object(run_ior.throttle, "change") as change, \
                patch.object(run_ior, "verify_probe"), \
                patch.object(run_ior, "cache_drop"), \
                patch.object(run_ior, "counters", side_effect=[empty, written, empty, empty, written]), \
                patch.object(run_ior, "run", side_effect=fake_run), \
                patch.object(run_ior, "verify_summary", return_value={}), \
                patch.object(run_ior, "verify_placement"):
            run_ior.RESULTS.mkdir()
            run_ior.SHARED.mkdir()
            run_ior.execute(args, config, rows, {}, {"hdd": {}}, "eth0", {101: 1}, {101: {1}},
                            run_ior.RunControl())
            output = run_ior.RESULTS / args.run_id
            namespace = run_ior.SHARED / f".{args.run_id}"
            first = output / "case-00000/result.json"
            partial = output / "case-00001/result.json"
            self.assertEqual(json.loads(first.read_text())["status"], "validated")
            self.assertEqual(json.loads(partial.read_text())["status"], "interrupted")
            self.assertEqual(json.loads((output / "restoration.json").read_text())["outcome"], "paused")
            self.assertEqual([call.args[0] for call in change.call_args_list[-4:]],
                             [{host: limits[host]} for host in hosts])
            self.assertEqual(list(namespace.rglob("output-*")), [])
            old_output = namespace / "output-99999.00000000"
            old_output.touch()
            args.resume = True
            run_ior.execute(args, config, rows, {}, {"hdd": {}}, "eth0", {101: 1}, {101: {1}},
                            run_ior.RunControl())
            self.assertEqual(space.call_args.args[1], [rows[1]])
            self.assertEqual(restore.call_count, 2)
            resumed = next(output.glob("sessions/session-*/case-00001/result.json"))
            self.assertEqual(json.loads(resumed.read_text())["status"], "validated")
            self.assertEqual(json.loads(partial.read_text())["status"], "interrupted")
            self.assertEqual(list(namespace.rglob("output-*")), [old_output])
            self.assertEqual([r["rep"] for r in json.loads((output / "timings.json").read_text())],
                             [1, 2])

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
                 "media": "hdd", "ratio": None, "case_id": "test", "rep": 1,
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
                patch.object(run_ior, "verify_placement"), \
                patch.object(run_ior, "ctl") as ctl:
            def entryinfo(*args):
                if args[0] == "--getentryinfo":
                    pool = pools[Path(args[1]).name]
                    return f"Storage Pool: {pool}\nChunksize: 512K\nNumber of storage targets: desired: 4"
                return ""

            ctl.side_effect = entryinfo
            root = Path(folder)
            def stage(command, **_):
                base = Path(command[command.index("-o") + 1])
                for file in run_ior.ior_files(base, 8):
                    file.touch()

            run.side_effect = stage
            staged_files = set()
            cases = run_ior.phased_cases(rows, pools, original, {}, root, root,
                                         run_ior.RunControl(), staged_files)
            _, directory, base = next(cases)
            self.assertEqual(directory.name, "hdd_A_mixed")
            self.assertEqual(len(run_ior.actual_files(base, 8)), 8)
            staging_command = run.call_args.args[0]
            self.assertEqual(staging_command[staging_command.index("-t") + 1], str(512 * 1024))
            self.assertEqual({directory.name for _, directory, _ in cases},
                             {"hdd_A_fast", "hdd_A_slow"})
            self.assertFalse(staged_files)
            self.assertFalse(any(directory.iterdir()))
            self.assertTrue(next(root.glob("stage-*/placement.json")).is_file())
            self.assertEqual(move.call_args_list[0].args[-2], original | dict.fromkeys(mixed, 23))
            self.assertEqual(move.call_args_list[1].args[-2],
                             dict.fromkeys(fast, 21) | dict.fromkeys(slow, 22))


if __name__ == "__main__":
    unittest.main()
