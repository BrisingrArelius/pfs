import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("throttle", ROOT / "throttle.py")
throttle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(throttle)


class ThrottleTests(unittest.TestCase):
    def setUp(self):
        self.config = throttle.load_config(ROOT / "fsd.json")

    def test_layout_and_caps(self):
        for cell, size in (("hdd_A", 4), ("ssd_A", 4), ("hdd_B", 8), ("ssd_B", 8)):
            mapping = throttle.desired(self.config, cell, "D", 4)
            rates = [v for devices in mapping.values() for v in devices.values()]
            self.assertEqual(len(rates), size)
            self.assertEqual(rates.count(25 * throttle.MIB), size // 2)
            self.assertEqual(rates.count(25 * throttle.MIB // 4), size // 2)

    def test_bad_ratios(self):
        for ratio in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                throttle.desired(self.config, "hdd_A", "S", ratio)

    def test_changed_limits_abort(self):
        mapping = {"host": {"/dev/sda": 100}}
        with patch.object(throttle, "properties", side_effect=[
                {p: {} for p in throttle.PROPERTIES},
                {p: {"/dev/sdb": 20} for p in throttle.PROPERTIES}]), \
                patch.object(throttle, "remote") as remote:
            with self.assertRaises(RuntimeError):
                throttle.change(mapping)
            remote.assert_not_called()

    def test_refuses_unrelated_limits(self):
        mapping = {"host": {"/dev/sda": 100}}
        current = {"IOReadBandwidthMax": {"/dev/sda": 10, "/dev/sdb": 20},
                   "IOWriteBandwidthMax": {"/dev/sdb": 30}}
        with patch.object(throttle, "properties", return_value=current), \
                patch.object(throttle, "remote") as remote:
            with self.assertRaises(RuntimeError):
                throttle.change(mapping)
            remote.assert_not_called()

    def test_clear_refuses_unrelated_limits(self):
        mapping = {"host": {"/dev/sda": 100}}
        current = {p: {"/dev/sda": 10, "/dev/sdb": 20} for p in throttle.PROPERTIES}
        with patch.object(throttle, "properties", return_value=current), \
                patch.object(throttle, "remote") as remote:
            with self.assertRaises(RuntimeError):
                throttle.change(mapping, clear=True)
            remote.assert_not_called()

    def test_pool_parser_and_exact_membership(self):
        listing = "Pool ID Description Targets\n  12 test 101,201,\n    301,401\n  13 other 102,202\n"
        with patch.object(throttle.subprocess, "run") as run:
            run.return_value.stdout = listing
            self.assertEqual(throttle.verify_pool(self.config, "hdd_A"), 12)
            run.return_value.stdout = listing.replace("301,401", "301,401,999")
            with self.assertRaises(RuntimeError):
                throttle.verify_pool(self.config, "hdd_A")

    def test_empty_kernel_limits(self):
        with patch.object(throttle, "remote", side_effect=["/system.slice/test.service\n", ""]):
            self.assertEqual(throttle.properties("colva1"), {p: {} for p in throttle.PROPERTIES})

    def test_kernel_limits_resolve_devices(self):
        with patch.object(throttle, "remote", side_effect=[
                "/system.slice/test.service\n", "8:16 rbps=250 wbps=100 riops=max wiops=max\n",
                "/dev/sdb\n"]):
            self.assertEqual(throttle.properties("colva1"),
                {"IOReadBandwidthMax": {"/dev/sdb": 250}, "IOWriteBandwidthMax": {"/dev/sdb": 100}})

    def test_kernel_invalid_limits_fail_closed(self):
        with patch.object(throttle, "remote", side_effect=["/system.slice/test.service\n", "bad line\n"]):
            with self.assertRaises(RuntimeError):
                throttle.properties("colva1")

    def test_verify_accepts_matching_caps_and_clear(self):
        device = "/dev/nvme0n1"
        for rate in (26214400, None):
            with self.subTest(rate=rate):
                expected = {p: {} if rate is None else {device: rate} for p in throttle.PROPERTIES}
                limits = "" if rate is None else f"259:0 rbps={rate} wbps={rate}\n"
                with patch.object(throttle, "properties", return_value=expected), \
                        patch.object(throttle, "remote", side_effect=[
                            "/system.slice/beegfs-storage.service", limits, "259:0"]):
                    throttle.verify("colva1", expected, [device])

    def test_verify_rejects_mismatched_write_cap(self):
        expected = {p: {"/dev/nvme0n1": 26214400} for p in throttle.PROPERTIES}
        actual = {**expected, "IOWriteBandwidthMax": {"/dev/nvme0n1": 100}}
        with patch.object(throttle, "properties", return_value=actual):
            with self.assertRaisesRegex(RuntimeError, r"IOWriteBandwidthMax.*100.*26214400"):
                throttle.verify("colva1", expected, ["/dev/nvme0n1"])

    def test_restore_uses_per_target_baseline(self):
        config = {"cells": {"cell": {"targets": [{"id": 101}, {"id": 201}]}}}
        before = "1 Default 201\n3 hdd\n20 exp 101\n"
        after = "1 Default 201\n3 hdd 101\n20 exp\n"
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            state.write_text(json.dumps({"version": 1, "cells": {"cell": {"101": 3, "201": 1}}}))
            with patch.object(throttle, "list_pools", side_effect=[before, after]), \
                    patch.object(throttle.subprocess, "run") as run:
                throttle.restore_pools(config, "cell", state)
                self.assertEqual(run.call_count, 2)
                self.assertIn("--id=20", run.call_args_list[0].args[0])
                self.assertIn("--id=3", run.call_args_list[1].args[0])

    def test_restore_rejects_shared_source(self):
        config = {"cells": {"cell": {"targets": [{"id": 101}]}}}
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            state.write_text(json.dumps({"version": 1, "cells": {"cell": {"101": 3}}}))
            with patch.object(throttle, "list_pools", return_value="3 hdd\n20 other 101,999\n"), \
                    patch.object(throttle.subprocess, "run") as run:
                with self.assertRaises(RuntimeError):
                    throttle.restore_pools(config, "cell", state)
                run.assert_not_called()

    def test_save_refuses_overwrite(self):
        config = {"cells": {"cell": {"targets": [{"id": 101}]}}}
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            with patch.object(throttle, "list_pools", return_value="3 hdd 101\n"):
                throttle.save_pools(config, state)
                with self.assertRaises(FileExistsError):
                    throttle.save_pools(config, state)


if __name__ == "__main__":
    unittest.main()
