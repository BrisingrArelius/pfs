import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "plan_ior.py"
spec = importlib.util.spec_from_file_location("plan_ior", path)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


class PlannerTests(unittest.TestCase):
    def test_full_and_pilot_counts(self):
        self.assertEqual(len(planner.full_cases()), 28)
        self.assertEqual(len(planner.plan()), 1512)
        self.assertEqual(len(planner.pilot_cases()), 12)
        self.assertEqual(len(planner.plan(True)), 120)

    def test_full_conditions_and_shared_fast(self):
        plan = planner.plan()
        self.assertEqual(sum(r["condition"] == "F" for r in plan), 168)
        self.assertTrue(all(r["ratio"] is None for r in plan if r["condition"] == "F"))
        self.assertEqual({r["ratio"] for r in plan if r["condition"] != "F"},
                         {1.1, 1.3, 1.5, 3.0})

    def test_estimate_reports_absent_pilot(self):
        result = planner.estimate([])
        self.assertIsNone(result["estimated_total_seconds"])
        self.assertEqual(result["uncovered_runs"], 1512)

    def test_estimate_uses_explicit_proxies(self):
        records = [{**r, "status": "validated", "elapsed_seconds": 20}
                   for r in planner.plan(True)]
        result = planner.estimate(records)
        self.assertEqual(result["uncovered_runs"], 0)
        self.assertGreater(result["proxy_runs"], 0)
        self.assertTrue(result["proxy_assumptions"])
        self.assertGreater(result["estimated_total_seconds"], 0)

    def test_unvalidated_records_ignored(self):
        record = {**planner.plan(True)[0], "status": "failed", "elapsed_seconds": 10}
        self.assertEqual(planner.estimate([record])["exact_runs"], 0)


if __name__ == "__main__":
    unittest.main()
