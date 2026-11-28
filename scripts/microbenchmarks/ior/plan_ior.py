#!/usr/bin/env python3
"""Plan the FSD IOR experiment and estimate its duration from pilot timings.

This tool is deliberately offline: it does not execute IOR, touch filesystems,
change bandwidth limits or produce benchmark results.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

MIB = 1024**2
RATIOS = (1.1, 1.3, 1.5, 3.0)
MEDIA = ("hdd", "ssd")
SIZES = (4096, 256 * 1024, 512 * 1024, 4 * MIB)


def case(size, pattern, op, processes=1, data=1024 * MIB):
    return {"transfer_bytes": size, "pattern": pattern, "operation": op,
            "processes": processes, "total_bytes": data}


def case_id(row):
    return (f"{row['transfer_bytes']}-{row['pattern']}-{row['operation']}-"
            f"p{row['processes']}-b{row['total_bytes']}")


def full_cases():
    rows = [case(size, pattern, op) for size in SIZES
            for pattern in ("sequential", "random") for op in ("read", "write")]
    rows += [case(size, "sequential", op, 8)
             for size in (256 * 1024, 4 * MIB) for op in ("read", "write")]
    rows += [case(size, pattern, "read", data=data)
             for size in (4096, 4 * MIB) for pattern in ("sequential", "random")
             for data in (100 * MIB, 10 * 1024 * MIB)]
    assert len(rows) == 28 and len({case_id(row) for row in rows}) == 28
    return rows


def pilot_cases():
    # Deliberate broad coverage, not a representative statistical sample.
    rows = [
        case(4096, "random", "read"), case(4096, "random", "write"),
        case(4 * MIB, "sequential", "read"), case(4 * MIB, "sequential", "write"),
        case(256 * 1024, "sequential", "read"),
        case(512 * 1024, "sequential", "write"),
        case(256 * 1024, "sequential", "read", 8),
        case(4 * MIB, "sequential", "write", 8),
        case(4096, "random", "read", data=100 * MIB),
        case(4096, "random", "read", data=10 * 1024 * MIB),
        case(4 * MIB, "sequential", "read", data=100 * MIB),
        case(4 * MIB, "sequential", "read", data=10 * 1024 * MIB),
    ]
    assert all(case_id(c) in {case_id(x) for x in full_cases()} for c in rows)
    return rows


def conditions(pilot=False):
    ratios = (1.1, 3.0) if pilot else RATIOS
    return [("F", None)] + [(condition, ratio) for condition in ("S", "D")
                            for ratio in ratios]


def plan(pilot=False):
    rows = []
    for medium in MEDIA:
        for c in pilot_cases() if pilot else full_cases():
            for condition, ratio in conditions(pilot):
                for rep in range(1, 2 if pilot else 4):
                    rows.append({"media": medium, "cell": medium + "_A", **c,
                                 "case_id": case_id(c), "condition": condition,
                                 "ratio": ratio, "rep": rep})
    return rows


def estimate(records):
    """Estimate with explicit nearest-case proxies and input-byte scaling."""
    valid = defaultdict(list)
    for row in records:
        if row.get("status") != "validated":
            continue
        elapsed = row.get("elapsed_seconds")
        if (not isinstance(elapsed, (float, int)) or isinstance(elapsed, bool)
                or not math.isfinite(elapsed) or elapsed <= 0):
            raise ValueError("validated elapsed_seconds must be finite and positive")
        key = (row["media"], row["case_id"], row["condition"], row.get("ratio"))
        valid[key].append(elapsed)
    definitions = {case_id(c): c for c in pilot_cases()}
    measurements = [(key, statistics.median(values)) for key, values in valid.items()
                    if key[1] in definitions]
    exact = proxied = 0
    seconds = 0.
    missing = defaultdict(int)
    assumptions = defaultdict(int)
    for row in plan():
        key = (row["media"], row["case_id"], row["condition"], row["ratio"])
        if key in valid:
            exact += 1
            seconds += statistics.median(valid[key])
            continue
        candidates = [(k, t) for k, t in measurements
                      if k[0] == row["media"] and k[2] == row["condition"]
                      and definitions[k[1]]["operation"] == row["operation"]]
        if not candidates:
            missing["/".join(map(str, key))] += 1
            continue
        def distance(item):
            k, _ = item
            c = definitions[k[1]]
            return (int(c["pattern"] != row["pattern"]),
                    int(c["processes"] != row["processes"]),
                    abs(math.log2(c["transfer_bytes"] / row["transfer_bytes"])),
                    abs(math.log2(c["total_bytes"] / row["total_bytes"])),
                    abs((k[3] or 1) - (row["ratio"] or 1)))
        proxy, elapsed = min(candidates, key=distance)
        source = definitions[proxy[1]]
        # Pilot elapsed time includes fixed overhead. Scaling all of it by size
        # is deliberately simplistic and can underestimate or overestimate.
        seconds += elapsed * row["total_bytes"] / source["total_bytes"]
        proxied += 1
        assumptions[f"{row['case_id']}/{row['condition']}/{row['ratio']} <- "
                    f"{proxy[1]}/{proxy[2]}/{proxy[3]}"] += 1
    return {"full_runs": len(plan()), "exact_runs": exact,
            "proxy_runs": proxied, "uncovered_runs": len(plan()) - exact - proxied,
            "estimated_total_seconds": round(seconds, 3) if exact + proxied == len(plan()) else None,
            "missing_groups": dict(missing),
            "proxy_assumptions": dict(assumptions),
            "note": ("ROUGH: nearest measured profile/condition, linearly scaled by total bytes, "
                     "including fixed overhead. Ratios use nearest sampled value. No setup, staging, "
                     "restoration, retry or contingency. Pilot has one repetition; no confidence interval.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pilot", "full"):
        sub.add_parser(name, help=f"print the {name} matrix as JSON")
    estimate_parser = sub.add_parser("estimate", help="estimate from validated per-run timing JSON")
    estimate_parser.add_argument("timings", type=Path)
    args = parser.parse_args()
    if args.command == "estimate":
        records = json.loads(args.timings.read_text())
        print(json.dumps(estimate(records), indent=2))
    else:
        rows = plan(args.command == "pilot")
        print(json.dumps({"type": args.command, "count": len(rows), "runs": rows}, indent=2))


if __name__ == "__main__":
    main()
