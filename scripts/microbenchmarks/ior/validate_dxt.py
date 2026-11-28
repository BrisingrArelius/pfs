#!/usr/bin/env python3
"""Check Darshan POSIX aggregate counters against DXT for the IOR data files."""
import json
import re
import subprocess
import sys

DXT_FILE = re.compile(r"^# DXT, file_id: \d+, file_name: (.*)$")
# Newer darshan-util versions append the OST field (e.g. N/A on BeeGFS).
DXT_OP = re.compile(r"^\s*X_POSIX\s+\d+\s+(read|write)\s+\d+\s+\d+\s+(\d+)"
                    r"\s+[\d.]+\s+[\d.]+(?:[ \t]+\S.*)?[ \t]*$")


def parse_aggregate(text, files, op):
    if "contains incomplete data" in text:
        raise ValueError("Darshan reports incomplete aggregate data")
    counts = {"ops": 0, "bytes": 0}
    names = {"POSIX_READS" if op == "read" else "POSIX_WRITES": "ops",
             "POSIX_BYTES_READ" if op == "read" else "POSIX_BYTES_WRITTEN": "bytes"}
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) >= 6 and fields[0] == "POSIX" and fields[5] in files and fields[3] in names:
            value = int(fields[4])
            if value < 0:
                raise ValueError("negative Darshan counter")
            counts[names[fields[3]]] += value
    return counts


def parse_dxt(text, files, op):
    if "contains incomplete data" in text:
        raise ValueError("Darshan reports incomplete DXT data")
    current = None
    active = False
    counts = {"ops": 0, "bytes": 0}
    for line in text.splitlines():
        if line.startswith("# DXT_POSIX module data"):
            active = True
        elif line.startswith("# DXT_MPIIO module data"):
            active = False
        elif active and (m := DXT_FILE.match(line)):
            current = m.group(1).strip()
        elif active and current in files and (m := DXT_OP.match(line)) and m.group(1) == op:
            counts["ops"] += 1
            counts["bytes"] += int(m.group(2))
    return counts


def main():
    payload = json.load(sys.stdin)
    row, files = payload["row"], set(payload["files"])
    if not files or not payload["logs"]:
        raise ValueError("missing data files or logs")
    aggregate = {"ops": 0, "bytes": 0}
    trace = {"ops": 0, "bytes": 0}
    for log in payload["logs"]:
        for tool, parser, accum in (("darshan-parser", parse_aggregate, aggregate),
                                    ("darshan-dxt-parser", parse_dxt, trace)):
            result = subprocess.run([tool, "--show-incomplete", log], capture_output=True,
                                    text=True, timeout=1800)
            if result.returncode:
                diagnostic = result.stderr.strip() or result.stdout.strip()
                raise RuntimeError(f"{tool} failed on {log} (exit {result.returncode}): "
                                   f"{diagnostic[-2000:]}")
            parsed = parser(result.stdout, files, row["operation"])
            for key in accum:
                accum[key] += parsed[key]
    expected = {"ops": row["total_bytes"] // row["transfer_bytes"], "bytes": row["total_bytes"]}
    if aggregate != expected or trace != expected:
        raise ValueError(f"Darshan validation mismatch: DXT={trace}, POSIX={aggregate}, "
                         f"expected={expected}")
    print(json.dumps({"valid": True, "aggregate": aggregate, "dxt": trace}))


if __name__ == "__main__":
    main()
