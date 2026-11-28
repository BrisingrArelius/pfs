#!/usr/bin/env python3
"""Run the FSD IOR matrix against pre-created, exclusively reserved pools."""
import argparse
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time

import plan_ior

ROOT = Path(__file__).resolve().parents[3]
THROTTLE_PATH = ROOT / "scripts/throttling/throttle.py"
spec = importlib.util.spec_from_file_location("fsd_throttle", THROTTLE_PATH)
throttle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(throttle)
HOSTS = ("colva1", "colva2", "colva3", "colva4")
SHARED = Path("/mnt/beegfs/pfs")
RESULTS = ROOT / "results/microbenchmarks/runs"


def run(argv, timeout=3600, env=None, artifacts=None):
    proc = subprocess.Popen([str(v) for v in argv], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass
        raise
    if artifacts:
        (artifacts / "stdout.txt").write_bytes(out)
        (artifacts / "stderr.txt").write_bytes(err)
    if proc.returncode:
        raise RuntimeError(f"command failed {argv}: {err.decode(errors='replace')[-1200:]}")
    return out.decode(errors="replace")


def ssh(host, *args):
    return run(["ssh", "-o", "BatchMode=yes", host, shlex.join(map(str, args))], 120)


def ctl(*args):
    return run(["sudo", "-n", "/usr/sbin/beegfs-ctl",
                "--cfgFile=/etc/beegfs/beegfs-client.conf", *args], 120)


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def ior_command(row, path, summary, prepare=False):
    size = row["total_bytes"]
    n = row["processes"]
    transfer = row["transfer_bytes"]
    if size % n or size // n % transfer:
        raise ValueError("IOR data geometry must divide evenly")
    write = prepare or row["operation"] == "write"
    cmd = ["mpirun", "-np", str(n), "ior", "-a", "POSIX", "-F",
           "-w" if write else "-r", "-E", "-k", "-g", "-i", "1",
           "-t", str(transfer), "-b", str(size // n), "-s", "1",
           "-o", str(path), "-O", "summaryFormat=JSON",
           "-O", f"summaryFile={summary}"]
    if write:
        cmd.append("-e")
    if not prepare and row["pattern"] == "random":
        cmd.append("-z")
    return cmd


def verify_summary(summary, row):
    data = json.loads(Path(summary).read_text())
    rows = data.get("summary")
    if not isinstance(rows, list) or len(rows) != 1:
        raise RuntimeError("missing or ambiguous native IOR summary")
    r = rows[0]
    expected = {"API": "POSIX", "operation": row["operation"],
                "numTasks": row["processes"], "blockSize": row["total_bytes"] // row["processes"],
                "transferSize": row["transfer_bytes"],
                "xsizeMiB": row["total_bytes"] / 1024**2}
    if any(r.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"IOR summary does not match requested I/O: {r}")
    rate = r.get("bwMeanMIB")
    if not isinstance(rate, (float, int)) or not math.isfinite(rate) or rate <= 0:
        raise RuntimeError("invalid IOR bandwidth")
    return r


def cache_drop():
    # Deliberately host-wide: requires an exclusive reservation.
    run(["sudo", "-n", "sh", "-c", "sync && printf 3 > /proc/sys/vm/drop_caches"], 120)
    for host in HOSTS:
        ssh(host, "sudo", "-n", "sh", "-c", "sync && printf 3 > /proc/sys/vm/drop_caches")


def counters(config, cell, resolved, interface):
    result = {"network": {}, "targets": {}}
    for direction in ("rx_bytes", "tx_bytes"):
        result["network"][direction] = int(
            (Path("/sys/class/net") / interface / "statistics" / direction).read_text())
    for target in config["cells"][cell]["targets"]:
        device = Path(resolved[target["id"]]).name
        fields = ssh(target["host"], "cat", f"/sys/class/block/{device}/stat").split()
        result["targets"][str(target["id"])] = {
            "read_bytes": int(fields[2]) * 512, "written_bytes": int(fields[6]) * 512}
    return result


def actual_files(base, n):
    # IOR -F uses a fixed zero-padded rank suffix.
    files = [Path(f"{base}.{rank:08d}") for rank in range(n)]
    if any(not f.is_file() or f.is_symlink() for f in files):
        raise RuntimeError(f"Expected IOR file-per-process outputs for {base}")
    return files


def verify_placement(files, expected_targets, evidence):
    for path in files:
        info = ctl("--getentryinfo", "--verbose", str(path))
        ids = {int(x) for x in re.findall(r"(?m)^\s*\+\s+(\d+)\s+@", info)}
        if ids != expected_targets:
            raise RuntimeError(f"{path}: actual targets {ids}, expected {expected_targets}")
        evidence[str(path)] = info


def verify_probe(path, row, config, resolved):
    """Require independent helper to measure each selected target this run."""
    target_map = throttle.desired(config, row["cell"], row["condition"], row["ratio"] or 1, resolved)
    payload = {"row": row, "target_rates": target_map}
    completed = subprocess.run([sys.executable, str(path)], input=json.dumps(payload), text=True,
                               capture_output=True, check=True, timeout=900)
    data = json.loads(completed.stdout)
    expected = {str(t["id"]): target_map[t["host"]][resolved[t["id"]]]
                for t in config["cells"][row["cell"]]["targets"]}
    if set(data) != set(expected):
        raise RuntimeError("probe did not return one result per target")
    for target, rate in expected.items():
        measured = data[target]
        if not isinstance(measured, (int, float)) or not math.isfinite(measured):
            raise RuntimeError(f"invalid probe for target {target}")
        if not .9 * rate <= measured <= 1.1 * rate:
            raise RuntimeError(f"target {target} probe {measured} outside 10% of cap {rate}")
    return data


def preflight(args, config):
    if socket.gethostname().split(".")[0] != "anjuna2" or os.geteuid() == 0:
        raise RuntimeError("run as a non-root user on anjuna2")
    if run(["findmnt", "-n", "-o", "FSTYPE", "--target", str(SHARED)]).strip() != "beegfs":
        raise RuntimeError(f"{SHARED} is not BeeGFS")
    for path in (args.probe, args.darshan, args.pool_state):
        if not path.is_file():
            raise RuntimeError(f"missing required file: {path}")
    for command in ("ior", "mpirun", "darshan-parser", "darshan-dxt-parser", "ssh"):
        if not shutil.which(command):
            raise RuntimeError(f"required executable not found: {command}")
    run(["sudo", "-n", "true"], 15)
    for host in HOSTS:
        ssh(host, "sudo", "-n", "true")
        ssh(host, "sh", "-c", "command -v fio >/dev/null && command -v dd >/dev/null")
    pools = {m: throttle.verify_pool(config, m + "_A") for m in plan_ior.MEDIA}
    resolved = {m: throttle.resolve_devices(config, m + "_A") for m in plan_ior.MEDIA}
    route = run(["ip", "route", "get", socket.gethostbyname("colva1")])
    match = re.search(r"\bdev\s+(\S+)", route)
    if not match:
        raise RuntimeError("cannot resolve client interface")
    return pools, resolved, match.group(1)


def check_space(config, rows):
    """Conservative per-target allowance; files are retained after execution."""
    for media in plan_ior.MEDIA:
        selected = [r for r in rows if r["media"] == media]
        writes = sum(r["total_bytes"] for r in selected if r["operation"] == "write")
        staged = sum(size for _, size in {(r["processes"], r["total_bytes"])
                     for r in selected if r["operation"] == "read"})
        # Allow for filesystem overhead, skew and the temporary probe file.
        need = (writes + staged) // 4 * 2 + 2 * 1024**3
        for target in config["cells"][media + "_A"]["targets"]:
            text = ssh(target["host"], "df", "-B1", "--output=avail", target["mount"])
            try:
                available = int(text.splitlines()[-1].strip())
            except (ValueError, IndexError):
                raise RuntimeError(f"cannot determine free space for target {target['id']}")
            if available < need:
                raise RuntimeError(f"target {target['id']}: {available} free, need {need} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--probe", type=Path, default=Path(__file__).with_name("probe.py"))
    parser.add_argument("--darshan", type=Path, required=True)
    parser.add_argument("--dxt-validator", type=Path, default=Path(__file__).with_name("validate_dxt.py"))
    parser.add_argument("--pool-state", type=Path, required=True)
    parser.add_argument("--reserved", action="store_true",
                        help="confirm all involved hosts and disks are exclusively reserved")
    args = parser.parse_args()
    if not args.reserved:
        parser.error("--reserved is required; cache drops affect whole hosts")
    if not re.fullmatch(r"ior-[A-Za-z0-9_-]+", args.run_id):
        parser.error("run ID must start with ior- and contain only letters, digits, _ or -")
    if not args.dxt_validator.is_file():
        parser.error("--dxt-validator must exist")
    config = throttle.load_config(throttle.DEFAULT_CONFIG)
    rows = plan_ior.plan(args.mode == "pilot")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".fsd-ior.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pools, devices, interface = preflight(args, config)
        for media in plan_ior.MEDIA:
            throttle.restore_pools(config, media + "_A", args.pool_state, check_only=True)
            hosts = {t["host"] for t in config["cells"][media + "_A"]["targets"]}
            for host in hosts:
                if any(throttle.properties(host)[p] for p in throttle.PROPERTIES):
                    raise RuntimeError(f"{host}: existing service caps; refusing to take ownership")
        check_space(config, rows)
        def terminate(_signum, _frame):
            raise KeyboardInterrupt("received termination signal")
        signal.signal(signal.SIGTERM, terminate)
        execute(args, config, rows, pools, devices, interface)


def execute(args, config, rows, pools, devices, interface):
    """Execute a fresh run. Preserve files/results and restore in finally."""
    output = RESULTS / args.run_id
    output.mkdir(mode=0o700)
    namespace = SHARED / ("." + args.run_id)
    namespace.mkdir(mode=0o700)
    write_json(output / "plan.json", {"mode": args.mode, "rows": rows, "pools": pools})
    timings = []
    try:
        directories = {}
        for media in plan_ior.MEDIA:
            directory = namespace / media
            directory.mkdir()
            ctl("--setpattern", "--pattern=raid0", f"--storagepoolid={pools[media]}",
                "--numtargets=4", "--chunksize=512k", str(directory))
            info = ctl("--getentryinfo", str(directory))
            if not (re.search(rf"Storage Pool:\s*{pools[media]}\b", info, re.I)
                    and re.search(r"Chunksize:\s*512K\b", info, re.I)
                    and re.search(r"Number of storage targets: desired: 4\b", info)):
                raise RuntimeError(f"unexpected directory stripe: {info}")
            directories[media] = directory
        # Stage read inputs once per geometry. Do not instrument or cap setup.
        staged = {}
        for row in rows:
            if row["operation"] != "read":
                continue
            key = (row["media"], row["processes"], row["total_bytes"])
            if key in staged:
                continue
            base = directories[row["media"]] / f"input-p{key[1]}-b{key[2]}"
            staging = output / f"stage-{row['media']}-p{key[1]}-b{key[2]}"
            staging.mkdir()
            summary = staging / "summary.json"
            stage_row = {**row, "transfer_bytes": min(4 * plan_ior.MIB,
                         row["total_bytes"] // row["processes"]), "operation": "write"}
            started = time.monotonic()
            command = ior_command(stage_row, base, summary, prepare=True)
            write_json(staging / "command.json", command)
            run(command, timeout=86400, artifacts=staging)
            verify_summary(summary, stage_row)
            files = actual_files(base, row["processes"])
            evidence = {}
            verify_placement(files, {t["id"] for t in config["cells"][row["cell"]]["targets"]}, evidence)
            write_json(staging / "placement.json", evidence)
            write_json(staging / "timing.json", {"elapsed_seconds": time.monotonic() - started})
            staged[key] = base
        previous_media = None
        for index, row in enumerate(rows):
            print(f"{index + 1}/{len(rows)} {row['media']} {row['condition']} "
                  f"ratio={row['ratio']} {row['case_id']}", flush=True)
            folder = output / f"case-{index:05d}"
            folder.mkdir()
            started = time.monotonic()
            record = {**row, "status": "started"}
            write_json(folder / "result.json", record)
            try:
                if previous_media is not None and previous_media != row["media"]:
                    old = throttle.desired(config, previous_media + "_A", "F", 1, devices[previous_media])
                    throttle.change(old, clear=True)
                target_map = throttle.desired(config, row["cell"], row["condition"],
                                              row["ratio"] or 1, devices[row["media"]])
                throttle.change(target_map)
                previous_media = row["media"]
                probe = verify_probe(args.probe, row, config, devices[row["media"]])
                write_json(folder / "probe.json", probe)
                cache_drop()
                before = counters(config, row["cell"], devices[row["media"]], interface)
                summary = folder / "summary.json"
                base = (staged[(row["media"], row["processes"], row["total_bytes"])]
                        if row["operation"] == "read" else
                        directories[row["media"]] / f"output-{index:05d}")
                cmd = ior_command(row, base, summary)
                write_json(folder / "command.json", cmd)
                logs = folder / "darshan"
                logs.mkdir()
                config_file = folder / "darshan.conf"
                config_file.write_text("MOD_ENABLE POSIX,DXT_POSIX\nMODMEM 512\n"
                                       "MAX_RECORDS 65536 POSIX,DXT_POSIX\n")
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(("DARSHAN_", "DXT_")) and k != "LD_PRELOAD"}
                # Instrument IOR ranks, not the mpirun process itself.
                cmd[3:3] = ["env", f"LD_PRELOAD={args.darshan.resolve()}",
                            f"DARSHAN_LOGFILE={(logs / 'ior.darshan').resolve()}",
                            f"DARSHAN_CONFIG_PATH={config_file.resolve()}",
                            "DXT_ENABLE_IO_TRACE=1"]
                write_json(folder / "command.json", cmd)
                run(cmd, timeout=86400, env=env, artifacts=folder)
                after = counters(config, row["cell"], devices[row["media"]], interface)
                write_json(folder / "counters.json", {"before": before, "after": after})
                field = "read_bytes" if row["operation"] == "read" else "written_bytes"
                moved = sum(after["targets"][k][field] - before["targets"][k][field]
                            for k in before["targets"])
                direction = "rx_bytes" if row["operation"] == "read" else "tx_bytes"
                network = after["network"][direction] - before["network"][direction]
                if min(moved, network) < .8 * row["total_bytes"]:
                    raise RuntimeError(f"insufficient observed backend/network traffic: {moved}, {network}")
                native = verify_summary(summary, row)
                files = actual_files(base, row["processes"])
                placement = {}
                verify_placement(files, {t["id"] for t in config["cells"][row["cell"]]["targets"]}, placement)
                write_json(folder / "placement.json", placement)
                log_files = sorted(str(p) for p in logs.glob("*.darshan"))
                if not log_files:
                    raise RuntimeError("Darshan produced no logs")
                check = subprocess.run([sys.executable, str(args.dxt_validator)],
                    input=json.dumps({"row": row, "logs": log_files, "summary": native,
                                      "files": [str(f) for f in files]}),
                    text=True, capture_output=True, check=True, timeout=600)
                validation = json.loads(check.stdout)
                if validation.get("valid") is not True:
                    raise RuntimeError("DXT validator did not confirm complete trace and expected I/O")
                write_json(folder / "dxt-validation.json", validation)
                record.update({"status": "validated", "elapsed_seconds": time.monotonic() - started})
            except BaseException as error:
                record.update({"status": "failed", "error": str(error),
                               "elapsed_seconds": time.monotonic() - started})
                raise
            finally:
                write_json(folder / "result.json", record)
                timings.append(record)
                write_json(output / "timings.json", timings)
    finally:
        errors = []
        for media in plan_ior.MEDIA:
            try:
                mapping = throttle.desired(config, media + "_A", "F", 1, devices[media])
                throttle.change(mapping, clear=True)
                throttle.restore_pools(config, media + "_A", args.pool_state)
            except Exception as error:
                errors.append(f"{media}: {error}")
        write_json(output / "restoration.json", {"errors": errors})
        if errors:
            raise RuntimeError("restoration incomplete: " + "; ".join(errors))


if __name__ == "__main__":
    main()
