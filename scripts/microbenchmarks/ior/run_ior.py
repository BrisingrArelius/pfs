#!/usr/bin/env python3
"""Run the FSD IOR matrix using separate fast, slow and mixed pools."""
import argparse
from contextlib import nullcontext
import errno
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import random
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

import plan_ior
import pool_layout
from run_control import PauseRequested, RunControl

ROOT = Path(__file__).resolve().parents[3]
THROTTLE_PATH = ROOT / "scripts/throttling/throttle.py"
spec = importlib.util.spec_from_file_location("fsd_throttle", THROTTLE_PATH)
throttle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(throttle)
HOSTS = ("colva1", "colva2", "colva3", "colva4")
SHARED = Path("/mnt/beegfs/pfs")
RESULTS = ROOT / "results/microbenchmarks/runs"


def run(argv, timeout=3600, env=None, artifacts=None, input_text=None, stop=None):
    if stop is not None:
        stop.check()
    stdin_context = (tempfile.TemporaryFile() if input_text is not None
                     else nullcontext(subprocess.DEVNULL))
    with stdin_context as stdin:
        if input_text is not None:
            stdin.write(input_text.encode())
            stdin.seek(0)
        proc = subprocess.Popen([str(v) for v in argv], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env, start_new_session=True,
                                stdin=stdin)
    try:
        if stop is None:
            out, err = proc.communicate(timeout=timeout)
        else:
            end = time.monotonic() + timeout
            while True:
                stop.check()
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    out, err = proc.communicate(timeout=min(0.25, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
        if artifacts:
            (artifacts / "stdout.txt").write_bytes(out)
            (artifacts / "stderr.txt").write_bytes(err)
        raise
    if artifacts:
        (artifacts / "stdout.txt").write_bytes(out)
        (artifacts / "stderr.txt").write_bytes(err)
    if proc.returncode:
        details = [f"command failed (exit {proc.returncode}): {shlex.join(map(str, argv))}"]
        if artifacts:
            details.append(f"Full stdout and stderr: {artifacts}")
        for label, data in (("stdout", out), ("stderr", err)):
            tail = data.decode(errors="replace").strip()[-2000:]
            if tail:
                details.append(f"{label} tail:\n{tail}")
        raise RuntimeError("\n".join(details))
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


def darshan_config(row):
    transfers_per_rank = row["total_bytes"] // (row["processes"] * row["transfer_bytes"])
    # DXT has its own budget in 1 KiB record units, separate from MODMEM.
    # Reserve 64 bytes per I/O for the trace segment and buffer growth.
    dxt_records = max(65536, (transfers_per_rank + 15) // 16)
    return ("MOD_ENABLE POSIX,DXT_POSIX\nMODMEM 512\n"
            f"MAX_RECORDS 65536 POSIX\nMAX_RECORDS {dxt_records} DXT_POSIX\n")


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


def cache_drop(stop):
    # Deliberately host-wide: requires an exclusive reservation.
    stop.check()
    run(["sudo", "-n", "sh", "-c", "sync && printf 3 > /proc/sys/vm/drop_caches"], 120)
    for host in HOSTS:
        stop.check()
        ssh(host, "sudo", "-n", "sh", "-c", "sync && printf 3 > /proc/sys/vm/drop_caches")
    stop.check()


def counters(config, cell, resolved, interface, stop):
    result = {"network": {}, "targets": {}}
    for direction in ("rx_bytes", "tx_bytes"):
        result["network"][direction] = int(
            (Path("/sys/class/net") / interface / "statistics" / direction).read_text())
    for target in config["cells"][cell]["targets"]:
        stop.check()
        device = Path(resolved[target["id"]]).name
        fields = ssh(target["host"], "cat", f"/sys/class/block/{device}/stat").split()
        result["targets"][str(target["id"])] = {
            "read_bytes": int(fields[2]) * 512, "written_bytes": int(fields[6]) * 512}
    return result


def ior_files(base, n):
    # IOR -F uses a fixed zero-padded rank suffix.
    return [Path(f"{base}.{rank:08d}") for rank in range(n)]


def actual_files(base, n):
    files = ior_files(base, n)
    if any(not f.is_file() or f.is_symlink() for f in files):
        raise RuntimeError(f"Expected IOR file-per-process outputs for {base}")
    return files


def remove_ior_data(files):
    errors = []
    for path in sorted(files):
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            errors.append(str(error))
        else:
            files.remove(path)
    if errors:
        raise OSError("; ".join(errors))


def stripe_targets(info):
    return {int(x) for x in re.findall(r"(?m)^\s*\+\s+(\d+)\s+@", info)}


def verify_placement(files, expected_targets, evidence, stop=None):
    for path in files:
        if stop is not None:
            stop.check()
        info = ctl("--getentryinfo", "--verbose", str(path))
        ids = stripe_targets(info)
        if ids != expected_targets:
            raise RuntimeError(f"{path}: actual targets {ids}, expected {expected_targets}")
        evidence[str(path)] = info


def wait_for_pool(directory, expected_targets, timeout=120, stop=None):
    """Wait for this directory's metadata server to allocate the full stripe."""
    started = time.monotonic()
    while True:
        if stop is not None:
            stop.check()
        try:
            fd, probe = tempfile.mkstemp(prefix=".placement-check-", dir=directory)
        except OSError as error:
            if error.errno != errno.EREMOTEIO:
                raise
            detail = str(error)
        else:
            try:
                os.close(fd)
                info = ctl("--getentryinfo", "--verbose", probe)
                actual = stripe_targets(info)
                if actual == expected_targets:
                    return {"elapsed_seconds": time.monotonic() - started, "entryinfo": info}
                detail = f"allocated targets {sorted(actual)}"
            finally:
                Path(probe).unlink()
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise RuntimeError(f"{directory}: BeeGFS could not allocate targets "
                               f"{sorted(expected_targets)} within {timeout}s: {detail}")
        time.sleep(min(2, remaining))


def verify_probe(path, row, config, resolved, evidence=None):
    """Check saturation separately from the bandwidth the workload can achieve."""
    target_map = throttle.desired(config, row["cell"], row["condition"], row["ratio"] or 1, resolved)
    payload = {"row": row, "target_rates": target_map,
               "targets": config["cells"][row["cell"]]["targets"]}
    completed = subprocess.run([sys.executable, str(path)], input=json.dumps(payload), text=True,
                               capture_output=True, check=True, timeout=900,
                               start_new_session=True)
    data = json.loads(completed.stdout)
    expected = {str(t["id"]): target_map[t["host"]][resolved[t["id"]]]
                for t in config["cells"][row["cell"]]["targets"]}
    if evidence is not None:
        write_json(evidence, {"expected_bytes_per_second": expected, "measured_bytes_per_second": data})
    if not isinstance(data, dict) or set(data) != set(expected):
        raise RuntimeError("probe did not return one result per target")
    below_cap = []
    for target, rate in expected.items():
        measured = data[target]
        if not isinstance(measured, dict) or set(measured) != {"cap", "workload"} or any(
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                for value in measured.values()):
            raise RuntimeError(f"invalid probe for target {target}")
        if not .9 * rate <= measured["cap"] <= 1.1 * rate:
            raise RuntimeError(f"target {target} sequential probe {measured['cap']} outside 10% of cap {rate}")
        if measured["workload"] > 1.1 * rate:
            raise RuntimeError(f"target {target} workload probe {measured['workload']} exceeds cap {rate} by >10%")
        if measured["workload"] < .9 * rate:
            below_cap.append(target)
    if below_cap:
        print(f"Workload probe below 90% of cap on targets {', '.join(below_cap)}; "
              "sequential cap checks passed", flush=True)


def verify_target_health(listing, targets):
    for target in targets:
        target_id, host = target["id"], target["host"]
        rows = re.findall(rf"(?m)^[ \t]*{target_id}[ \t]+(\S[^\n]*)$", listing)
        if len(rows) != 1 or not re.match(rf"Online\s+Good\s+.*\b{re.escape(host)}\b", rows[0]):
            state = "; ".join(rows) or "missing from target state listing"
            raise RuntimeError(f"target {target_id} is not Online/Good on {host}: {state}")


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
        ssh(host, "sh", "-c", "command -v fio >/dev/null && command -v dd >/dev/null && "
            "command -v timeout >/dev/null")
    listing = ctl("--liststoragepools")
    names = pool_layout.named_pools(listing)
    members = throttle.parse_pools(listing)
    states = ctl("--listtargets", "--nodetype=storage", "--longnodes", "--state")
    pools, devices, original, allowed = {}, {}, {}, {}
    for media in plan_ior.MEDIA:
        cell = media + "_A"
        selected = pool_layout.configuration(config, cell, "FS")
        verify_target_health(states, selected["cells"][cell]["targets"])
        devices[media] = throttle.resolve_devices(selected, cell)
        original.update(pool_layout.baseline(args.pool_state, devices[media]))
        for condition, ids in zip("FSD", pool_layout.LAYOUT[cell]):
            name = pool_layout.name(cell, condition)
            if name not in names:
                raise RuntimeError(f"missing storage pool {name}; use --create-pools")
            pool = names[name]
            if members[pool] - set(ids):
                raise RuntimeError(f"{name} contains unexpected targets")
            pools[name] = pool
            for target in ids:
                allowed.setdefault(target, set()).add(pool)
    if set(original.values()) & set(names.values()) or set(original.values()) - members.keys():
        raise RuntimeError("saved baseline must refer to existing original, non-experiment pools")
    for target, source in throttle.ownership(members, original).items():
        allowed[target].add(original[target])
        if source not in allowed[target]:
            raise RuntimeError(f"target {target} belongs to unexpected pool {source}")
    route = run(["ip", "route", "get", socket.gethostbyname("colva1")])
    match = re.search(r"\bdev\s+(\S+)", route)
    if not match:
        raise RuntimeError("cannot resolve client interface")
    return pools, devices, match.group(1), original, allowed


def check_space(config, rows):
    """Conservative per-target allowance for the busiest phase."""
    for media in plan_ior.MEDIA:
        selected = [r for r in rows if r["media"] == media]
        if not selected:
            continue
        largest_write = max((r["total_bytes"] for r in selected if r["operation"] == "write"), default=0)
        read_copies = {(r["condition"], r["processes"], r["total_bytes"])
                       for r in selected if r["operation"] == "read"}
        staged = max(sum(size for condition, _, size in read_copies if condition in phase)
                     for phase in ("D", "FS"))
        # Allow for filesystem overhead, skew and the temporary probe file.
        need = (largest_write + staged) // 4 * 2 + 2 * 1024**3
        cell = media + "_A"
        for target in pool_layout.configuration(config, cell, "FS")["cells"][cell]["targets"]:
            text = ssh(target["host"], "df", "-B1", "--output=avail", target["mount"])
            try:
                available = int(text.splitlines()[-1].strip())
            except (ValueError, IndexError):
                raise RuntimeError(f"cannot determine free space for target {target['id']}")
            if available < need:
                raise RuntimeError(f"target {target['id']}: {available} free, need {need} bytes")


def case_key(row):
    return tuple(row[field] for field in ("media", "case_id", "condition", "ratio", "rep"))


def saved_results(output, manifest):
    if json.loads((output / "plan.json").read_text()) != manifest:
        raise RuntimeError("saved plan, pool IDs, or original membership differ; cannot resume")
    restored = json.loads((output / "restoration.json").read_text())
    if restored.get("errors") != [] or restored.get("status", "restored") != "restored":
        raise RuntimeError("previous session did not confirm restoration; inspect restoration.json")
    planned = {case_key(row): row for row in manifest["rows"]}
    completed = {}
    for pattern in ("case-*/result.json", "sessions/session-*/case-*/result.json"):
        for path in output.glob(pattern):
            record = json.loads(path.read_text())
            if record.get("status") != "validated":
                continue
            key = case_key(record)
            row = planned.get(key)
            if row is None or any(record.get(name) != value for name, value in row.items()):
                raise RuntimeError(f"{path}: validated result does not match the saved plan")
            if key in completed:
                raise RuntimeError(f"{path}: duplicate validated result for {key}")
            completed[key] = record
    return completed


def deadline_cutoff(hours):
    try:
        seconds = float(hours) * 3600
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a number of hours") from error
    cleanup_seconds = 10 * 60
    if not math.isfinite(seconds) or seconds <= cleanup_seconds:
        raise argparse.ArgumentTypeError("expected a finite duration longer than the 10-minute cleanup window")
    return time.monotonic() + seconds - cleanup_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--mode", choices=("pilot", "full"))
    action.add_argument("--create-pools", action="store_true",
                        help="create missing A/B pool definitions without moving targets")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true",
                        help="continue a restored run with the same ID and plan")
    parser.add_argument("--deadline", type=deadline_cutoff, metavar="HOURS",
                        help="hours from launch, including the last 10 minutes for cleanup")
    parser.add_argument("--probe", type=Path, default=Path(__file__).with_name("probe.py"))
    parser.add_argument("--darshan", type=Path)
    parser.add_argument("--dxt-validator", type=Path, default=Path(__file__).with_name("validate_dxt.py"))
    parser.add_argument("--pool-state", type=Path)
    parser.add_argument("--reserved", action="store_true",
                        help="confirm all involved hosts and disks are exclusively reserved")
    args = parser.parse_args()
    if args.create_pools:
        if args.resume or args.deadline is not None:
            parser.error("--resume and --deadline require --mode")
        if socket.gethostname().split(".")[0] != "anjuna2":
            parser.error("create pools on anjuna2")
        RESULTS.mkdir(parents=True, exist_ok=True)
        with (RESULTS / ".fsd-ior.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            existing = pool_layout.named_pools(ctl("--liststoragepools"))
            for cell in pool_layout.LAYOUT:
                for condition in pool_layout.SUFFIXES:
                    description = pool_layout.name(cell, condition)
                    if description not in existing:
                        ctl("--addstoragepool", f"--desc={description}")
            print(ctl("--liststoragepools"), end="")
        return
    if not all((args.run_id, args.darshan, args.pool_state)):
        parser.error("--mode requires --run-id, --darshan and --pool-state")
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
        with RunControl(args.deadline) as stop:
            try:
                stop.check()
                pools, devices, interface, original, allowed = preflight(args, config)
                for host in HOSTS:
                    stop.check()
                    if any(throttle.properties(host).values()):
                        raise RuntimeError(f"{host}: existing service caps; refusing to take ownership")
                execute(args, config, rows, pools, devices, interface, original, allowed, stop)
            except PauseRequested as error:
                print(f"Stopped before changing pools or caps: {error}", flush=True)


def phased_cases(rows, pools, original, allowed, namespace, output, stop, staged_files, completed=()):
    def phase_ctl(*args):
        stop.check()
        return ctl(*args)

    order = random.Random(20261128)
    for conditions in ("D", "FS"):
        phase_rows = [row for row in rows if row["condition"] in conditions]
        order.shuffle(phase_rows)
        phase_rows = [row for row in phase_rows if case_key(row) not in completed]
        if not phase_rows:
            continue
        phase_pools = sorted({(row["cell"], row["condition"]) for row in phase_rows})
        destination = original.copy()
        for cell, condition in phase_pools:
            pool = pools[pool_layout.name(cell, condition)]
            for target in pool_layout.LAYOUT[cell]["FSD".index(condition)]:
                destination[target] = pool
        pool_layout.move_targets(phase_ctl, throttle.parse_pools, throttle.ownership,
                                 destination, allowed)
        directories = {}
        for cell, condition in phase_pools:
            stop.check()
            label = pool_layout.name(cell, condition)
            pool = pools[label]
            directory = namespace / label
            directory.mkdir()
            ctl("--setpattern", "--pattern=raid0", f"--storagepoolid={pool}",
                "--numtargets=4", "--chunksize=512k", str(directory))
            info = ctl("--getentryinfo", str(directory))
            if not (re.search(rf"Storage Pool:\s*{pool}\b", info, re.I)
                    and re.search(r"Chunksize:\s*512K\b", info, re.I)
                    and re.search(r"Number of storage targets: desired: 4\b", info)):
                raise RuntimeError(f"unexpected directory stripe: {info}")
            expected = set(pool_layout.LAYOUT[cell]["FSD".index(condition)])
            print(f"Checking placement readiness for {label} (pool {pool})", flush=True)
            readiness = wait_for_pool(directory, expected, stop=stop)
            write_json(output / f"readiness-{label}.json", readiness)
            directories[label] = directory
        staged = {}
        for row in phase_rows:
            if row["operation"] != "read":
                continue
            label = pool_layout.name(row["cell"], row["condition"])
            key = (label, row["processes"], row["total_bytes"])
            if key in staged:
                continue
            base = directories[label] / f"input-p{key[1]}-b{key[2]}"
            staging = output / f"stage-{label}-p{key[1]}-b{key[2]}"
            staging.mkdir()
            summary = staging / "summary.json"
            stage_row = {**row, "transfer_bytes": math.gcd(4 * plan_ior.MIB,
                          row["total_bytes"] // row["processes"]), "operation": "write"}
            started = time.monotonic()
            command = ior_command(stage_row, base, summary, prepare=True)
            write_json(staging / "command.json", command)
            staged_files.update(ior_files(base, row["processes"]))
            run(command, timeout=86400, artifacts=staging, stop=stop)
            verify_summary(summary, stage_row)
            files = actual_files(base, row["processes"])
            evidence = {}
            expected = set(pool_layout.LAYOUT[row["cell"]]["FSD".index(row["condition"])])
            verify_placement(files, expected, evidence, stop)
            write_json(staging / "placement.json", evidence)
            write_json(staging / "timing.json", {"elapsed_seconds": time.monotonic() - started})
            staged[key] = base
        for row in phase_rows:
            label = pool_layout.name(row["cell"], row["condition"])
            yield row, directories[label], staged.get((label, row["processes"], row["total_bytes"]))
        remove_ior_data(staged_files)


def execute(args, config, rows, pools, devices, interface, original, allowed, stop):
    """Run D first, then F/S, with independent staging and baseline restoration."""
    output = RESULTS / args.run_id
    namespace = SHARED / ("." + args.run_id)
    manifest = {"mode": args.mode, "rows": rows, "pools": pools,
                "original_membership": {str(target): pool for target, pool in original.items()}}
    completed = {}
    if args.resume:
        completed = saved_results(output, manifest)
        live = throttle.ownership(throttle.parse_pools(ctl("--liststoragepools")), original)
        if live != original:
            raise RuntimeError("live target membership differs from the saved baseline; cannot resume")
        if not namespace.is_dir() or namespace.is_symlink():
            raise RuntimeError(f"missing or invalid run namespace: {namespace}")
    elif output.exists() or namespace.exists():
        raise RuntimeError(f"{args.run_id} already exists; use --resume or a new run ID")
    pending = [row for row in rows if case_key(row) not in completed]
    if not pending:
        print(f"{args.run_id}: all {len(rows)} cases already validated", flush=True)
        return
    stop.check()
    check_space(config, pending)
    stop.check()
    timings = [completed[case_key(row)] for row in rows if case_key(row) in completed]
    if args.resume:
        sessions = output / "sessions"
        sessions.mkdir(exist_ok=True)
        session = Path(tempfile.mkdtemp(prefix="session-", dir=sessions))
        (session / "previous-restoration.json").write_bytes((output / "restoration.json").read_bytes())
        namespace = namespace / session.name
        namespace.mkdir(mode=0o700)
        print(f"Resuming {args.run_id}: {len(timings)}/{len(rows)} already validated; "
              f"new artifacts in {session}", flush=True)
    else:
        output.mkdir(mode=0o700)
        namespace.mkdir(mode=0o700)
        session = output
        write_json(output / "plan.json", manifest)
    write_json(output / "timings.json", timings)
    write_json(output / "restoration.json", {"status": "pending", "errors": []})
    # Failed moves may leave selected targets in Default before the add step.
    recovery = {target: sources | {1} for target, sources in allowed.items()}
    active = {}
    staged_files = set()
    write_files = set()
    outcome = "failed"
    pause_reason = None
    try:
        cases = phased_cases(rows, pools, original, allowed, namespace, session, stop, staged_files, completed)
        for index, (row, directory, input_base) in enumerate(cases, start=len(completed)):
            stop.check()
            print(f"{index + 1}/{len(rows)} {row['media']} {row['condition']} "
                  f"ratio={row['ratio']} {row['case_id']}", flush=True)
            folder = session / f"case-{index:05d}"
            folder.mkdir()
            started = time.monotonic()
            record = {**row, "status": "started"}
            write_json(folder / "result.json", record)
            try:
                selected = pool_layout.configuration(config, row["cell"], row["condition"])
                target_map = throttle.desired(selected, row["cell"], row["condition"],
                                              row["ratio"] or 1, devices[row["media"]])
                active = target_map
                throttle.change(target_map, check=stop.check)
                stop.check()
                # Let the remote probe finish before clearing caps or moving targets.
                verify_probe(args.probe, row, selected, devices[row["media"]], folder / "probe.json")
                stop.check()
                cache_drop(stop)
                before = counters(selected, row["cell"], devices[row["media"]], interface, stop)
                summary = folder / "summary.json"
                base = input_base if row["operation"] == "read" else directory / f"output-{index:05d}"
                cmd = ior_command(row, base, summary)
                logs = folder / "darshan"
                logs.mkdir()
                config_file = folder / "darshan.conf"
                config_file.write_text(darshan_config(row))
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(("DARSHAN_", "DXT_")) and k != "LD_PRELOAD"}
                # Instrument IOR ranks, not the mpirun process itself.
                cmd[3:3] = ["env", f"LD_PRELOAD={args.darshan.resolve()}",
                            f"DARSHAN_LOGFILE={(logs / 'ior.darshan').resolve()}",
                            f"DARSHAN_CONFIG_PATH={config_file.resolve()}",
                            "DXT_ENABLE_IO_TRACE=1"]
                write_json(folder / "command.json", cmd)
                if row["operation"] == "write":
                    write_files.update(ior_files(base, row["processes"]))
                run(cmd, timeout=86400, env=env, artifacts=folder, stop=stop)
                stop.check()
                after = counters(selected, row["cell"], devices[row["media"]], interface, stop)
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
                verify_placement(files, {t["id"] for t in selected["cells"][row["cell"]]["targets"]},
                                 placement, stop)
                write_json(folder / "placement.json", placement)
                log_files = sorted(str(p) for p in logs.glob("*.darshan"))
                if not log_files:
                    raise RuntimeError("Darshan produced no logs")
                validator_output = folder / "dxt-validator"
                validator_output.mkdir()
                check = run([sys.executable, str(args.dxt_validator)], timeout=600,
                            artifacts=validator_output, stop=stop,
                            input_text=json.dumps({"row": row, "logs": log_files, "summary": native,
                                                   "files": [str(f) for f in files]}))
                validation = json.loads(check)
                if validation.get("valid") is not True:
                    raise RuntimeError("DXT validator did not confirm complete trace and expected I/O")
                write_json(folder / "dxt-validation.json", validation)
                throttle.change(active, clear=True)
                active = {}
                record.update({"status": "validated", "elapsed_seconds": time.monotonic() - started})
            except BaseException as error:
                status = "interrupted" if isinstance(error, PauseRequested) else "failed"
                record.update({"status": status, "error": str(error),
                               "elapsed_seconds": time.monotonic() - started})
                raise
            finally:
                write_json(folder / "result.json", record)
                timings.append(record)
                write_json(output / "timings.json", timings)
            remove_ior_data(write_files)
        outcome = "complete"
    except PauseRequested as error:
        outcome = "paused"
        pause_reason = str(error)
        print(f"Pausing ({pause_reason}); restoring caps and pools...", flush=True)
    finally:
        errors = []
        for host, limits in active.items():
            try:
                throttle.change({host: limits}, clear=True)
            except Exception as error:
                errors.append(f"clear caps on {host}: {error}")
        try:
            pool_layout.move_targets(ctl, throttle.parse_pools, throttle.ownership,
                                     original, recovery)
        except Exception as error:
            errors.append(f"restore pools: {error}")
        restoration = {"status": "failed" if errors else "restored",
                       "outcome": outcome, "errors": errors}
        try:
            remove_ior_data(staged_files | write_files)
        except OSError as error:
            restoration["data_cleanup_error"] = str(error)
        if pause_reason:
            restoration["reason"] = pause_reason
        if session != output:
            write_json(session / "restoration.json", restoration)
        write_json(output / "restoration.json", restoration)
        if errors:
            raise RuntimeError("restoration incomplete: " + "; ".join(errors))
        if "data_cleanup_error" in restoration:
            raise RuntimeError("IOR data cleanup incomplete: " + restoration["data_cleanup_error"])
    if pause_reason:
        validated = sum(result["status"] == "validated" for result in timings)
        print(f"Paused safely: {validated}/{len(rows)} validated. "
              f"Resume with --resume --run-id {args.run_id} and the same mode.", flush=True)


if __name__ == "__main__":
    main()
