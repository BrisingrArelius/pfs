#!/usr/bin/env python3
"""Apply workload-defined BeeGFS storage-service caps without moving pools."""

import argparse
import json
import math
import re
import shlex
import subprocess
from pathlib import Path

SERVICE = "beegfs-storage.service"
PROPERTIES = ("IOReadBandwidthMax", "IOWriteBandwidthMax")
MIB = 1048576
DEFAULT_CONFIG = Path(__file__).with_name("fsd.json")
DEFAULT_STATE = Path(__file__).with_name("fsd-pool-state.json")


def load_config(path):
    config = json.loads(Path(path).read_text())
    fast = config["fast_mib_s"]
    cells = config["cells"]
    if not isinstance(fast, (int, float)) or isinstance(fast, bool) or not math.isfinite(fast) or fast <= 0:
        raise ValueError("fast_mib_s must be positive")
    seen = set()
    for name, cell in cells.items():
        targets = cell["targets"]
        fast_targets = cell["d_fast"]
        ids = [t["id"] for t in targets]
        if not ids or len(ids) != len(set(ids)) or not set(fast_targets) <= set(ids):
            raise ValueError(f"{name}: invalid target or D-fast list")
        for target in targets:
            key = (target["host"], target["mount"])
            if key in seen or not re.fullmatch(r"[A-Za-z0-9_.-]+", key[0]):
                raise ValueError(f"{name}: duplicate device or invalid host: {key}")
            if not re.fullmatch(r"/mnt/[A-Za-z0-9_.-]+", target["mount"]):
                raise ValueError(f"{name}: invalid mount")
            seen.add(key)
    return config


def desired(config, cell_name, condition, ratio, resolved=None):
    if not math.isfinite(ratio) or ratio < 1:
        raise ValueError("ratio must be at least 1")
    cell = config["cells"][cell_name]
    result = {}
    for target in cell["targets"]:
        fast = condition == "F" or (condition == "D" and target["id"] in cell["d_fast"])
        rate = round(config["fast_mib_s"] * MIB / (1 if fast else ratio))
        if rate < 1:
            raise ValueError("rate rounds below one byte/s")
        device = resolved[target["id"]] if resolved is not None else target["device"]
        result.setdefault(target["host"], {})[device] = rate
    return result


def remote(host, *args):
    return subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                           host, shlex.join(args)], check=True, capture_output=True,
                          text=True, timeout=30, start_new_session=True).stdout


def properties(host):
    group = remote(host, "systemctl", "show", "-P", "ControlGroup", SERVICE).strip()
    if not group.startswith("/") or ".." in group.split("/"):
        raise RuntimeError(f"{host}: invalid cgroup {group!r}")
    text = remote(host, "sudo", "-n", "cat", "/sys/fs/cgroup" + group + "/io.max")
    result = {p: {} for p in PROPERTIES}
    for line in text.splitlines():
        parts = line.split()
        if not parts or not re.fullmatch(r"\d+:\d+", parts[0]):
            raise RuntimeError(f"{host}: invalid io.max line: {line!r}")
        try:
            values = dict(field.split("=", 1) for field in parts[1:])
            active = {p: int(values[k]) for p, k in zip(PROPERTIES, ("rbps", "wbps"))
                      if k in values and values[k] != "max"}
        except (ValueError, TypeError) as error:
            raise RuntimeError(f"{host}: invalid io.max line: {line!r}") from error
        if active:
            device = remote(host, "readlink", "-f", "/dev/block/" + parts[0]).strip()
            if not re.fullmatch(r"/dev/[A-Za-z0-9_.-]+", device):
                raise RuntimeError(f"{host}: unable to resolve device {parts[0]}: {device!r}")
            for prop, rate in active.items():
                result[prop][device] = rate
    return result


def verify(host, expected, selected):
    actual = properties(host)
    for prop in PROPERTIES:
        if actual[prop] != expected[prop]:
            raise RuntimeError(f"{host}: {prop}: {actual[prop]} != expected {expected[prop]}")
    group = remote(host, "systemctl", "show", "-P", "ControlGroup", SERVICE).strip()
    if not group.startswith("/") or ".." in group.split("/"):
        raise RuntimeError(f"{host}: invalid cgroup {group!r}")
    text = remote(host, "sudo", "-n", "cat", "/sys/fs/cgroup" + group + "/io.max")
    limits = {parts[0]: dict(field.split("=", 1) for field in parts[1:])
              for line in text.splitlines() if (parts := line.split())}
    for device in selected:
        name = Path(device).name
        device_id = remote(host, "cat", f"/sys/class/block/{name}/dev").strip()
        values = limits.get(device_id, {})
        for prop, field in zip(PROPERTIES, ("rbps", "wbps")):
            rate = expected[prop].get(device)
            if values.get(field, "max") != ("max" if rate is None else str(rate)):
                raise RuntimeError(f"{host} {device}: kernel io.max mismatch: {values}")


def resolve_devices(config, cell_name):
    resolved = {}
    seen = set()
    for target in config["cells"][cell_name]["targets"]:
        host, mount = target["host"], target["mount"]
        actual_id = remote(host, "sudo", "-n", "cat", mount + "/beegfs_storage/targetNumID").strip()
        if actual_id != str(target["id"]):
            raise RuntimeError(f"{host} {mount}: target ID {actual_id}, expected {target['id']}")
        source = remote(host, "findmnt", "-n", "-o", "SOURCE", "--mountpoint", mount).strip()
        parent = remote(host, "lsblk", "-n", "-o", "PKNAME", source).strip()
        device = "/dev/" + parent if parent else source
        if not re.fullmatch(r"/dev/[A-Za-z0-9_.-]+", device):
            raise RuntimeError(f"{host} {mount}: invalid disk path {device!r}")
        # Whole physical disks only: refuse partitions and device-mapper devices.
        kind = remote(host, "lsblk", "-dn", "-o", "TYPE", device).strip()
        if kind != "disk":
            raise RuntimeError(f"{host} {device}: expected a whole disk, got {kind!r}")
        if (host, device) in seen:
            raise RuntimeError(f"{host} {device}: multiple targets share one disk")
        seen.add((host, device))
        resolved[target["id"]] = device
    return resolved


def parse_pools(listing):
    pools = {}
    current = None
    for line in listing.splitlines():
        row = re.match(r"^[ \t]*(\d+)[ \t]+([A-Za-z_]\S*)(?:[ \t]+([\d,]+))?[ \t]*$", line)
        if row:
            current = int(row[1])
            if current in pools:
                raise RuntimeError(f"duplicate pool {current}")
            pools[current] = set()
            if row[3]:
                pools[current].update(int(n) for n in row[3].split(",") if n)
        elif current is not None and re.fullmatch(r"[ \t]*[\d,]+[ \t]*", line):
            pools[current].update(int(n) for n in line.strip().split(",") if n)
    return pools


def verify_pool(config, cell_name):
    text = list_pools()
    targets = {target["id"] for target in config["cells"][cell_name]["targets"]}
    matches = [pool for pool, members in parse_pools(text).items() if members == targets]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one pool with targets {sorted(targets)}; found {matches}")
    return matches[0]


def list_pools():
    return subprocess.run(["sudo", "-n", "beegfs-ctl", "--liststoragepools"],
                          check=True, text=True, capture_output=True).stdout


def ownership(pools, targets):
    result = {}
    for target in targets:
        owners = [pool for pool, members in pools.items() if target in members]
        if len(owners) != 1:
            raise RuntimeError(f"target {target}: expected one pool, found {owners}")
        result[target] = owners[0]
    return result


def save_pools(config, state_path):
    targets = {target["id"] for cell in config["cells"].values() for target in cell["targets"]}
    pools = parse_pools(list_pools())
    owners = ownership(pools, targets)
    state = {"version": 1, "cells": {
        name: {str(target["id"]): owners[target["id"]] for target in cell["targets"]}
        for name, cell in config["cells"].items()}}
    # Never overwrite an earlier baseline, including during an interrupted run.
    with Path(state_path).open("x") as output:
        json.dump(state, output, indent=2)
        output.write("\n")
    print(f"Saved original target pool membership to {state_path}")


def restore_pools(config, cell_name, state_path, check_only=False):
    state = json.loads(Path(state_path).read_text())
    expected_ids = {t["id"] for t in config["cells"][cell_name]["targets"]}
    if state.get("version") != 1:
        raise ValueError("unsupported pool-state version")
    original = {int(target): pool for target, pool in state["cells"][cell_name].items()}
    if set(original) != expected_ids or any(not isinstance(p, int) or p < 1 for p in original.values()):
        raise ValueError("pool-state targets or destination IDs do not match the cell")
    pools = parse_pools(list_pools())
    owners = ownership(pools, expected_ids)
    if any(pool not in pools for pool in original.values()):
        raise RuntimeError("an original destination pool no longer exists")
    # Refuse to take targets from an unrelated shared pool. A partially restored
    # experiment pool can contain only selected targets, enabling safe retries.
    sources = {owners[t] for t in expected_ids if owners[t] != original[t]}
    for source in sources:
        if not pools[source] <= expected_ids or source in set(original.values()):
            raise RuntimeError(f"pool {source} is not an isolated experiment pool")
    if check_only:
        return
    for target in sorted(expected_ids):
        source, destination = owners[target], original[target]
        if source == destination:
            continue
        subprocess.run(["sudo", "-n", "beegfs-ctl", "--modifystoragepool",
                        f"--id={source}", f"--rmtargets={target}"], check=True)
        subprocess.run(["sudo", "-n", "beegfs-ctl", "--modifystoragepool",
                        f"--id={destination}", f"--addtargets={target}"], check=True)
    actual = ownership(parse_pools(list_pools()), expected_ids)
    if actual != original:
        raise RuntimeError(f"pool restoration mismatch: {actual} != {original}")
    print(f"Restored pool membership for {cell_name}: {original}", flush=True)


def change(mapping, clear=False, check=None):
    # io.max exposes effective limits, not all systemd configuration. Never
    # reset service-wide bandwidth properties when unrelated limits exist.
    snapshots = {}
    for host in mapping:
        if check is not None:
            check()
        snapshots[host] = properties(host)
    print(json.dumps({"original_limits": snapshots}, indent=2), flush=True)
    for host, devices in mapping.items():
        for prop in PROPERTIES:
            if set(snapshots[host][prop]) - set(devices):
                raise RuntimeError(f"{host}: unrelated {prop} limits exist; refusing service-wide reset")
    for host, devices in mapping.items():
        if check is not None:
            check()
        if properties(host) != snapshots[host]:
            raise RuntimeError(f"{host}: limits changed during preflight")
        expected = {prop: {device: rate for device, rate in snapshots[host][prop].items()
                           if device not in devices} for prop in PROPERTIES}
        if not clear:
            for prop in PROPERTIES:
                expected[prop].update(devices)
        settings = [f"{prop}={device} {rate}" for prop in PROPERTIES
                    for device, rate in expected[prop].items()]
        remote(host, "sudo", "-n", "systemctl", "set-property", "--runtime",
               SERVICE, "IOReadBandwidthMax=", "IOWriteBandwidthMax=")
        if settings:
            remote(host, "sudo", "-n", "systemctl", "set-property", "--runtime",
                   SERVICE, *settings)
        verify(host, expected, devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="workload JSON (default: fsd.json)")
    parser.add_argument("--state", default=DEFAULT_STATE, help="saved original pool membership")
    parser.add_argument("--cell")
    parser.add_argument("--condition", choices=("F", "S", "D"))
    parser.add_argument("--ratio", type=float)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--clear", action="store_true", help="remove caps on selected targets")
    action.add_argument("--plan", action="store_true", help="print configured rates without cluster access")
    action.add_argument("--save-pools", action="store_true", help="save baseline before creating experiment pools")
    args = parser.parse_args()
    if args.save_pools:
        if args.cell or args.condition or args.ratio is not None:
            parser.error("--save-pools records all cells and takes no condition or cell")
        save_pools(load_config(args.config), args.state)
        return
    if not args.cell:
        parser.error("--cell is required")
    if args.clear and (args.condition is not None or args.ratio is not None):
        parser.error("--clear cannot be combined with --condition or --ratio")
    if not args.clear and (args.condition is None or args.ratio is None):
        parser.error("--condition and --ratio are required unless using --clear")
    if args.clear and args.plan:
        parser.error("--clear and --plan cannot be combined")
    config = load_config(args.config)
    if args.plan:
        mapping = desired(config, args.cell, args.condition, args.ratio)
        print(json.dumps({"configured_rates_bytes_per_second": mapping}, indent=2))
        return
    if not Path(args.state).is_file():
        parser.error("pool state missing; save it before creating experiment pools")
    if args.clear:
        restore_pools(config, args.cell, args.state, check_only=True)
    pool = None if args.clear else verify_pool(config, args.cell)
    resolved = resolve_devices(config, args.cell)
    mapping = desired(config, args.cell, args.condition or "F", args.ratio or 1, resolved)
    print(json.dumps({"pool": pool, "cell": args.cell, "clear": args.clear,
                      "rates_bytes_per_second": mapping}, indent=2), flush=True)
    change(mapping, args.clear)
    if args.clear:
        restore_pools(config, args.cell, args.state)


if __name__ == "__main__":
    main()
