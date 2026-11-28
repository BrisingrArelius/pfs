"""FSD pool membership and phase transitions for the IOR campaign."""

import json
import re


LAYOUT = {
    "hdd_A": ((101, 201, 301, 401), (102, 202, 302, 402), (101, 201, 302, 402)),
    "ssd_A": ((104, 205, 305, 404), (105, 206, 306, 405), (104, 205, 306, 405)),
    "hdd_B": ((101, 102, 204, 301, 401, 402), (103, 202, 302, 303, 304, 403),
              (101, 204, 301, 202, 302, 303)),
    "ssd_B": ((104, 105, 206, 307, 404, 406), (106, 107, 205, 305, 306, 407),
              (104, 105, 206, 107, 306, 407)),
}
SUFFIXES = dict(zip("FSD", ("fast", "slow", "mixed")))


def name(cell, condition):
    return f"{cell}_{SUFFIXES[condition]}"


def configuration(base, cell, conditions):
    """Project the existing device inventory onto the requested pool(s)."""
    inventory = {target["id"]: target for entry in base["cells"].values()
                 for target in entry["targets"]}
    # Config B includes targets omitted by the earlier fixed-pool design.
    for target, host, mount, device in (
        (204, "colva2", "/mnt/hdd4", "/dev/sdd"),
        (304, "colva3", "/mnt/hdd4", "/dev/sdd"),
        (107, "colva1", "/mnt/nvme3", "/dev/nvme3n1"),
    ):
        inventory.setdefault(target, dict(id=target, host=host, mount=mount, device=device))
    fast, slow, mixed = LAYOUT[cell]
    members = sorted({target for condition in conditions
                      for target in dict(zip("FSD", (fast, slow, mixed)))[condition]})
    return {"fast_mib_s": base["fast_mib_s"], "cells": {
        cell: {"targets": [inventory[target] for target in members],
               "d_fast": sorted(set(members) & set(fast))}}}


def named_pools(text):
    result = {}
    for pool, description in re.findall(r"(?m)^[ \t]*(\d+)[ \t]+(\S+)", text):
        if description in {name(cell, cond) for cell in LAYOUT for cond in SUFFIXES}:
            if description in result:
                raise RuntimeError(f"duplicate storage pool name: {description}")
            result[description] = int(pool)
    return result


def baseline(path, targets):
    state = json.loads(path.read_text())
    if state.get("version") != 1:
        raise RuntimeError("unsupported pool-state version")
    owners = {}
    for cell in state["cells"].values():
        for key, pool in cell.items():
            target = int(key)
            if target in owners and owners[target] != pool:
                raise RuntimeError(f"conflicting baseline for target {target}")
            owners[target] = pool
    if missing := set(targets) - owners.keys():
        raise RuntimeError(f"saved baseline is missing targets {sorted(missing)}")
    selected = {target: owners[target] for target in targets}
    if any(type(pool) is not int or pool < 1 for pool in selected.values()):
        raise RuntimeError("saved baseline contains invalid pool IDs")
    return selected


def move_targets(ctl, parse_pools, ownership, destination, allowed):
    """Reconcile membership, routing non-default targets through Default."""
    pools = parse_pools(ctl("--liststoragepools"))
    current = ownership(pools, destination)
    if set(destination.values()) - pools.keys():
        raise RuntimeError("destination pool does not exist")
    for target, source in current.items():
        if source not in allowed[target]:
            raise RuntimeError(f"target {target} is in unexpected pool {source}")
    removals, additions = {}, {}
    for target, source in current.items():
        dest = destination[target]
        if source == dest:
            continue
        if source != 1:
            removals.setdefault(source, []).append(target)
        if dest != 1:
            additions.setdefault(dest, []).append(target)
    for option, groups in (("rmtargets", removals), ("addtargets", additions)):
        for pool, targets in groups.items():
            ids = ",".join(map(str, sorted(targets)))
            ctl("--modifystoragepool", f"--id={pool}", f"--{option}={ids}")
    if ownership(parse_pools(ctl("--liststoragepools")), destination) != destination:
        raise RuntimeError("pool membership after transition differs from requested layout")
