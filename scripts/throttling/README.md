# Workload-configured BeeGFS throttling

`throttle.py` applies read and write ceilings to storage services and restores
saved pool membership on clear. Its default configuration is `fsd.json`; use
`--config PATH` and a separate `--state PATH` for another workload. It does not
create experiment pools, stage files, run workloads or drop caches. Existing
DLIO runners still use their own throttle code.

From the repository root on the BeeGFS client:

```sh
# Before creating experiment pools, save the live baseline for all cells.
python3 scripts/throttling/throttle.py --save-pools

# Offline preview using recorded device paths; no cluster access or changes.
python3 scripts/throttling/throttle.py --cell hdd_A --condition D --ratio 1.5 --plan

# Apply D, then switch to S without specifying the previous condition.
python3 scripts/throttling/throttle.py --cell hdd_A --condition D --ratio 1.5
python3 scripts/throttling/throttle.py --cell hdd_A --condition S --ratio 3

# Remove caps and return selected cell's targets to saved original pools.
python3 scripts/throttling/throttle.py --cell hdd_A --clear
```

`--save-pools` records each configured target's current pool in
`fsd-pool-state.json` and refuses to overwrite it. Save it before moving any
targets; a snapshot of already-created experiment pools is not a baseline.
If you missed that point, do not guess the original pools: recover and verify
the real baseline separately before running `--clear`. Keep the file safe until
every cell is restored; use a fresh state path for a new experiment.

For application, the tool queries BeeGFS pool membership and requires exactly
one pool containing precisely the selected cell's targets. It checks each
target ID and live mount, resolves its whole disk, and reads the current
service limits. It then replaces the selected devices' limits while retaining
other devices' systemd read and write settings, and checks the selected
devices' kernel `io.max` entries. No previous condition needs to be supplied.
The planned device paths are only recorded examples; live paths are resolved
again before an apply or clear.

**Coordinate before use.** Systemd's per-device property lists are reset and
reapplied on each host, so unrelated limits are briefly cleared even though
their values are retained. Do not run this while another workload depends on
those limits, or concurrently with another throttle manager. An SSH/systemd
failure can leave partial changes, including missing unrelated limits. The tool
prints original limits before modifying anything; save its output, stop
workloads and inspect every affected host before manual recovery if it fails.
It cannot guarantee preservation of out-of-band cgroup changes or concurrent
updates. It requires SSH and passwordless sudo.

Clear uses the saved per-target pool IDs, not an assumption that all targets
belong in BeeGFS's Default pool. It refuses missing targets or destination
pools and refuses to take targets from unrelated shared pools. A failed move can
leave partially restored targets; inspect pool state and recover manually if
the safety checks prevent a retry. It does not delete experiment pools or
restore previous throttle values.

Target directories are assumed to be `<mount>/beegfs_storage/targetNumID`.
The tool has not been validated on the live cluster; verify this convention,
pool-list parsing and systemd behavior before experimental use.
