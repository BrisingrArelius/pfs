# FSD IOR benchmark

`run_ior.py` executes IOR and records per-case timings for the estimator. It
requires pre-created, exclusively reserved FSD A pools and their previously saved
baseline pool-state file. **Not yet live validated**: test compatibility and the
complete safety and restoration flow on the cluster before a full campaign.

```sh
python3 scripts/microbenchmarks/ior/plan_ior.py pilot > pilot-plan.json
python3 scripts/microbenchmarks/ior/plan_ior.py full > full-plan.json
python3 scripts/microbenchmarks/ior/plan_ior.py estimate representative-timings.json
python3 -m unittest discover -s scripts/microbenchmarks/ior/tests -v
```

On anjuna2, create the named pool definitions (A and B). This does not move
targets into those pools. Keep the state file saved before any experiment moves:

```sh
python3 scripts/microbenchmarks/ior/run_ior.py --create-pools
```

If the older `hdd_A` and `ssd_A` pools still hold targets, return them to the
original pools with the saved baseline before starting. The runner refuses to
take targets from those pool names or any other unexpected pool. Empty old
pools can remain. Do not resave the baseline from a partially moved layout.

Start the config A runner:

```sh
python3 scripts/microbenchmarks/ior/run_ior.py --mode pilot --run-id ior-pilot-01 \
  --darshan /usr/local/lib/libdarshan.so.0.0.0 \
  --pool-state "$HOME/fsd-ior-pool-state.json" --reserved
```

`--reserved` is an explicit confirmation of exclusive host/disk access; cache
drops are host-wide. The runner assigns targets to the named mixed pools and
runs all D cases first, then moves the targets into the fast and slow pools
and runs F/S. Each pool gets separate read inputs. Config B definitions are
available for other experiments; the IOR matrix runs A only. The runner
keeps the results and logs, applies cap conditions, drops caches on anjuna2
and all four colvas, records local IOR output/summary, Darshan logs, placement,
NIC/device counters and timings, and clears/restores saved pool membership
afterward. IOR write outputs are deleted after each case is validated. Shared
read inputs are deleted when their phase ends. An orderly pause or failure
also removes any temporary IOR data owned by that session. A failure stops
the run; inspect `restoration.json` and live state.

### Pause and continue across reservations

- Press **Ctrl+Q** in the runner's tmux pane to pause. If tmux intercepts the
  binding, send it from another shell with `tmux send-keys -t %PANE C-q`
  (replace `%PANE` with the pane ID), or send `kill -TERM` to the Python
  runner's PID. Ctrl+C also requests a pause. The runner stops local IOR and
  lets an in-flight remote probe or pool operation finish before cleanup.
- Use `--deadline 4` for four hours from launch (fractional hours are allowed).
  The runner starts pausing **10 minutes before** that time for cleanup.
  Leave the reservation active until `restoration.json` reports
  `"status": "restored"`. `SIGKILL` cannot run cleanup.
- Continue with the **same run ID, mode and baseline file**, plus `--resume`.
  For example, with four hours left in the second reservation:

```sh
python3 scripts/microbenchmarks/ior/run_ior.py --mode full --run-id ior-full-01 \
  --darshan /usr/local/lib/libdarshan.so.0.0.0 \
  --pool-state "$HOME/fsd-ior-pool-state.json" --reserved \
  --resume --deadline 4
```

For the first reservation, use the same command without `--resume` and with
that reservation's remaining hours. Resume requires a matching saved plan and
pool IDs, successful previous restoration, live baseline membership, and no
existing bandwidth caps. Validated cases are skipped; unfinished cases are
retried with fresh inputs and outputs as needed. The original logs stay in
place, later attempts go under `sessions/`, and `timings.json` combines
validated timings across reservations.

Two bundled safety helpers run automatically:

- `probe.py` creates a private 64 MiB file on each selected target mount and
  runs two direct FIO jobs inside the BeeGFS storage-service cgroup: 10 seconds
  of 1 MiB sequential I/O in the requested direction, then 20 seconds with the
  case's transfer size and pattern. The sequential rate must be within 10%
  of the cap. A positive workload rate below the cap is accepted and retained in
  `probe.json`; a rate more than 10% above the cap is rejected. The parent removes
  the temporary file. One target is probed at a time. Custom `--probe` helpers
  must return `{"<target id>": {"cap": ..., "workload": ...}}` in bytes/s.
- `validate_dxt.py` compares selected IOR files' aggregate POSIX counters with
  DXT op counts and bytes and checks expected geometry. Incomplete or missing
  records fail the run. The Darshan runtime must be MPI-enabled and compatible
  with the installed IOR/MPI, and Darshan utilities must be on PATH.

The runner checks that both client network and backend-device byte counters
increase by at least 80% of requested data. It cannot establish the absence of
other workload noise or validate actual random-offset geometry or fsync timing.
Inspect traces and IOR semantics before treating the pilot as scientifically
valid. `--probe` and `--dxt-validator` can override the bundled helpers; never
replace them with stubs that return expected values.

The full plan is 28 cases × two media × nine F/S/D conditions × three reps =
1,512 runs. Four-target A pools, 512 KiB stripe chunks, and 25 MiB/s fast
are intended. F is ratio-independent; its `ratio` is null. Other ratios are
1.1, 1.3, 1.5 and 3. See `docs/specs/FSD_Throttled_Pools.md`.

The pilot is an end-to-end check: **three cases, three repetitions each**.
All use 4 MiB transfers:

| Media and cap setting | Total data | Ranks | I/O |
|---|---:|---:|---|
| SSD mixed (3:1) | 100 MiB | 1 | Random read |
| HDD fast | 1 GiB | 8 | Sequential write |
| SSD slow (1.1:1) | 100 MiB | 1 | Sequential read |

The pilot runs the same safeguards as the full matrix. The nine cases spend
18 minutes on probes alone. Their timings are too sparse to estimate the full
campaign.

`estimate` accepts a JSON array of the planned run objects with additional
`status: "validated"` and `elapsed_seconds` fields. Elapsed time must include
all per-run safeguards including device probes, cache drops, counters, IOR and
validation. It takes medians for exact matches and uses nearest measured
operation/medium/condition proxies for missing cases, scaling total elapsed
linearly with bytes and using the nearest ratio. It lists each proxy and counts
missing runs. This is **rough**, especially for HDD seeks, small I/O, fixed
overhead and 8-process cases; it has no uncertainty interval and excludes
one-off setup, preparation, restoration, failures and contingency. It
requires representative measurements beyond the end-to-end pilot.
