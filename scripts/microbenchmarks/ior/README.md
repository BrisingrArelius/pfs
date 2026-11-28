# FSD IOR benchmark

`run_ior.py` executes IOR and records per-case timings for the estimator. It
requires pre-created, exclusively reserved FSD A pools and their previously saved
baseline pool-state file. **Not yet live validated**: do not use for production
results until the site-specific probe and DXT validator below are implemented
and the complete safety and restoration flow has been reviewed on the cluster.

```sh
python3 scripts/microbenchmarks/ior/plan_ior.py pilot > pilot-plan.json
python3 scripts/microbenchmarks/ior/plan_ior.py full > full-plan.json
python3 scripts/microbenchmarks/ior/plan_ior.py estimate pilot-timings.json
python3 -m unittest discover -s scripts/microbenchmarks/ior/tests -v
```

The actual runner interface (not a dry run):

```sh
python3 scripts/microbenchmarks/ior/run_ior.py --mode pilot --run-id ior-pilot-01 \
  --probe /path/to/probe-helper --dxt-validator /path/to/dxt-validator \
  --darshan /path/to/libdarshan.so --pool-state /path/to/fsd-pool-state.json --reserved
python3 scripts/microbenchmarks/ior/plan_ior.py estimate \
  results/microbenchmarks/runs/ior-pilot-01/timings.json
```

`--reserved` is an explicit confirmation of exclusive host/disk access; cache
drops are host-wide. The runner never creates the experiment pools: they must
already match `scripts/throttling/fsd.json` exactly. It stages read datasets,
keeps results and IOR data, applies cap conditions, drops caches on anjuna2
and all four colvas, records local IOR output/summary, Darshan logs, placement,
NIC/device counters and timings, and clears/restores saved pool membership
afterward. A failure stops the run; inspect `restoration.json` and live state.
It currently does **not** resume interrupted studies or automatically remove
its retained data. Preserve it until manually reviewed.

Two site-specific safety helpers are mandatory and **are not included**:

- `--probe` reads JSON `{"row": ..., "target_rates": {host: {device: bytes_per_second}}}`
  on stdin and returns a JSON object mapping every target ID (string) to its
  independently measured rate in bytes/s. It must safely measure each selected
  target under the storage-service cgroup, using the workload access pattern,
  without destructive raw-device writes. The runner checks the returned values
  are within 10% of caps. This check alone cannot establish significance of
  a 1.1:1 separation.
- `--dxt-validator` reads JSON `{"row": ..., "logs": [...], "summary": ...}`
  on stdin and returns `{"valid": true}` only after checking DXT completeness,
  operation counts and actual transferred bytes against aggregate counters.
  Any other result or nonzero exit fails the run.

The helpers must independently perform these checks; never use a stub that
returns expected values. The tool currently does not independently verify
workload noise, counter-derived cache effectiveness, IOR random geometry,
fsync semantics or trace correctness beyond the validator contract. Those gaps
must be closed before treating a pilot as scientifically valid.

The full plan is 28 cases × two media × nine F/S/D conditions × three reps =
1,512 runs. Four-target A pools, 512 KiB stripe chunks, and 25 MiB/s fast
are intended. F is ratio-independent; its `ratio` is null. Other ratios are
1.1, 1.3, 1.5 and 3. See `docs/specs/FSD_Throttled_Pools.md`.

The pilot selects 12 of the 28 cases across both media, F and S/D at 1.1 and 3,
one repetition: **120 runs**. It includes both operations, sequential/random,
4 KiB through 4 MiB, one/eight ranks and 100 MiB/1 GiB/10 GiB. It is a
timing/feasibility pilot, not the final three-repetition experiment.

`estimate` accepts a JSON array of the planned run objects with additional
`status: "validated"` and `elapsed_seconds` fields. Elapsed time must include
all per-run safeguards including device probes, cache drops, counters, IOR and
validation. It takes medians for exact matches and uses nearest measured
operation/medium/condition proxies for missing cases, scaling total elapsed
linearly with bytes and using the nearest ratio. It lists each proxy and counts
missing runs. This is **rough**, especially for HDD seeks, small I/O, fixed
overhead and 8-process cases; it has no uncertainty interval and excludes
one-off setup, preparation, restoration, failures and contingency. It cannot
replace a measured pilot. Never mark an unverified timing as validated.
