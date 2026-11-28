# Guideline: Fast / Slow / Default throttled-pool experiments for any workload

Status: **planned, nothing run yet** (written 2026-11-28).

Purpose: a reusable procedure for measuring how **any** I/O workload behaves on
a fast pool (F), a slow pool (S), and two mixed default pools (D and D-wide),
on all-HDD and all-SSD media, across a sweep of fast:slow bandwidth ratios.
Onboard each workload using §1, then follow §2–§6.
The hardware, pool layouts and throttle values are fixed here. Workload-specific
choices are recorded per workload, using the template in §1.4.

Anything marked **DECISION** is a recommended default the owner has not
confirmed yet.

The workloads already run on this cluster are in Appendix A, as worked
examples. They show how the guideline applies, but they are not its scope.

### The four steps (do them in order for every workload)

| Step | Question | Sections | Main outputs |
|---|---|---|---|
| **1. Application I/O analysis** | What I/O does the workload do? | §1, §6.1 | workload record, P1–P15 per run |
| **2. Application-level pool comparison** | How does the workload do on F and S versus each mixed default, across configs and ratios? **How big is each gain, and when does it shrink?** | §2–§5, §6.2–§6.4 | K1–K11, Q1–Q5 |
| **3. Per-file analysis and file split** | Which files care about fast storage? Does a deliberate F/S split beat either mixed default (and approach all-F)? **By how much, per fast byte?** | §7 | per-file profiles, split proposals, S1–S6, §7.7 numbers |
| **4. Hypotheses, mapped to IOR** | *Why* does a pool or a split win? Does the IOR micro-benchmark evidence back that up? **What generic statements hold across workloads?** | §8 | hypothesis records, H1–H4, generic statements (§8.7) |

Every gain reported in Steps 2 and 3 is **quantified** (§6.4): how large it is,
and how it changes with (a) the fast:slow ratio, (b) how unevenly work is
spread across ranks, and (c) the number of ranks.

Steps 1 and 2 are mechanical. An agent can run them from this document.
Steps 3 and 4 both need **human input**. In Step 3 a human approves the file
splits before they run (§7.4). In Step 4 a human contributes and approves the
hypotheses (§8.0). An agent may draft and check them against data, but it can't
settle them on its own.

---

## 0. Rules for every workload

1. A BeeGFS target belongs to **exactly one** storage pool at a time. F and S
   coexist. D and D-wide reuse their targets, so each runs in its own phase.
   Configurations A and B also share targets and run in separate phases.
2. Pool membership only decides where **new** files go. Existing files keep
   their targets. Throttles are per **block device**, so they apply to every
   file on the device, whatever pool it was written into.
3. Throttles are **ceilings**, not fixed rates (§2.1). Verify every setting on
   the device before a run counts.
4. Drop page caches on the client **and all four storage hosts** before every
   timed run. Server page-cache hits bypass the throttle.
5. Never change throttles or pool membership while a run is in progress.
6. Record the pool state before starting and restore it at the end. Other
   experiments share these targets (§3.4).
7. Every run of a workload must do the **same I/O** as its reference run
   (§1.2). Check the op and byte counts before accepting a run (§6.3).
8. Stage inputs (datasets, checkpoints) **outside timing**, with caps cleared,
   in a directory whose stripe pattern was set before any file was created.
9. Stage separate inputs for each pool and configuration. Pool membership
   changes do not relocate existing files. Reuse a pool's copy across ratios
   only while its target placement remains appropriate.

---

## 1. Step 1: onboarding a new workload (application I/O analysis)

Complete this before scheduling any runs. The answers go into the workload
record (§1.4).

### 1.1 Characterise the workload

| Question | Why it matters |
|---|---|
| What are its I/O phases (read, write, metadata) and their order? | Decides which K figures (§6.2) have data, and whether write caps are needed |
| Ranks or processes, and how many hit storage at once? | Sets concurrent streams, the network check (§2.2) and target contention |
| Total bytes read and written per run; number of files; file sizes | Run-time estimate (§1.3) and staging cost |
| Request size distribution; sequential or random; re-reads | Whether HDDs can reach the cap (§2.3); whether caches can hide the media |
| Does it `fsync` or use direct I/O? | Without either, writes complete in the server page cache and the write cap barely shows |
| Is the I/O deterministic across runs? | Needed for the same-I/O check (rule 7). If it isn't, seed it or check bytes per phase instead of op counts. |
| Can it be traced with Darshan (DXT on)? | Every per-op figure needs per-op start/end. MPI and non-MPI builds log differently. |
| What is its natural metric (bytes/s, samples/s, time to load)? | K1 reports bytes/s; also report the native metric |

### 1.2 Reference run

Run it once **unthrottled** on the target media, traced, with caches cold.
Record:
- op counts and bytes per phase (POSIX and DXT), which become the rule-7
  reference;
- run time and peak network throughput. If it is near the link
  (~280 MiB/s on `anjuna2`), the unthrottled pools can't be told apart, and
  that's why the caps are needed;
- the per-run figure set (§6.1), to confirm the trace is complete.

### 1.3 Estimate run time per cap before committing

For each serialised phase:
`time ≈ bytes_on_busiest_target / cap × contention`,
where contention is between 1 and the number of streams sharing a target.
Sum over the phases a rank performs in order. Do it for the slowest cap
(8.33 MiB/s at 3×). If one slow run exceeds about 1 hour, reduce that workload's
matrix (§5.2) before starting, not halfway through.

### 1.4 Workload record (fill one per workload)

```
name:                 <short tag used in run names>
entry point:          <script / command>
phases:               read | write | read+write (+ order)
ranks / concurrency:  <n ranks> × <streams per rank>
bytes per run:        read <B>, written <B>
reference counts:     reads <n>, writes <n>, opens <n>  (from §1.2)
stripe:               <count> × <chunk>   (default 4 × 512 KiB)
tracing:              Darshan DXT, logs at <path>
fsync / direct I/O:   <yes/no>
native metric:        <e.g. samples/s>
rank-count knob:      <how to run at 1/2/4/8 ranks, or "fixed at n">
work-imbalance knob:  <how to give ranks unequal work, or "none: use IOR (§5.4)">
natural imbalance:    <max/mean bytes per rank, from P6>
est. slowest run:     <minutes at 8.33 MiB/s>
matrix scope:         full | reduced (§5.2: which ratios / configs)
write caps needed:    yes / no
```

---

## 2. Throttling

### 2.1 What the throttle is

It is a **ceiling**. The throttle tool sets the systemd properties
`IOReadBandwidthMax=<device> <B/s>` (and `IOWriteBandwidthMax` for writes) on
`beegfs-storage.service`, which writes `rbps` / `wbps` limits into cgroup v2
`io.max`. That is a token-bucket maximum on bytes per second between that
block device and the storage service.
- The device can run **below** the cap: when idle, when the pattern is
  seek-bound (HDDs), or when streams share it.
- Only I/O that reaches the block device is capped. Server page-cache hits are
  not (rule 4).
- The limit must name the **whole device** (e.g. `/dev/nvme0n1`), not a
  partition. A partition path silently produces no `io.max` rule. Targets on
  partitions: 101–103, 201–204, 301–304, 401–403, 205–206, 305–307, 404.
- History: the first throttled LLM runs capped reads only; the DLIO runs capped
  reads and writes.

Tooling: the [IOR runner](../../scripts/microbenchmarks/ior/run_ior.py)
implements the config A F, S, and matched-D transitions used by §8.4 and
projects each pool's cap map onto the device inventory before calling the
shared throttle code. The
standalone [`throttle.py`](../../scripts/throttling/throttle.py) CLI still uses
the earlier fixed-pool layout; its `--save-pools` command remains suitable for
recording IOR's config A baseline. Other workload runners need their own
integration with the separate-pool procedure.

### 2.2 Ratios and caps

Ratios: **1.1×, 1.3×, 1.5×, 3×**. The 3× point is an upper
sensitivity case, not a claim that this difference is typical in clusters.

**Decided: fix fast at 25 MiB/s and vary slow.** F runs are identical across
ratios, so they are shared within each cell.

| Ratio F:S | Fast cap | Slow cap | Slow cap (B/s) |
|---|---|---|---|
| 1.1× | 25 MiB/s | 22.73 MiB/s | 23831273 |
| 1.3× | 25 MiB/s | 19.23 MiB/s | 20164923 |
| 1.5× | 25 MiB/s | 16.67 MiB/s | 17476267 |
| 3× | 25 MiB/s | 8.33 MiB/s | 8738133 |

Fast cap in B/s: 26214400.

**Network check (per workload):** compare the sum of the caps on the targets
the workload can use concurrently against `0.6 × link` (168 MiB/s). Use the
pool's total cap as an upper bound if concurrent placement is unknown. At
1.1×, A's wide default totals about 191 MiB/s and B's about 286 MiB/s, which
exceeds the measured 280 MiB/s link for B. Keep the same per-target caps in
both defaults, measure NIC traffic, and flag network-limited results when
interpreting pool-size effects.

**Write caps:** the shared tool applies the same values as `wbps` for every
condition, including read-only workloads. Clear both directions during untimed
staging (rule 8).

### 2.3 Throttle verification gate (before any timed run, every ratio)

1. `show`: every experiment target's whole device has the expected `rbps` /
   `wbps`, and no stale rule is on any other device.
2. Verify each device's cap with a direct-I/O sequential probe large enough
   to saturate the cap in the requested direction. The observed rate must be
   within ±10% of the configured cap. Separately measure a direct-I/O probe
   with the workload's dominant request size and pattern (§1.1). A positive
   workload rate below the cap is valid: report the observed fast and slow
   rates and flag cases where the effective separation cannot be resolved.
   A workload probe more than 10% above the cap fails verification. Repeat
   probes to resolve close ratios such as 1.1×; do not infer the effective
   separation from the configured caps alone. Small random HDD I/O may run
   below both the fast and slow caps.
3. Around each run, snapshot block-device read/write counters on all storage
   hosts and the client NIC counters. These are the evidence that the cap set
   the result, not caching or the network (K9).

---

## 3. Hardware and pool layout (fixed for all workloads)

### 3.1 Targets (27 usable; 207 offline and excluded everywhere)

| Host | HDD targets | NVMe targets | OS disk |
|---|---|---|---|
| colva1 | 101–103 → `/mnt/hdd2..4`, `/dev/sdb1..sdd1` | 104–107 → `/mnt/nvme0..3` (devices resolved at apply time) | `/dev/sda` |
| colva2 | 201–204 → `/mnt/hdd1..4`, `/dev/sda1..sdd1` | 205–206 → `/mnt/nvme1..2`, `/dev/nvme1n1p1..nvme2n1p1` (207 offline) | `/dev/nvme0n1` |
| colva3 | 301–304 → `/mnt/hdd1..4`, `/dev/sda1..sdd1` | 305–307 → `/mnt/nvme1..3`, `/dev/nvme1n1p1..nvme3n1p1` | `/dev/nvme0n1` |
| colva4 | 401, 402, 403 → `/mnt/hdd1`, `/mnt/hdd3`, `/mnt/hdd4` on `/dev/sda1`, `/dev/sdc1`, `/dev/sdd1` | 404 → `/dev/nvme0n1p1`; 405–407 → whole `/dev/nvme1n1..nvme3n1` | `/dev/sdb` |

14 HDDs: 101, 102, 103, 201, 202, 203, 204, 301, 302, 303, 304, 401, 402, 403.
13 NVMe: 104, 105, 106, 107, 205, 206, 305, 306, 307, 404, 405, 406, 407.

colva1's NVMe numbering does not follow target order and can change on reboot.
Always resolve target → device at apply time (`targetNumID` in each
`storeStorageDirectory`).

Client: `anjuna2`, one 2.5 GbE link, about 280 MiB/s measured.

### 3.2 Configurations (locked)

There are two **major** configs (HDD, SSD) and two **minor** configs (A, B).
Each cell has separate F (all fast) and S (all slow) pools, and two mixed
default baselines. **D** matches the target count of F or S; **D-wide** doubles
it to represent a user who leaves all of those OSTs available in one pool
instead of assigning files to separate fast and slow pools.
Create uniquely named pools `hdd_A_fast`, `hdd_A_slow`, `hdd_A_mixed`,
`ssd_A_fast`, `ssd_A_slow`, `ssd_A_mixed`, and the corresponding six names
with `B` in place of `A`. Name the wide defaults `hdd_A_mixed_wide`,
`ssd_A_mixed_wide`, `hdd_B_mixed_wide`, and `ssd_B_mixed_wide`. These are
experiment pools that simulate unpooled placement; the shared BeeGFS `Default`
(pool 1) is not the control. Overlapping pools must be empty when their
targets belong to another phase. Use the recorded IDs from the live listing.

**Config A: one target per host in F and S**

| Media | F (4) | S (4) | Matched default D (4): fast · slow | Wide default D-wide (8): fast · slow |
|---|---|---|---|---|
| HDD | 101, 201, 301, 401 | 102, 202, 302, 402 | 101, 201 · 302, 402 | 101, 201, 301, 401 · 102, 202, 302, 402 |
| SSD | 104, 205, 305, 404 | 105, 206, 306, 405 | 104, 205 · 306, 405 | 104, 205, 305, 404 · 105, 206, 306, 405 |

**Config B: original seeded selection**

| Media | F (6) | S (6) | Matched default D (6): fast · slow | Wide default D-wide (12): fast · slow |
|---|---|---|---|---|
| HDD | 101, 102, 204, 301, 401, 402 | 103, 202, 302, 303, 304, 403 | 101, 204, 301 · 202, 302, 303 | 101, 102, 204, 301, 401, 402 · 103, 202, 302, 303, 304, 403 |
| SSD | 104, 105, 206, 307, 404, 406 | 106, 107, 205, 305, 306, 407 | 104, 105, 206 · 107, 306, 407 | 104, 105, 206, 307, 404, 406 · 106, 107, 205, 305, 306, 407 |

The B selection used Python `random.Random(20261128)`: sample twelve targets
per medium in §3.1 order, assign the first six to F and the remaining six to
S, then sample three from each for D. The unused B targets (HDD 201 and 203;
SSD 405) remain outside the experiment pools and unthrottled. Target 207
remains excluded.

Both defaults use the same fast:slow ratio and keep fast/slow assignments for
shared targets. Keep the workload and file stripe count/chunk size fixed
between them. The wider pool gives BeeGFS more eligible OSTs across files;
with stripe count 4, a single file still uses four targets.

### 3.3 Confounds built into the configs (report them in every result)

- **Pool size vs stripe count.** In config A each matched pool has 4 targets. With
  stripe 4, every file uses every target, and all concurrent streams share all
  of them. If a workload's stripe count is not 4, recompute the stripe
  composition before interpreting D.
- **Stripe composition matters.** With stripe count 4, A's matched D files have two
  slow targets; B's D pool has only three fast targets, so every four-target
  stripe includes at least one slow target.
  Actual requests need not touch every stripe member; D ≈ S is a hypothesis,
   not an assumed outcome. D-wide can place all four stripes on targets of
   either class; record actual placement and access patterns.
- **Config B is symmetric but wider than A:** F, S and D each have six
  targets, so the pool-aggregate ratio equals the per-target ratio. With
  stripe 4, each file uses only 4 of the 6 targets. A/B also change target
  membership and host distribution, so compare A and B only at the same
  per-target ratio.
- **Uneven target fill** (e.g. 307 was 39% full while its siblings were at
  1–5%) can bias BeeGFS's target choice when the pool is wider than the stripe.
  Record each file's real targets (§4 step 4).

### 3.4 Pools and coordination

- Use new pool IDs (next free; recorded in the run log). Don't reuse pools
  that other experiments own (11/12, 14–18 at the time of writing).
- Save `beegfs-ctl --liststoragepools` as the restore reference, and re-read
  the live state rather than trusting any table in a document.
- Moving targets out of the shared Default pool (pool 1) changes where other
  users' new files land. Coordinate before taking any target.

---

## 4. Procedure per cell (major × minor), from the client

F and S can coexist per cell; D and D-wide each use overlapping targets and
run in separate phases.
Complete A before B; runs are sequential because they share the client and link.

1. **Preflight:** tracing works, the cache-drop helper works on every host, no
   other load, pool state recorded with `throttle.py --save-pools` before
   creating experiment pools, all throttles cleared.
2. **Default phases:** configure D, set the directory stripe, and stage its
   inputs with caps cleared. Run all ratios. Then move the targets to D-wide
   and repeat with separately staged inputs and the same stripe geometry.
3. **F/S phase:** move the targets into F and S, set their stripes, and stage
   separate F and S inputs. Perform their timed reads and writes.
4. **Verify placement:** for every input file, list its real targets
   (`beegfs-ctl --getentryinfo`; the helper `file_targets` in
   `llm_workload_version2/env_v2.sh` parses the indented target lines
    correctly). Assert they are inside the cell's pool and save the map.
5. **Within each phase:** apply caps, pass the gate (§2.3), and run cases in
   randomized order with caches dropped before each run. Verify placement.
   Write outputs are isolated or reset; read back only the matching invocation.
6. **Restore:** clear limits and restore original pool membership from the
   saved baseline. Preserve evidence and copies as decided.

---

## 5. Run matrix

### 5.1 Full matrix (default for every workload)

Per cell: **F × reps + (S + D + D-wide) × ratios × reps**. With 4 ratios and
3 reps, that is **3 + 12 + 12 + 12 = 39 runs**, or **156 per workload** over 4 cells.
Repetitions describe variance, not significance. Order within a ratio is
randomised.

This assumes fast is fixed (§2.2). If the owner instead varies the fast cap, F
runs per ratio too, giving 48 per cell.

### 5.2 Reducing the matrix (when §1.3 says the full matrix is too long)

Cut in this order, and record the cut in the workload record:
1. Drop config B (keep A, which has the cleanest layout).
2. Keep ratios **1.5× and 3×** and drop 1.1× and 1.3×.
3. Reduce to 2 reps, but never to 1.

### 5.3 Workloads with write phases

A timed write needs write caps on. Perform each write in its pool's phase;
isolate or reset outputs between runs. A workload
that writes and then reads its own output must read that invocation's output.

### 5.4 Extra axes: rank work imbalance and rank count (for §6.4)

The ratio sweep (§5.1) gives axis (a). Two more axes show when a gain
diminishes. Run them on a **reduced grid**: config A, ratios 1.5× and 3×, pools
F, S and D, plus the best naive and best nuanced split from Step 3 once those
exist. 3 reps.

| Axis | Levels | How to vary it |
|---|---|---|
| **(b) work imbalance** across ranks, W = max-rank bytes / mean-rank bytes | 1.0 (balanced), 1.5, 2, 4 | the workload's own knob if it has one (§1.4). Otherwise a synthetic stand-in from the throttled IOR rerun (§8.4): one file per rank, with per-rank sizes in the chosen ratio. Always record the workload's **natural** W from P6. |
| **(c) rank count** N | 1, 2, 4, 8 (up to what the workload allows) | the workload's rank knob. State whether it is **strong scaling** (same total bytes, split more ways) or **weak scaling** (same bytes per rank). Prefer strong scaling for checkpoint reads, and weak for training input. |

Every rank runs on the one client (`anjuna2`), so N also scales client CPU and
NIC contention. Watch K1 against the link line. Any N where F reaches about 80%
of the link is **network-capped**; mark it, and don't use it for media
conclusions.

Runs per workload: (b) 4 levels × 2 ratios × 3 pools × 3 reps = 72; (c) 4 levels
× 2 ratios × 3 pools × 3 reps = 72. F runs don't depend on the ratio, so they
are shared across ratios, which saves about a third. Trim with §5.2 and record
the cut.

---

## 6. Outputs

### 6.1 Per-run figures (any Darshan-traced workload)

Produce the same figure set for every run, so runs can be compared across
workloads. The current implementation is `llm_workload/plot_io.py`, which reads
the `parse_darshan.py` output. It is written for reads; extending it to writes
(same figures, op = write) is part of onboarding the first workload with a write
phase.

| Fig | What it shows | Changes with media? |
|---|---|---|
| P1 | Request-size histogram and CDF, by file kind | No |
| P2 | Size distribution weighted by op count vs by bytes | No |
| P3 | Offset vs time per file (access fingerprint) | Shape no, time axis yes |
| P4 | Per-stream transitions: contiguous / strided / forward-jump / backward-seek | No |
| P5 | Signed seek-gap histogram | No |
| P6 | File × rank access matrix | No |
| P7 | Sharing class (private / partial / full; FPP / SSF / PSF) | No |
| P8 | IOPS and MB/s over time (clock-aligned across ranks) | **Yes** |
| P9 | Per-file activity Gantt | **Yes** |
| P10 | Inter-arrival CDF | **Yes** |
| P11 | Per-file table: ops, bytes, readers, request sizes, fraction touched, amplification | No |
| P12 | Re-reads: once vs repeated, where in each file, LRU reuse-distance curve | No |
| P13 | Bytes per stripe target over time and in total (pass the §4 target map, or it shows slots, not disks) | **Yes** |
| P14 | Per-op service-time histogram and CDF | **Yes** |
| P15 | Latency vs request size (slope = effective bandwidth) | **Yes** |

The media-independent figures must be **identical across all runs of a
workload**. Treat them as a check, not a result.

Latency is the duration of the blocking syscall. It cannot be split into
client, network, server and media components. For workloads with asynchronous
or threaded I/O, say so, since overlapping ops make per-op latency differ from
wall-clock cost.

Run tag: `<workload>_<hdd|ssd>_<A|B>_<F|S|D|D-wide>_r<ratio>_rep<k>`.

### 6.2 Pool comparison figures (every workload)

Draw one set per (workload, major, minor, ratio), with four groups in the
order F, S, D, D-wide and fixed colours everywhere. Show reps as dots and the
median as the bar or line. Every figure writes its numbers to
`compare_stats.json`. A
panel with no data (for example write latency for a read-only workload) is
drawn **empty with the label "no writes in this workload"**, never left out.

| Fig | Metric | Definition |
|---|---|---|
| **K1** | Bandwidth, three panels: read, write, read+write | bytes moved / **slowest** rank's time in that phase (writes include `fsync`). Dashed lines: sum of the pool's target caps, and the link. Native metric (e.g. samples/s) in a side panel. |
| **K2** | Read latency | box (IQR, whiskers p5–p95, log ms) of DXT read service times, pooled over reps; p50/p99 annotated with their spread across reps |
| **K3** | Write latency | same, DXT write segments |
| **K4** | Read+write latency | same, all DXT ops; read and write medians overlaid |
| **K5** | Open latency | `POSIX_F_OPEN_END − F_OPEN_START` for files opened once, else `META_TIME / OPENS` (an upper bound); source labelled per pool |

Figures across ratios and configs:

| Fig | What it shows |
|---|---|
| **K6** | Ratio sweep: x = ratio (nominal and effective), y = phase time normalised to F, lines for S, D and D-wide, one panel per cell |
| **K7** | Latency vs ratio: p50 and p99 (read and write) for F, S, D and D-wide |
| **K8** | HDD vs SSD at the same minor config and ratio: K1 and K2 side by side |
| **K9** | Throttle evidence: measured MB/s per target (from device counters) vs its cap, for every run; flag below 90% |
| **K10** | Mixed-pool composition: number of slow targets in each D and D-wide file's stripe vs that file's I/O time |
| **K11** | Cross-workload summary: S/F, D/F and D-wide/F time at each ratio, one line per workload |

### 6.3 Acceptance checks per run (a failure means rerun; never drop it silently)

- The DXT op count matches Darshan's aggregate counters (no truncation).
  Raise the DXT buffer if needed.
- Op counts and bytes per phase match the workload's reference (§1.2).
- Less than 1% of reads complete under 10 µs (cache cold).
- Every file's targets are inside its pool's target set.
- The throttle gate (§2.3) passed for that ratio, and the device counters agree
  with the caps.

### 6.4 Quantifying the gain, and where it diminishes

Every place a pool (Step 2) or a split (Step 3) is faster must be reported
with the numbers below, never as just "faster". T is the completion time of
the I/O phase on the **slowest rank** (K1's definition), as the median over reps.
At each ratio, report D-wide versus D within each cell to quantify the effect
of more eligible OSTs. Report any F/S file-split gain against both defaults.

**Gain metrics:**

| Metric | Formula | Meaning |
|---|---|---|
| Speedup of X over Y | G = T_Y / T_X | ×-faster; report it with the [min, max] over reps |
| Time saved | 1 − T_X / T_Y | the fraction of wall time removed |
| **Gap recovered** | R = (T_S − T_X) / (T_S − T_F) | 0 = as slow as all-S, 1 = as fast as all-F. The common scale for D and every split. |
| Effective ratio | ρ_eff = T_S / T_F for the I/O-bound part, cross-checked with K9 device rates | the ratio the workload actually experienced. Always plot against ρ_eff as well as the nominal ρ. |
| Significance | a gain counts only if the X and Y rep ranges don't overlap | with 3 reps, this is a non-overlap rule, not a p-value |

**Model to fit** (per pool or split, across the 4 ratios). For each rank r:

`T_r(ρ) = T0_r + I_r · (φ_r + (1 − φ_r) · ρ)`, and `T = max_r T_r`

- T0_r is time that does not scale with the cap: compute, metadata, the
  network-capped part, client overhead.
- I_r is the I/O time rank r would spend if all its data were on F.
- φ_r is a model parameter representing the effective fast fraction of I/O
  time. It is 1 for all-F and 0 for all-S. For D, infer it from measurements;
  a slow stripe member alone does not determine it. For a split it depends on
  placement and access patterns.

Fit T0, I and φ from the ratio sweep (a straight line in ρ per rank, with
intercept T0 + Iφ and slope I(1 − φ)). Report the fitted values. They are what
makes the numbers transferable to other ratios and workloads.

**(a) Fast:slow ratio: when does the gain diminish?**
- All-F over all-S: G = (T0 + ρI) / (T0 + I). It grows almost linearly in ρ
  while I/O dominates (I ≫ T0), and **flattens once T0 dominates**. Report the
  ρ at which G reaches 50% and 90% of its linear prediction.
- A split or D, over all-S: G → **1 / (1 − φ)** as ρ → ∞ (Amdahl). However
  large the ratio, a split that leaves a fraction (1 − φ) of the critical-path
  I/O on S can't do better than that. Report the asymptote and the ρ at
  which 90% of it is reached (the **knee**). Beyond the knee, extra fast:slow
  separation buys almost nothing for that split.
- At the low end: name the **smallest ρ at which the gain is significant**
  (above). Below it, the media difference is lost in noise for this workload.

**(b) Work imbalance across ranks: when does it erase the gain?**
- Only the critical rank counts. Fast storage given to a non-critical rank
  gains **0** until that rank becomes the slowest.
- With imbalance W, a placement that gives every rank the same fast share
  leaves the heavy rank critical. The best placement gives the heavy rank more,
  until the two ranks' predicted times T_r are equal.
- Report G and R at each W for (i) equal-share placement and (ii) work-weighted
  placement. Then report the **W at which equal-share placement loses half its
  gain**.
- If the imbalance comes from compute rather than I/O (a large T0 on one rank),
  every storage gain shrinks. Say which kind of imbalance it was.

**(c) Rank count: does the gain scale to application level?**
- Below the point where the ranks' combined demand reaches the pool's cap
  (N·demand < n_targets·cap), per-op latency dominates. Above it, the pool's
  combined bandwidth cap dominates and G tends to ρ_eff.
- On HDD, more concurrent streams add seeks, so the fast HDDs fall below their
  cap. ρ_eff then drops, and HDD and SSD separate.
- Report G(N), R(N) and per-rank bandwidth for each pool, plus the **N at which
  G peaks or plateaus**.
- **Extrapolation:** beyond the largest N measured, results are model
  predictions (fitted T0, I, φ, plus the cap and network ceilings), not
  measurements. They must be labelled as such. One client NIC caps this
  testbed. At real scale there are many clients, so the network term
  differs. State this every time.

**Figures**

| Fig | What it shows |
|---|---|
| **Q1** | G and R vs ρ_eff, per pool and split, with the fitted model curve and its asymptote; knee marked |
| **Q2** | G and R vs work imbalance W, equal-share vs work-weighted placement |
| **Q3** | G, R and per-rank bandwidth vs rank count N; network-capped points hollow; extrapolation dashed |
| **Q4** | fitted T0, I and φ per pool, split and workload (bar chart, with uncertainty from the reps) |
| **Q5** | one-line summary per finding: gain at 1.5× and 3×, the asymptote, the knee ρ, the W at half gain, and the N at the plateau |

Write all fitted values and summary numbers to `gains.json`, next to
`compare_stats.json`.

---

## 7. Step 3: per-file analysis and file-to-pool split

Step 2 places a whole workload on one pool. Step 3 asks whether some files
deserve fast storage more than others, and whether putting them there
deliberately beats the random mix of D. If it does, by how much, and how close
does it get to all-F while using less fast capacity?

### 7.1 Per-file profile (built from Steps 1 and 2; no new runs)

Build one row per file from the Step 1 trace and the Step 2 F and S runs.
`plot_io.py`'s P11 table and `stats.json["per_file"]` already hold most of the
columns.

| Feature | Source | Why it matters for placement |
|---|---|---|
| bytes read / written; fraction of the file touched | P11 | capacity cost of putting the file on F |
| op count; request-size distribution (count- and byte-weighted) | P1, P2 per file | small ops are latency-bound; large ops are bandwidth-bound |
| transition mix (contiguous / strided / forward / backward) | P4 / `streams.csv` | seek-heavy files suffer most on slow media (§8.2) |
| re-read volume, reuse distance | P12 | re-read bytes may come from cache and hide the media |
| readers and sharing class | P6, P7 | a shared file slows every rank that reads it |
| activity window, order, overlap with other files | P9 | which files are on each rank's critical path, and which run concurrently |
| **per-file I/O time on F and on S** | DXT, Step 2 F and S runs | **sensitivity** = T_S / T_F for this file; the core placement signal |
| **critical-path share** | per-rank sum of file times | a file only matters if it is on the slowest rank's path |
| file size on disk | `ls`, P11 | budget accounting |

Draw **S1**: a per-file heatmap of these features (files as rows, normalised
columns), sorted by sensitivity × critical-path share.

### 7.2 Mechanism: placing individual files

- Placement is **per file**, never part of a file. A file goes wholly to F or
  wholly to S.
- Use separate F and S pools and staged copies from the F/S phase. Build a
  **split directory** containing one
  symlink per file pointing at its fast or slow copy. This resembles the
  approach `cfg_*` used in the first throttled LLM runs. Record
  that symlinks add one extra lookup per open, and compare open latency (K5)
  with the all-F and all-S symlinked controls, not with the plain copies.
- If the workload hard-codes paths or follows directory layouts, use bind
  mounts or a path map instead. Record which one was used.
- If one file holds both hot and cold data, no file-level split can separate
  them. Record this as a finding, not a failure. Example: the LLM per-rank
  layout, Appendix A.1.

### 7.3 Splits to compare

Fix a **fast budget** first: the fraction of the workload's bytes that may sit
on F. **DECISION:** 25%, 50% and 75% of bytes touched; also report the
fraction of files. Every split at a budget must respect it (±1 file).

| Kind | Split | Notes |
|---|---|---|
| Baselines | all-F, all-S, D, D-wide | from Step 2, plus all-F and all-S symlinked controls |
| Naive | **random** | 3 seeds per budget; whole files are placed fast or slow |
| Naive | **largest files first** | fills the budget with size alone |
| Naive | **hottest first** (most bytes read) | the usual tiering rule |
| Nuanced | **sensitivity-ranked** | highest T_S/T_F per byte first (§7.1) |
| Nuanced | **critical-path / rank-balanced** | give every rank an equal fast share. The completion time is set by the slowest rank, so fast storage on one rank alone gains nothing. |
| Nuanced | **phase-aware** | F for files that run concurrently with other slow work (or late, when the network is idle); anti-phase between ranks |
| Nuanced | **latency-class** | small, metadata-heavy or seek-heavy files to F; large sequential streams to S, where the throttle hurts least per byte |
| Nuanced | **human-proposed** | anything the profile suggests that the rows above don't cover |

### 7.4 Human input gate (required before any Step 3 run)

An agent **must not** brute-force every split. For each workload it writes up
to **6 split proposals** in this form, and runs them only after a human has
approved them:

```
split:          <name>
budget:         <% bytes, % files on F>
files on F:     <list>
rationale:      <which §7.1 features drove it and why>
predicted time: <vs all-F, all-S, D and D-wide, with the arithmetic>
risk:           <what would make it fail>
IOR evidence:   <profile(s) from §8.2 that support the rationale>
```

A split whose rationale is "it was naive" is still useful. Naive splits are the
control that shows whether nuance pays.

### 7.5 Matrix

Start with config A (both majors), ratios **1.5× and 3×**, 3 reps, at each
approved budget. That gives (3 naive + up to 6 nuanced + 2 symlinked controls)
× budgets × 2 ratios × 3 reps per cell. Trim with the §5.2 order and record the
cut.

### 7.6 Figures

| Fig | What it shows |
|---|---|
| **S1** | per-file feature heatmap (§7.1) |
| **S2** | per-file T_F vs T_S scatter: distance above y = x is sensitivity; marker size = bytes; colour = rank |
| **S3** | run time per split at each budget, normalised to all-F, with all-S, D and D-wide as reference lines; reps as dots |
| **S4** | per-rank time breakdown per split, stacked by file and coloured F/S, showing balance and the critical path |
| **S5** | gain vs fast budget: one line per split strategy. The best split's curve is the Pareto front. |
| **S6** | predicted vs measured time per split (from the §7.4 proposal), with the y = x line |

Pass criterion for "nuance pays": a nuanced split beats the best naive split at
the same budget by more than the rep-to-rep spread, at both ratios.

### 7.7 Quantifying split gains

For every split, report the §6.4 metrics, plus:

| Metric | Formula | Meaning |
|---|---|---|
| Gap recovered | R (§6.4) | how much of the S→F gap the split captures |
| **Efficiency per fast byte** | E = R / b, where b = fraction of bytes on F | 1 means proportional. Above 1, the split puts fast capacity where it matters; below 1, it wastes it. |
| **Nuance premium** | R_nuanced − R_best naive, at the same budget and ratio | the value of human thinking in Step 3 |
| Asymptote | 1 / (1 − φ_critical), using the split's φ on the critical rank | the best this split can ever do over all-S |
| Predicted vs measured | the §7.4 prediction against the measurement (S6) | calibration of the reasoning |

Then repeat the §6.4 diminishing-returns questions **for the best naive and the
best nuanced split**:
- **ratio:** is the nuance premium stable, growing, or shrinking as ρ grows?
  Below the knee, the premium usually grows. Past it, both splits approach
  their own asymptotes.
- **budget:** E vs b (S5). The budget beyond which E < 1 is the point where
  more fast capacity stops paying for itself.
- **imbalance and rank count** (§5.4 grid): does the split's advantage survive
  uneven ranks and more ranks? A rank-balanced split should gain the most as W
  grows. A sensitivity-ranked split that ignores ranks may lose its premium.

---

## 8. Step 4: hypotheses, and mapping them to IOR micro-benchmarks

---

## 8. Step 4: hypotheses, and mapping them to IOR micro-benchmarks

### 8.0 Human input gate (required)

Hypotheses take thinking, not just data processing. Explaining *why* a pool or
split wins needs knowledge of the application, BeeGFS and the hardware that is
not fully in the traces. So:

1. **A human proposes or approves every hypothesis.** An agent may draft
   candidates from Steps 1–3 and the IOR data (§8.2–§8.3), but each draft is
   `proposed` until a human has reviewed its claim and mechanism.
2. **A human decides which hypotheses get new experiments** (for example, the
   throttled IOR rerun in §8.4, or extra Step 3 splits). An agent does not
   launch runs to test its own hypotheses without approval.
3. **A human sets the status.** An agent may recommend `supported` or
   `refuted` with the numbers, but only a human marks it, after checking that
   the evidence actually tests the mechanism and isn't just a correlation.
4. When the IOR mapping (§8.3) and the workload measurement disagree, a human
   decides which to trust and why. Record that reasoning in the hypothesis
   record.

Record who proposed and who approved each hypothesis (`proposed_by`,
`approved_by`).

### 8.1 Hypothesis record (one per claim)

Every explanation of a Step 2 or Step 3 result is written as:

```
id:           <workload>-H<n>
claim:        <e.g. "D ≈ S because every 4-wide D stripe has an S member">
mechanism:    <what in the I/O path causes it>
workload evidence: <Step 1 features / Step 2–3 numbers, with figure IDs>
IOR evidence: <profile(s) whose features match, and their S/F (or HDD/SSD) ratio>
prediction:   <a number, e.g. "S/F ≈ 1.4× at nominal 1.5×">
falsified if: <the measurement that would refute it>
status:       proposed | supported | refuted | untested   (set by a human, §8.0)
proposed_by:  <human name | agent>
approved_by:  <human name>
```

A claim without an IOR or workload number in its evidence is a guess. Mark it
`untested`.

### 8.2 The IOR reference (what was run, and what it shows)

**What:** the legacy synthetic POSIX suite (`scripts/workloads/legacy/`: the
`profiles_backup.json` profile set and the `posix_synthetic_workload_IOR.py`
wrapper, run by `run_workloads.py`). Each profile is one process
(`mpirun -np 1`), one file, under Darshan, on the **HDD pool vs the SSD pool,
unthrottled**, with about 3 reps. Results:
`results/workloads/legacy/darshan/{hdd,ssd}/` and
`comparison/` (`bandwidth_comparison.png`, `latency_comparison.png`,
`means_only.csv`, `statistics.csv`).

**Profile axes** (name = `<size>_<pattern>_<mix>_<freq>_<filesize>`):

| Axis | Values |
|---|---|
| op size | small = 4 KiB, large = 4 MiB |
| pattern | contiguous, strided (stride 64 KiB small / 1 MiB large), nd_strided (256 KiB), random |
| mix | read_heavy (read ratio 1.0), write_heavy (0.0), mixed (0.5) |
| freq | freq / seldom |
| file size | 102 MB, 1 GB, 10 GB (small random profiles: 102 MB only) |

**Findings: HDD-vs-SSD bandwidth gap (SSD / HDD, from the comparison means):**

| Profile family | 102 MB | 1 GB | 10 GB | Reading |
|---|---|---|---|---|
| large contiguous read | 1.04 | 1.04 | 1.00 | media-blind: both at the ~275 MB/s network limit |
| large strided read | 1.19 | 1.23 | 1.21 | mild seek cost |
| large random read | 1.20 | **1.68** | **1.76** | seek cost grows with file size (longer seeks) |
| small contiguous read | 1.21 | 1.66 | 1.48 | client readahead hides most of it |
| small strided read | 1.59 | **3.35** | **2.25** | worst case: small ops plus seeks over a large file |
| small nd_strided read | 1.08 | 1.10 | 1.39 | low absolute rate (~15–22 MB/s) on both; per-op overhead dominates |
| small random read (freq / seldom / mixed) | 1.02 / 1.51 / 2.19 | — | — | noisy, 102 MB only |
| large contiguous / strided write | 1.06–1.21 | 1.13–1.18 | 1.13–1.15 | **untrustworthy**: up to 533 MB/s, above the link, so this is client page cache (no fsync) |
| small writes (any pattern) | 0.97–1.26 | 0.97–1.32 | 0.94–1.35 | ~12–15 MB/s on both: per-op client cost, not media |

General rule from IOR: **the slow-media penalty grows with seekiness × seek
distance (file size) and shrinks with request size. Large sequential I/O is
media-blind until the throttle, rather than the network, becomes the
bottleneck.** This is what the hypotheses below should test, and possibly
break.

**Caveats (state them in any hypothesis that relies on IOR):**
- Provenance is incomplete (`results/workloads/legacy/README.md`): commands,
  versions and raw-log linkage are partly missing.
- The current wrapper rejects strided and nd_strided, but results for them
  exist. They came from an earlier code path, so treat them as indicative.
- Write bandwidths are inflated by page cache, and the earlier Darshan write
  bandwidth for multi-phase profiles was overstated by about 2× (a known bug).
  **Do not base any write hypothesis on legacy IOR write numbers.**
- Single process only: no concurrency or contention, unlike every real
  workload here.
- Unthrottled HDD vs SSD, not F vs S. The **throttled IOR rerun (§8.4)**
  replaces this table once it exists.

### 8.3 Mapping method: workload files → IOR profiles

1. For each file (or each phase of a file) from §7.1, compute the same
   descriptors as the IOR axes: dominant op size (byte-weighted and
   count-weighted), pattern class (from the P4 transition mix: contiguous ≥ 80%
   → contiguous; mostly forward jumps → strided; backward seeks → random-like),
   read/write mix, file size, and fsync.
2. Match it to the nearest IOR profile(s). If it falls between grid points
   (e.g. a 512 KiB op lies between 4 KiB and 4 MiB), say so and **interpolate
   in log op size**, flagging the gap for the rerun.
3. Predict the file's sensitivity as a time-weighted sum of matched profile
   ratios over its op classes. For example, if 80% of a file's time is in large
   random reads (×1.7) and 20% in small contiguous reads (×1.5), the prediction
   is 1.66×.
4. Predict the application result by summing over each rank's critical path,
   then take the max over ranks.
5. Compare with the measurement (Step 2 and S2/S6). Agreement supports the
   hypothesis; disagreement is a finding. Typical causes: concurrency,
   striping, caches, or the throttle-vs-network crossover.

### 8.4 Throttled IOR rerun (planned; makes the mapping like-for-like)

Use a reduced, IOR-only grid on config A for HDD and SSD, with separate F/S/D
pools and all four §2.2 ratios. Stage separately for each pool; D and F/S run
in different phases. D is the matched default; D-wide is outside this IOR
baseline grid. Keep stripe count and chunk fixed (§1.4); reuse each F
result across ratios. This is a proposed baseline grid, not an instruction to
launch runs:

- **16 single-process profiles:** transfer sizes 4 KiB, 256 KiB, 512 KiB,
  4 MiB × sequential/random × read/write.
- **4 concurrency profiles:** repeat sequential read and write at 256 KiB and
  4 MiB with 8 processes. Use one file per process and the same total logical
  bytes per run as the single-process case. Other process counts, file sizes,
  access patterns and 32 MiB transfers are not in this baseline.
- **8 file-size cases:** for single-process reads, add 100 MiB and 10 GiB
  each for 4 KiB and 4 MiB sequential and random transfers. The 1 GiB cases
  above complete the three-size comparison. For random I/O, specify and
  verify both address range and bytes transferred.
- **1 GiB total logical I/O per measured phase unless specified otherwise**,
  3 repetitions, Darshan DXT.
  Prepare read data outside timing; isolate or reset write data per run. Record
  actual transferred bytes and placement; random access is not assumed to
  cover every byte exactly once.
- Use IOR directly, not the legacy custom C workload. Verify that the installed
  IOR version supports each requested random and multi-process profile and
  record the command, actual I/O geometry and random seed. The legacy strided
  and mixed-phase profiles are excluded rather than relabelled as IOR.
- **Synchronize timed writes** and validate the chosen IOR fsync semantics;
  capture cache drops, placement, device and network counters under Step 2.

There are **28 profile/process/size cases × 2 media × (1 F + 4 S + 4 D)
× 3 repetitions = 1,512 measured runs**. This excludes setup, verification,
failed attempts and the separate **nine-run end-to-end pilot**. The pilot uses
three repetitions each of a 100 MiB SSD mixed random read, a 1 GiB eight-rank
HDD fast sequential write, and a 100 MiB SSD slow sequential read, with 4 MiB
transfers throughout. The offline
[`plan_ior.py`](../../scripts/microbenchmarks/ior/plan_ior.py) prints both
plans and offers a qualified estimate from a broader set of validated
timings. The
[`run_ior.py`](../../scripts/microbenchmarks/ior/run_ior.py) runner uses the
separate A pools, stages per pool, and restores the saved target membership.
See its [README](../../scripts/microbenchmarks/ior/README.md) for named pool
creation and live validation status.

After the rerun, §8.2's table is recomputed as S/F and D/F ratios, and every
hypothesis's IOR evidence is updated.

### 8.5 Figures

| Fig | What it shows |
|---|---|
| **H1** | IOR sensitivity map: heatmap of op size × pattern, colour = slow/fast time ratio, one panel per file size (and per process count after the rerun) |
| **H2** | the same map with each workload file plotted on it (marker = file, size = bytes) |
| **H3** | predicted (from §8.3) vs measured slowdown, per file and per application run, with the y = x line |
| **H4** | hypothesis table: every record from §8.1 with its status |

### 8.6 Worked example: LLM eval read (agent drafts; all need human review per §8.0)

- **eval-H1. The unthrottled pools tie** because the eval read is mostly
  bytes in large (~28 MiB) payload reads, which is media-blind under the
  ~280 MiB/s link (IOR large contiguous: 1.00–1.04×). Measured: 252 / 247 /
  279 MB/s. *The agent recommends supported, pending human review.* The 13% SSD edge fits the 16% of ops that are 512 KiB
  backward-seeking framing reads (IOR large random: 1.2–1.8×).
- **eval-H2. Under throttling, D may approach S** if slow stripe members lie
  on the read's critical path. In config A every 4-wide file has slow members,
  but not every read necessarily touches them. Test with K10 and IOR.
- **eval-H3. No file-level split beats rank-balancing.** Every `.distcp` file
  has the same profile (P11: 20% read, 1.12× amplification), so sensitivity is
  uniform and only the per-rank fast share matters. Prediction: in S3 the
  rank-balanced split equals sensitivity-ranked, and both beat hottest-first.
- **eval-H4. HDD penalty appears with concurrency.** At wider TP, more streams
  seek on the same spindles (METHODS §4.3, "converge low, diverge high").
  Single-process IOR can't show this. The multi-process rerun (§8.4) is the
  test.

### 8.7 Generic statements (the end product of Step 4)

The goal is statements that hold **beyond one workload**. Each one is
quantified and conditional, with the regime where it stops holding stated
explicitly.

Form:
```
statement:   <one sentence, with a number>
holds when:  <conditions: pattern, op size, ρ range, W range, N range, media>
breaks when: <where the effect diminishes or reverses, with the measured knee / threshold>
evidence:    <≥ 2 workloads (Q5 rows) + matching IOR profiles (H1–H3)>
status:      candidate | generic   (human-approved per §8.0)
```

**Promotion rule:** a statement becomes `generic` only when it is quantified in
**at least two different workloads** and agrees with the IOR reference, and a
human has approved it. A statement seen in one workload stays `candidate`.

**Candidate statements to test** (agent drafts, from the model in §6.4 and the
IOR data in §8.2; all need data and human review):
1. **Amdahl bound for splits.** If a fraction φ of the critical rank's I/O is
   on F, the speedup over all-S never exceeds 1/(1 − φ), however large the
   fast:slow ratio. Measure the knee ρ at which 90% of that bound is reached.
2. **Slow stripe members may constrain mixed-condition I/O.** Under uniform
   target selection P(no slow member) = C(n_F, w) / C(n, w): for w = 4,
   0 in both A and B. This is not a prediction of recovered performance:
   test actual placement, request sizes and measured D versus S.
3. **Only the critical rank counts.** The gain equals the gain on the slowest
   rank. With imbalance W, equal-share placement loses most of its gain once
   the non-critical ranks finish within the critical rank's slack.
4. **Media-blind regimes.** When the bottleneck is elsewhere (network, compute,
   client per-op cost), G → 1 for every ρ. IOR evidence: large contiguous reads
   (1.00–1.04×) and small writes (about 1×).
5. **Seek-amplified penalty.** On HDD, the slow-media penalty grows with seek
   frequency, seek distance (file size) and concurrency, and shrinks with
   request size (IOR: large random reads 1.2× at 102 MB vs 1.8× at 10 GB; small
   strided 1.6× vs 3.4×). So ρ_eff < ρ for seek-heavy files on fast HDDs.
6. **Scale moves the regime.** As N grows, a workload moves from
   latency-bound (G < ρ) to cap-bound (G → ρ_eff), and then, at real scale, to
   network- or metadata-bound (G → 1). Report the N of each transition.

---

## 9. Hypotheses to test



## 10. Open decisions (apply to every workload unless its record overrides)

| # | Decision | Recommended default |
|---|---|---|
| 1 | Which cap to vary | **Done:** fix F = 25 MiB/s, vary S |
| 2 | Write caps | same value as the read cap in all timed conditions; cleared during staging |
| 3 | Fast cap if sequential HDD probes miss 25 MiB/s | investigate the cap check; workload probes below the cap are accepted and reported |
| 4 | Pool sizes | **Done:** A matched/wide defaults use 4/8 targets, B uses 6/12; record each file's real targets |
| 5 | Matrix reductions | only by the §5.2 order, recorded per workload |
| 6 | Generalise throttling and `plot_io.py` (writes) | throttle tool implemented; live verification and plot write support remain |
| 7 | Step 3 fast budgets | 25%, 50% and 75% of bytes touched |
| 8 | Step 3 proposals per workload | at most 6 nuanced splits, approved by a human (§7.4) |
| 9 | Throttled IOR rerun scope (§8.4) | reduced 28-case grid, config A, both media, all four ratios; pilot first |
| 10 | Who reviews Step 3 splits and Step 4 hypotheses | the experiment owner; an agent only drafts |
| 11 | Imbalance and rank-count axes (§5.4) | reduced grid: config A, 1.5× and 3×, W ∈ {1, 1.5, 2, 4}, N ∈ {1, 2, 4, 8} |
| 12 | Strong or weak scaling for axis (c) | strong for checkpoint reads, weak for training input; record per workload |
| 13 | When a statement counts as generic (§8.7) | ≥ 2 workloads + IOR agreement + human approval |

---

## Appendix A. Workloads already characterised (worked examples)

### A.1 LLM eval checkpoint read (`scripts/workloads/llm_workload/`)

Record:
```
name:                 eval
entry point:          run/02_eval_read.sh → eval_load.py (stock torch.distributed.checkpoint dcp.load)
phases:               read only (weights ≈ 20% of each file)
ranks / concurrency:  2 (TP2), one synchronous reader per rank
bytes per run:        16.06 GB by the reader, 18.03 GB of POSIX reads (amplification 1.12×)
reference counts:     5,558 reads (Darshan, Default-pool run, Oct 2026)
stripe:               4 × 512 KiB
data:                 llama31_8b + Adam, per-rank layout, saved TP4/PP2/DP1 → 8 × ~10 GB files
                      (run/01_populate.sh, untraced by design)
fsync / direct I/O:   n/a (read only)
rank-count knob:      LOAD_CONFIG=TP1/TP2/TP4/TP8 (strong scaling, same checkpoint;
                      past TP8 the reads duplicate, so amplification is 2× at TP16; METHODS §4.2)
work-imbalance knob:  none in the workload; use the IOR stand-in (§5.4)
natural imbalance:    W ≈ 1.0 (each rank reads 4 full files, P6)
est. slowest run:     re-estimate at 8.33 MiB/s; no pilot yet
matrix scope:         original matched-only plan (108 runs, ~18–36 h)
write caps needed:    no
```
Runtime model: per file ≈ 1.92 GB of payload striped over 4 targets plus
0.30 GB of single-target framing reads, so ≈ 0.78 GB / cap; 4 files per rank.
Contention adds up to 2×.

The unthrottled baseline (one run each on Default pool 1 = 401–407 on colva4
only, HDD pool 3, SSD pool 6) was network-bound:

| | Default | HDD | SSD |
|---|---|---|---|
| C1 read bandwidth (slowest rank) | 252 MB/s | 247 MB/s | 279 MB/s |
| C2 read latency p50 / p99 | 4.8 / 199 ms | 5.2 / 200 ms | 4.2 / 200 ms |
| C3 open latency p50 (16 files) | 1.32 ms | 1.15 ms | 1.59 ms |

Default-pool per-run highlights (P1–P15): 84% of ops are ≤ 512 KiB but carry
only 13.5% of bytes; 57% of transitions are backward seeks; the sharing label
is SSF (7 shared, 2 private files); 99% of re-reads hit in a 3.48 GB LRU; slot
imbalance is 1.24×; 0% of reads were cache hits.

The SSD baseline run logged **3,736** reads against 5,558, so it is not
comparable. That is the failure §6.3 exists to catch.

Figures: `llm_workload/run/results/plots/{Default pool,HDD pool,ssd pool,pool_compare}/`.

Step 3 note: with the default `per-rank` layout, every file mixes hot weights
with cold optimizer state, and all 8 files have the same profile. That leaves
only rank balance for a file split to exploit. Re-saving with
`single_file_per_rank=False` (the `per-shard` layout) puts 80% of the bytes in
files that eval never opens. That is the nuanced split that would put them on S
at no cost (METHODS §4.1), so it is worth onboarding as a second layout.

### A.2 LLM restart read

Same as A.1, but via `run/03_restart_read.sh`, reading 100% of the checkpoint
(about 4.5× the bytes). Re-estimate runtime for the current caps before choosing
the **§5.2 reduction**: config A, ratios 1.5× and 3× (30 runs).

### A.3 LLM checkpoint write (not yet built)

No traced real writer exists: `populate_checkpoint.py` streams a format-exact
checkpoint, but its write pattern is not that of a real save. To onboard it,
write a traced `dcp.save` with `FileSystemWriter(sync_files=True)`, sized to
client RAM. It needs write caps and isolated outputs under each condition.

### A.4 DLIO: ResNet-50, U-Net 3D, reduced CosmoFlow (`scripts/workloads/dlio/`)

Read+write workloads: 8 ranks, 5 epochs, all-rank checkpoints after epochs 2
and 4. They already use read and write caps on 4 fixed SSD
targets, pools 14–18; see `docs/specs/DL_Throttled_SSD.md` and
`docs/findings.md`); the local preset currently uses 45/22.5 MiB/s. Their
existing runners are not yet configured for the §3.2 layout or §2.2 caps and
must be adapted and verified before use. Then measure CosmoFlow's dominant 256 KiB reads
and U-Net's 512 KiB reads in the §2.3 probe. Native metric: samples/s.
U-Net runs are long, so start with the §5.2 reduction.
