# Lua runtime benchmarks

This benchmark suite compares Lua programs across stock Lua, LuaJIT, and Oximond (interpreter and tracing JIT). It covers VM operations, tables, strings, function calls, allocations, real-world kernels, and complete algorithms. Every benchmark prints a deterministic checksum—if any runtime disagrees, the measurement is rejected.

## Quick start (wall time with `run.py`)

Build the release CLI, then run a quick pass:

```sh
cargo build --release -p oximond-cli
python3 benchmarks/run.py --quick
```

By default, `run.py` runs 1 warmup and 7 measured processes per benchmark. Use `--quick` while iterating, then run the full suite through `scripts/heavy.sh -x` before keeping an optimization.

### Common `run.py` examples

```sh
# Filter to one group
python3 benchmarks/run.py --filter 'table/' --quick
python3 benchmarks/run.py --filter 'mineclonia/' --quick

# Pin to an idle CPU with more repeats
scripts/heavy.sh -x python3 benchmarks/run.py \
  --filter 'calls/function' --repeat 15 --cpu 4

# Compare specific runtimes only
python3 benchmarks/run.py --runtime lua --runtime oximond-interpreter --quick

# Fail with exit status 2 if Oximond tracing is >10x slower than the faster of Lua / LuaJIT
python3 benchmarks/run.py --quick --fail-gap 10

# Save JSON and Markdown reports
python3 benchmarks/run.py \
  --json target/benchmarks/results.json \
  --markdown target/benchmarks/results.md
```

Exit codes and overrides:

- Status `0`: All runtimes matched checksums (and passed `--fail-gap` if given).
- Status `1`: Checksum mismatch or missing executable.
- Status `2`: `--fail-gap` threshold exceeded.
- Override executable paths with `LUA_BIN`, `LUA54_BIN`, `LUAJIT_BIN`, or `OXIMOND_BIN`.

### Comparing before and after a change

Copy the baseline release binary before rebuilding, then benchmark both in the same shuffled run:

```sh
cp target/release/oximond /tmp/oximond-before
# Make your change and rebuild:
scripts/heavy.sh cargo build --release -p oximond-cli

scripts/heavy.sh -x python3 benchmarks/run.py \
  --before /tmp/oximond-before \
  --filter 'calls/|table/hash_read|numeric/for_sum' \
  --cpu 4 --repeat 15 \
  --json target/benchmarks/comparison.json
```

The report includes `before-interpreter` and `before-tracing` columns, and JSON reports record executable SHA-256 hashes alongside raw samples.

### Measurement notes

- Wall time intentionally includes parsing, compilation, runtime setup, and execution because startup is part of CLI performance. For a single hot operation, increase `--scale` and use `--repeat 15` or higher.
- Wall time depends on CPU frequency, background load, allocator state, and build flags. Judge performance primarily by retired user instructions (`measure.py`) on a pinned CPU whose SMT sibling (N+8 on this machine) is idle, and report `uptime` alongside your numbers.

### Focused retired-instruction regression checks

These checks verify checksums under Lua 5.1 and fail if tracing mode retires more instructions than the interpreter:

```sh
scripts/heavy.sh -x python3 benchmarks/check_nested_calls.py --cpu 4
scripts/heavy.sh -x python3 benchmarks/check_builtin_calls.py --cpu 4
```

## Counting instructions and allocations (`measure.py`)

While `run.py` measures wall time, `measure.py` measures what Oximond itself executes using `perf stat -e instructions:u` pinned with `taskset -c CPU`.

For each benchmark and mode (`interpreter`, `tracing`, plus `before-interpreter`/`before-tracing` with `--before`), `measure.py` records:

- Median retired user instructions across `--repeat` runs (`--quick` uses 3).
- Table allocations, elided (phantom) table charges/bytes, optimizer counters (`loads_forwarded`, `loads_merged`, `loads_hoisted`), and trace counters (traces compiled, native entries, iterations, exits, side exits, recording aborts by reason).
- Marginal instructions per scale unit with `--warmed` (difference between scales `2N` and `N`, excluding startup, recording, and compilation).
- Binary SHA-256 hashes, `uptime` load average, and CPU/SMT-sibling busy percentages at start.

Every mode must match the stock oracle checksum (`lua5.1` for `lua51`, `lua5.4` for `lua54`, `luajit` for `luajit21`; override with `LUA_BIN`, `LUA54_BIN`, `LUAJIT_BIN`). If an oracle cannot run (or `--no-reference` is set), `oracle` is `null`, `oracle_reason` explains why, and Markdown flags the row as `NO ORACLE`.

### Common `measure.py` examples

```sh
# Check gate status before exclusive perf runs
scripts/heavy.sh --status

# Warmed instruction counts for table & allocation workloads
scripts/heavy.sh -x python3 benchmarks/measure.py \
  --cpu 7 --warmed --filter 'table/hash_read|allocation/' \
  --json out.json --markdown out.md

# Before/after comparison against a saved binary
scripts/heavy.sh -x python3 benchmarks/measure.py \
  --cpu 7 --before /tmp/oximond-before --filter 'table/hash_read'

# Unit tests for measure.py (no binaries required by default)
python3 -m unittest benchmarks/test_measure.py

# Include checksum checks across opt/ workloads, or a live perf test (must run gated)
MEASURE_CHECKSUMS=1 python3 -m unittest benchmarks/test_measure.py
MEASURE_LIVE=1 scripts/heavy.sh -x python3 -m unittest benchmarks/test_measure.py
```

### Optimizer, allocation, and diagnostic flags

| Flag | Purpose |
| --- | --- |
| `--jit-sync` / `--no-jit-sync` | Default **on**: sets `OXIMOND_JIT_SYNC=1` so tracing counts do not depend on background-compiler timing (`--no-jit-sync` unsets it even if exported). Recorded as `jit_sync` in JSON. |
| `--alloc-oximond BIN`, `--alloc-before BIN` | Run once with `alloc-stats` builds to capture deterministic `alloc_count`, `alloc_bytes`, and `alloc_peak_bytes` without polluting normal `instructions:u` counts. (`--alloc-before` requires `--before` and `--alloc-oximond`.) |
| `--gate PCT` | Requires `--before`. Exits with status `3` if median `instructions:u` increases by more than `PCT`% on any benchmark/mode, or if `alloc_count` or `alloc_peak_bytes` increases at all against `--alloc-before`. Also fails if a mode or required count is missing on either side. |
| `--scales 1,2,4` | Measures two or more ascending scales (replacing `--scale`), reports marginal instructions between consecutive scales, and checks trace-plan stability. Marks `status: inconclusive` (with `reasons`) if trace counts differ across scales, any marginal is non-positive, or consecutive marginals drift by more than `--scale-tolerance`% (default `10`). Mutually exclusive with `--warmed`; skipped by `--quick`. |
| `--warmed` | Measures scales `N` and `2N` for `warmed_instructions_per_scale` and runs the trace-plan stability check (`warmed_check`). |
| `--op-stats-oximond BIN`, `--op-stats-before BIN` | Runs once with `--features op-stats` builds (`OXIMOND_OP_STATS=<tmp>`) to collect schema `oximond-op-stats/2` counters (`h1.`–`h6.` in `crates/oximond/src/runtime/op_stats.rs`), histograms (opcodes, operand classes, top 40 opcode pairs), and site tables. Diagnostic `instructions` are stored separately and never compared against normal builds. |

#### Example: Gated instruction + allocation regression check

```sh
# Build and preserve alloc-stats binary (note --no-default-features disables small-blocks)
scripts/heavy.sh cargo build --release -p oximond-cli --no-default-features --features alloc-stats
cp target/release/oximond /tmp/oximond-alloc

# Repeat on the baseline commit to produce /tmp/oximond-before and /tmp/oximond-alloc-before, then run:
scripts/heavy.sh -x python3 benchmarks/measure.py \
  --cpu 7 --repeat 7 \
  --oximond target/release/oximond --before /tmp/oximond-before \
  --alloc-oximond /tmp/oximond-alloc --alloc-before /tmp/oximond-alloc-before \
  --gate 1.0 --filter 'opt/|table/' --json out.json
```

Notes on strict validation:

- Old binaries that omit required `OXIMOND_COUNTERS` keys (`tables_created`, `elided_tables`, `elided_table_bytes`, `traces_compiled`, `native_entries`, `iterations`, `recording_starts`, `traces_recorded`, `loads_forwarded`, `loads_merged`, `loads_hoisted`) fail loudly ("predates ...") rather than substituting zeros. Only `abort.*`, `exit.*`, and `side_exit.*` default to zero when omitted.
- `--op-stats-oximond` and `--op-stats-before` require schema `oximond-op-stats/2` builds; legacy schema 1 reports can only be inspected via the Python API (`validate_op_stats(..., allow_legacy=True)`). A unit test keeps `REQUIRED_OP_COUNTERS` in sync with the Rust counter registry.
- Background compilation threads count toward `instructions:u`; check the spread of `instructions_samples` in JSON when testing `--no-jit-sync`.

## Per-opcode cost with `optrace.py`

The interpreter's fast loop runs near IPC 4 with minimal branch misses, so it is instruction-bound. `optrace.py` measures exact executed instructions per opcode arm (using `gdb`, `nm`, `objdump`, and `addr2line` on a release binary) before spending a full gated benchmark run:

```sh
# Profile a benchmark's fast-loop opcodes
python3 benchmarks/optrace.py target/release/oximond numeric/for_sum

# Disassemble one executed segment at a target address from the report
python3 benchmarks/optrace.py target/release/oximond numeric/for_sum --dump ADDR

# Profile an arbitrary Lua script with custom skip/record window
python3 benchmarks/optrace.py target/release/oximond path/to/script.lua \
  --profile lua54 --skip 50000 --record 1000

# Save or reload a recording
python3 benchmarks/optrace.py target/release/oximond numeric/for_sum --save trace.json
python3 benchmarks/optrace.py target/release/oximond numeric/for_sum --load trace.json
```

`optrace.py` locates the `jmp *%reg` dispatch in `run_fast_activations::<false, false, false>`, runs under `gdb` with ASLR disabled, skips `--skip` dispatches (default `200000`), and single-steps `--record` dispatches (default `400`). It reports segment counts, mean instructions per segment (including the dispatch jump), share of total instructions, and the matching `fast_path.rs` line. (On `numeric/for_sum`, the report shows two rows: `Add` and `NumericForLoop`.)

Run its tests with `python3 -m unittest benchmarks/test_optrace.py` (add `OPTRACE_LIVE=1` to run a live `gdb` check against `target/release/oximond`).

## JIT and runtime environment variables

| Variable | Effect |
| --- | --- |
| `OXIMOND_JIT_STATS=1` | Prints JIT, interpreter, trace, and MIR counters to stderr on exit |
| `OXIMOND_COUNTERS=1` | Prints a single machine-readable `oximond-counters: key=value ...` line to stderr on clean exit (see below) |
| `OXIMOND_JIT_TRACE=1` | Prints trace recording and compilation events |
| `OXIMOND_JIT_TRACE_IR=1` | Prints recorded trace SSA IR |
| `OXIMOND_JIT_TRACE_IR_OPT=1` | Prints optimized trace SSA IR |
| `OXIMOND_JIT_SYNC=1` | Compiles and installs traces synchronously on the recording thread for reproducible `native_entries`/`iterations`/`traces_compiled` counts (unset or `0` uses the background worker) |
| `OXIMOND_JIT_BACKEND` | Select JIT backend: `mir` (default on x86-64 Linux/Windows), `mir-only`, or `cranelift` |
| `OXIMOND_JIT_VERIFY=1` | Enables Cranelift IR verification in release builds (always on in debug builds); failing traces are rejected and counted in `compile_panics` |
| `OXIMOND_JIT_INJECT_COMPILE_PANICS=0,3` | Deliberately panics on the listed 0-indexed compile requests to test the compile panic guard |
| `OXIMOND_JIT_PEAK=0` | Disables Peak-tier Cranelift recompilation (after 2M native iterations). Any other non-empty value sends every long-running tree to Peak. Unset: MIR trees promote to Peak only when they have separately compiled sides. |
| `OXIMOND_JIT_MIR_PROBE=0` | Causes MIR to decline trees probing a table's string index (falling back to Cranelift). On by default (`benchmarks/mir_backend.py --probe 0\|1` toggles it). |
| `OXIMOND_ATTRIBUTION=<path>` | Samples interpreter and native trace execution without debug hooks and writes a TSV report to `<path>` (`OXIMOND_ATTRIBUTION_HZ` sets tick rate; see [`integrations/luanti/README.md`](../integrations/luanti/README.md)). Distinct from `OXIMOND_INTERP_PROFILE`. |
| `OXIMOND_PERF_MAP=1` | Writes `/tmp/perf-<pid>.map` naming traces as `oximond trace#<index> <source>:<line>` for `perf report` |

### `OXIMOND_COUNTERS=1` format

Running `OXIMOND_COUNTERS=1 oximond script.lua` prints one `oximond-counters:` line to stderr after a clean exit (following `OXIMOND_JIT_STATS` and `OXIMOND_INTERP_PROFILE`):

- Always present (cumulative; never reset by GC): `tables_created`, `elided_tables`, `elided_table_bytes`, `traces_compiled`, `native_entries`, `iterations`, `recording_starts`, `traces_recorded`, `loads_forwarded`, `loads_merged`, `loads_hoisted`, plus coroutine/host counters.
- Present in `alloc-stats` builds: `alloc_count`, `alloc_bytes`, `alloc_peak_bytes`.
- Present only when nonzero: `abort.<Reason>`, `abort_native.<Name>`, `exit.<Kind>`, `side_exit.<Guard>`.
- Keys are strictly additive and never renamed.

When unset, runtime overhead is minimal: one increment per allocated/elided table, with elided bytes folded at GC cycle end (+0.12% `instructions:u` on `allocation/table_churn`, +0.01%–0.03% on `algorithm/binary_trees` measured against commit `412165f`).

## Workload catalog

### Mineclonia levelgen kernels (`mineclonia/`)

Reproduces hot interpreter paths from Mineclonia's `mcl_levelgen` mod (`random.lua` PRNG self-tests). Suite entries may declare `"compat"` to select a profile other than `lua51`. `ull_kernel`, `ull_arith`, and `bit_wide` run under `luajit21` (using `1ull` 64-bit literals, `bit`, and `loadstring`); stock Lua 5.1 runs a plain-number equivalent producing the same checksum.

### Pattern and UTF-8 / pack benchmarks

| Benchmark | Profile | What it isolates |
| --- | --- | --- |
| `string/pattern_many` | `lua51` | 1,024 distinct patterns via `find`/`match`/`gmatch`/`gsub` on short subjects (per-call pattern setup). Prints a different checksum on Lua 5.4 due to empty-match advancement rules. |
| `string/pattern_hot` | `lua51` | 4 fixed patterns run ~100,000 times over short log lines |
| `string/utf8_pack` | `lua54` (skips LuaJIT) | 30,000 records packed/unpacked (`string.pack`/`unpack`), inspected via `utf8.len`/`codepoint`/`offset`/`char`, plus a separate 40x `utf8.codes` scan over 2,500 chars |

### Dispatch, mutation, and string workloads

Lua 5.1-compatible workloads with bounded inputs as `--scale` grows (hash iteration uses order-independent sums; protected calls count errors without engine-specific strings):

| Benchmark | What it isolates |
| --- | --- |
| `calls/multiple_returns` | Fixed and open return lists, including `nil` holes |
| `calls/protected` | Successful `pcall`s and occasional error unwinding |
| `calls/metamethod_call` | Callable tables dispatched through `__call` |
| `calls/metamethod_ops` | Vector class operator metamethods (arithmetic, comparison, equality, `..`, `tostring`) |
| `control/coroutine_pingpong` | Bidirectional `resume`/`yield` handoffs |
| `control/loop_in_call` | Hot outer loop calling a function with argument-bounded inner loop |
| `control/short_inner` | Outer loop with 3–6 trip inner loop over a table |
| `table/hash_write` | Overwrites through dynamic string keys |
| `table/hash_churn` | Deletion and reinsertion in a bounded hash table |
| `table/hash_iteration` | `pairs` traversal over mixed hash keys |
| `table/insert_remove` | Array shifts with `table.insert` and `table.remove` |
| `table/metamethod_function` | Function `__index` lookups, including misses |
| `table/metamethod_newindex` | Writes routed through a proxy's `__newindex` |
| `string/byte_sub` | Rotating substring extraction and byte reads |
| `stdlib/tonumber_parse` | Decimal, hexadecimal, explicit-base, and invalid string conversions |

Focused run:

```sh
scripts/heavy.sh -x python3 benchmarks/run.py --quick \
  --filter 'calls/(multiple_returns|protected|metamethod_call|metamethod_ops)|control/coroutine_pingpong|table/(hash_write|hash_churn|hash_iteration|insert_remove|metamethod_function|metamethod_newindex)|string/byte_sub|stdlib/tonumber_parse'
```

### Table, allocation, and memory-pass workloads

| Benchmark | What it isolates |
| --- | --- |
| `table/hash_read_small` | Dynamic string-key reads on an ordered table (< 16 keys) |
| `table/hash_read_shaped` | Dynamic reads on a constructor-built (shaped) table |
| `table/hash_read_indexed` | Dynamic reads on 3,000 keys (1 in 8 missing) |
| `table/heap_redundancy` | Repeated field reads of one table across a store to another |
| `allocation/ctor_array` | Short-lived array-only table constructors |
| `allocation/ctor_fields` | Short-lived fields-only table constructors |
| `allocation/ctor_mixed` | Short-lived mixed array + fields constructors |
| `allocation/ctor_side_exit` | Constructors with a rare escaping branch |
| `opt/field_reload` | Repeated field reads separated by a store to a different field |
| `opt/store_load` | `t.x = f(i)` followed by reading `t.x`, and `a[1]`/`a[2]` store-then-load |
| `opt/alias_holder` | Two tables sharing an `__index` holder with writes to one table's own field |
| `opt/invariant_field` | Config table read inside a hot loop and never mutated |

### Optimizer hypothesis workloads (`opt/`, h1–h6)

Tests the six hypotheses of the `op-stats` work—range proofs (`h1`), adaptive bytecode (`h2`), recovery recipes (`h3`), argument moves (`h4`), dead-slot clearing (`h5`), and closure families (`h6`)—each paired with a negative control. (`lua54` entries run stock Lua 5.4 in `run.py`'s `lua` column.)

| Benchmark | Compat | What it isolates |
| --- | --- | --- |
| `opt/range_dense` | `lua54` | h1: dense array read/write in a counted loop with integer keys |
| `opt/range_float_index` | `lua51` | h1: same loop with float keys (adds integrality checks) |
| `opt/range_offset` | `lua51` | h1: stencil reads `a[i-1]`, `a[i]`, `a[i+1]` |
| `opt/range_fail` | `lua51` | h1 control: up to 3,000 of 20,000 keys per round fall past array end |
| `opt/arith_stable` | `lua51` | h2: multiply-add chains on non-integral floats only |
| `opt/arith_mixed` | `lua54` | h2 control: same sites see integer, float, and mixed operand pairs |
| `opt/cold_recovery` | `lua51` | h3: guard-heavy loop whose temporaries are read only on a 1-in-1,000 branch |
| `opt/call_args` | `lua51` | h4: calls with 0, 1, 4, 8 number arguments (caller-dead/live), plus a string-argument loop |
| `opt/call_args_hook` | `lua51` | h4 control: `call_args` with a count hook set (never traces) |
| `opt/dead_slots` | `lua51` | h5: many registers with temporary tables dying at block end |
| `opt/retained_slots` | `lua51` | h5 control: tables retained in locals, closures, or a ring buffer |
| `opt/closure_family` | `lua51` | h6: 8 closures of one prototype rotated through one call site |
| `opt/closure_protos` | `lua51` | h6 control: 8 distinct prototypes rotated through one call site |

When added (base `28f15ef`), `dead_slots`/`retained_slots` stayed interpreted (`UnsupportedOpcode` at `NewTable`), `call_args` isolated string calls into a second loop, `call_args_hook` never traced due to its count hook, and the closure pair compiled traces that exited on `Callee` guards (the intended h6 signal). Recorded baselines from commit `412165f` live in `benchmarks/baselines/`.

## File-loading pipeline benchmark (`file_loading.py`)

Compares complete-input, sequential-streaming, and concurrent-pipeline file loading using three preserved release binaries. It verifies program output, shuffles run order, and records wall time and `instructions:u`. Pin to idle physical cores whose SMT siblings are idle:

```sh
scripts/heavy.sh -x python3 benchmarks/file_loading.py \
  --original /path/to/original \
  --sequential /path/to/sequential \
  --pipeline target/release/oximond \
  --cpus 0,2,3 --repeat 15 \
  --json /path/to/results.json
```

To isolate compilation with simulated slow I/O (an artificial delay per nonempty 8 KiB read, verifying identical bytecode across all three modes):

```sh
scripts/heavy.sh cargo build --release -p oximond --example load_pipeline
# Then pass to file_loading.py:
#   --slow-reader target/release/examples/load_pipeline
```
