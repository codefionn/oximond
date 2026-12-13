# Luanti engine comparison

This integration builds [Luanti 5.17.0](https://github.com/luanti-org/luanti/releases/tag/5.17.0) (pinned at commit `c0e6812b1a4260bb25a1f606f70f55f4962bb97d`) twice—once with system LuaJIT and once with Oximond—for functional testing and performance benchmarking. All patches and build outputs stay under `target/luanti/`.

## Prerequisites

- Rust and Cargo, a C++17 compiler, CMake, `pkg-config`, and system LuaJIT development files.
- Luanti's Linux dependencies: SDL2, OpenGL, zlib, zstd, GMP, jsoncpp, SQLite3, PNG, JPEG, and FreeType (CMake reports any missing dependency during configuration).

## Quick start

Run all commands from the Oximond repository root:

```sh
# 1. Clone and patch the pinned Luanti checkout under target/luanti/source
python3 integrations/luanti/luanti.py prepare

# 2. Build both LuaJIT and Oximond variants (use scripts/heavy.sh on shared hosts)
scripts/heavy.sh -m 16G python3 integrations/luanti/luanti.py build both --jobs 8

# 3. Verify engine markers and run Luanti's headless TestLua suite
python3 integrations/luanti/luanti.py smoke both

# 4. Run headless devtest server smoke tests
python3 integrations/luanti/luanti.py world-smoke both

# 5. Launch both interactive clients side-by-side (default ports 30041 and 30042)
python3 integrations/luanti/luanti.py run both
```

### Common options and variants

```sh
# Rebuild only the Oximond build after editing Rust code
scripts/heavy.sh -m 16G python3 integrations/luanti/luanti.py build oximond --jobs 8

# Build Oximond with stock Lua 5.1 dialect instead of LuaJIT 2.1 (default)
scripts/heavy.sh -m 16G python3 integrations/luanti/luanti.py build oximond --capi-profile lua51

# Run headless world smoke tests for Mineclonia (or all games)
python3 integrations/luanti/luanti.py world-smoke both --game mineclonia --timeout 180
python3 integrations/luanti/luanti.py world-smoke both --game all

# Pass extra Luanti CLI arguments after `--`
python3 integrations/luanti/luanti.py run oximond -- --gameid devtest
```

How the builds work:

- `build both` creates isolated `build-luajit` and `build-oximond` trees with distinct engine version markers so windows and logs are easy to tell apart.
- The Oximond build compiles `oximond-capi` as a Rust static library and links it with Luanti's bundled Lua 5.1 auxiliary library, bundled `bit` library, and the C++ exception bridge (never Luanti's bundled Lua interpreter).
- Oximond runs in **tracing mode** (interpreter + JIT) using the LuaJIT 2.1 dialect by default (`goto`, `\x`/`\z`/`\u{}` escapes, `bit`), intentionally omitting the `jit` table so mods take portable paths. (`--capi-profile lua51` switches `oximond-capi` from its default `luajit` feature to `lua51`.) This C API bridge is tailored to this pinned Luanti comparison, not a drop-in general Lua shared library.
- Each variant uses its own `LUANTI_USER_PATH` (`target/luanti/user-<engine>`), keeping settings and worlds isolated. `run both` assigns ports `30041` and `30042` unless `--port` is given.
- `world-smoke` starts a headless server bound to `127.0.0.1` (requires local socket access), waits up to 90 s to listen, runs for 1 s, and fails on log errors. `--game mineclonia` shallow-clones Mineclonia at a pinned tag into `target/luanti/games` (worktrees reuse the main checkout's clone when at the pinned commit).
- `prepare` is idempotent after patching, and refuses checkouts at unexpected commits or with unrecognized edits.

## Benchmarking and profiling

Run headless Luanti benchmarks through the exclusive gate (`scripts/heavy.sh -x`) so no other gated job contends for CPUs:

```sh
scripts/heavy.sh -x -m 12G python3 integrations/luanti/luanti.py bench \
  --variant both --workload mineclonia-emerge --reps 1
```

Available workloads: `devtest-startup`, `mineclonia-startup`, `mineclonia-emerge`, or `all`.

Each run creates a fresh world under `target/luanti/bench/user-<variant>` (seed `1234567`, `num_emerge_threads = 1`, `bench/oxbench` installed as a worldmod to time the workload and shut down the server) and executes under `perf stat -e instructions:u,task-clock` pinned with `taskset`. Output is one JSON line per run (`variant`, `game`, `workload`, `rc`, `wall_s`, `instructions`, `cpu_ms`, `emerge_us`, `blocks`, `ERROR[` lines) followed by a comparison ratio table. Every run also checks a Lua probe (`jit`, `ffi`, `1ull` literals) and fails if LuaJIT and Oximond disagree.

### Benchmark and profiler flags

| Flag | Description |
| --- | --- |
| `--area R,YLO,YHI` | Emerge volume: `x, z ∈ [-R, R-1]`, `y ∈ [YLO, YHI]`. Default `64,-64,63` (512 blocks). |
| `--cpus LIST` | `taskset` CPU list (default `4-7`). Pick CPUs whose SMT siblings (`N+8`) are idle. |
| `--jit-trace` | Sets `OXIMOND_JIT_TRACE=1` for Oximond and prints the top 40 trace aborts grouped by opcode, reason, and `source:line`. |
| `--profile` | Replaces `perf stat` with `perf record -g` (no instruction count reported) and breaks down main and `Emerge-0` samples across interpreter, C API boundary, JIT code, parse/compile, runtime, libc, and engine C++. Set `OXI_PERF_CALLGRAPH=none` if `kernel.perf_event_paranoid = 2` blocks call chains. |
| `--lua-profile` | Enables a count-hook line sampler (1 sample per 1,000 VM instructions via `secure.trusted_mods = oxbench`) reporting top Lua lines per environment (`main`, `mapgen`). Adds overhead—do not compare raw counts from it. |
| `--attribution` | Oximond-only low-overhead sampler combining `OXIMOND_ATTRIBUTION` and `OXIMOND_PERF_MAP=1` under `perf record` (see below). Use `--top N` (default `30`) to control rows printed. |

#### Example: Attributing time in `mineclonia-emerge`

```sh
scripts/heavy.sh -x -m 12G python3 integrations/luanti/luanti.py bench \
  --variant oximond --workload mineclonia-emerge --attribution --top 30
```

`--attribution` prints, per environment thread (e.g., `Emerge-0` for mapgen):

1. Top interpreted functions/lines with their sample share, enclosing loop trace state (`never-hot`, `counting`, `recording`, `aborted`, `rejected`, `retired`, `compiled`, `compiled-exited` when abnormal exits reach 25% of entries, or covered by an outer tree), and last abort reason + location.
2. Top uncovered functions (highlighting when a loop compiled yet code inside still ran interpreted).
3. Native ticks per compiled trace and JIT perf samples per trace header.
4. Interpreter exits grouped by exit kind and guard.

*(Counts are sample shares, not instruction totals.)*

Under the hood, `OXIMOND_ATTRIBUTION=<path>` (where `%p` expands to PID) attaches a hook-free sampler ticking at `OXIMOND_ATTRIBUTION_HZ` (default `1000` Hz), flushing every ~1 s and at `lua_close`/VM drop without perturbing trace recording. Samples attribute at the next backedge/call, and native time charges to the entered trace header. `OXIMOND_PERF_MAP=1` writes `/tmp/perf-<pid>.map` entries as `oximond trace#<index> <source>:<line>` for `perf report`. Both are off by default with zero overhead when unused.

### Measurement caveats

- Judge performance by `instructions:u` (not wall time), always run through `scripts/heavy.sh -x`, and record `uptime` next to numbers because ungated sessions still use CPU.
- Whole-process instruction counts include server startup. Reference numbers for the default `mineclonia-emerge` on Luanti 5.17.0 are roughly **93.3 G** instructions for LuaJIT and **370 G** for Oximond.
- Always rebuild and commit before recording baseline numbers (`scripts/heavy.sh -m 16G python3 integrations/luanti/luanti.py build oximond --jobs 8`).
