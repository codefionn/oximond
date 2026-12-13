# Differential testing

`oximond-difftest` generates valid, bounded Lua programs from deterministic seeds and runs each program across Oximond's execution modes. It compares every mode against the stock Lua interpreter for that profile (`lua5.1`–`lua5.5` or `luajit`) and compares each JIT mode against Oximond's own interpreter. Every mismatch is saved with its Lua source, raw outputs, diffs, and a replay command—and can be automatically minimized with `--reduce`.

## Quick start

```sh
# Build the test runner and the release CLI under test
cargo build -p oximond-difftest
cargo build --release -p oximond-cli

# Inspect the generated Lua program for a single seed
target/debug/oximond-difftest gen --seed 7 --profile lua54

# Run a 500-seed campaign across all profiles and default modes
scripts/heavy.sh -m 8G target/debug/oximond-difftest run \
  --count 500 --oximond target/release/oximond

# Replay a saved failure
target/debug/oximond-difftest replay-file target/difftest/failures/lua54-7/case.lua
```

## Execution modes

By default, campaigns test every profile across five execution modes:

| Mode | What it runs |
| --- | --- |
| `interpreter` | Bytecode interpreter only (`--execution interpreter`) |
| `tracing-mir` | Shipping JIT configuration: MIR default backend, with Cranelift for declined trees, Peak tier, and separately compiled sides |
| `tracing-mir-profile` | `tracing-mir` replaying a trace profile recorded by an earlier run |
| `tracing-mir-only` | MIR alone (`OXIMOND_JIT_BACKEND=mir-only`): declined trees stay interpreted and no tree enters the Peak tier |
| `tracing` | Cranelift alone (`OXIMOND_JIT_BACKEND=cranelift`) |

All default JIT modes compile synchronously (`OXIMOND_JIT_SYNC=1`) for deterministic trace installation. Generated programs use in-memory Lua APIs only (no host filesystem or OS calls), and dynamic loading uses strings or string-returning readers.

## Two references: stock Lua and Oximond's interpreter

Every mode is compared against the stock interpreter, and every JIT mode is also compared against Oximond's interpreter (byte-for-byte, with no float tolerance). Interpreter-vs-JIT mismatches appear in signatures as `MODE:vs-interpreter:CATEGORY` (for example, `tracing-mir-only:vs-interpreter:stdout@o12`) and are written to `diff-vs-interpreter.txt` whenever they add information beyond the stock comparison:

- **No stock interpreter installed:** If a JIT mode differs from Oximond's interpreter, the case is a `mismatch`; otherwise it stays `inconclusive`.
- **Interpreter already differs from stock Lua:** If a JIT mode *also* differs from Oximond's interpreter, the mismatch flags a JIT bug hidden behind an interpreter bug.
- **Interpreter matches stock Lua:** Any JIT mismatch against stock Lua already implies a mismatch against the interpreter, so only the stock entry is recorded.

This secondary comparison requires `interpreter` to be included in `--modes`.

## Runtime and library probes

Outside its hot loops, each generated program runs bounded one-shot probes covering edge cases across the runtime and standard libraries:

| Probe family | What it exercises |
| --- | --- |
| `runtime_functions` | Calls with `nil` arguments, multiple returns, closure state |
| `runtime_coroutines` | Coroutine creation, resume/yield lifecycle, errors |
| `debug_probes` | Debug hooks and stack/value inspection |
| `runtime_types` | Mixed value types and conversions |
| `runtime_metatables` | Metatables, globals, protected errors |
| `runtime_control` | Yields, loop exits, weak-table reclamation, close handlers |
| `profile_libraries` | Profile-specific APIs: `string.pack`, integer math, `table.move`, legacy 5.1 APIs, `bit32` (5.2), `bit` (LuaJIT), `table.create`/lexical globals/named varargs (5.5), `string.dump`/`load` round trips |
| `utf8` | UTF-8 characters, malformed bytes, offsets, partial ranges (5.3+), strict/lax decoding (5.4+) |

Use `--exclude` to skip a probe or feature family while investigating another issue:

```sh
# Skip UTF-8 probes and generated UTF-8 expressions
scripts/heavy.sh -m 8G target/debug/oximond-difftest run \
  --count 200 --exclude utf8 --oximond target/release/oximond
```

During reduction (`--reduce`), each probe stays intact as a unit so setup and cleanup are never split apart.

## Testing the JIT against Oximond's interpreter (`run-jit`)

`run-jit` checks JIT correctness directly against Oximond's own interpreter—**no stock Lua binaries are required**. For every generated program and profile, each JIT variant must print the exact same stdout as `--execution interpreter`, produce the same error message and source position on uncaught errors, and succeed or fail identically.

- The oracle is `oximond --compat P --execution interpreter case.lua` (also available via `--interpreter-oracle` on other subcommands).
- An uncaught Lua error in the oracle is treated as expected behavior to match, not a generator bug.
- Each variant runs in its own process because `OXIMOND_JIT_BACKEND` is read once at startup.

### Variants

Select variants with `--variants` (or `--modes`). The default is the first four:

| Variant | What it runs |
| --- | --- |
| `tracing-mir` | Default shipping JIT (`OXIMOND_JIT_BACKEND=mir` with Cranelift fallback) |
| `tracing-mir-profile` | `tracing-mir` loading a trace profile recorded by an earlier `tracing-mir` run |
| `tracing-mir-only` | MIR only (`OXIMOND_JIT_BACKEND=mir-only`; declined trees stay interpreted, no Peak tier or separately compiled sides) |
| `tracing` | Cranelift only (`OXIMOND_JIT_BACKEND=cranelift`) |
| `tracing-profile` | Cranelift loading a profile recorded by an earlier Cranelift run |
| `tracing-mir-crossprofile` | MIR loading a profile recorded under Cranelift |
| `tracing-async`, `tracing-mir-async` | Background compilation (excluded by default because install timing varies) |

Profile variants record a profile into `trace-profiles/` inside the case directory (`--trace-profile-record`), then run again with `--trace-profile-load` and compare the load run. If recording produces no profile (for example, due to a crash), the recording run itself is compared so failures still surface. Both `mir` and `cranelift` variants set `OXIMOND_JIT_BACKEND` explicitly so inherited environment variables cannot skew results.

### Hot-loop generator (`--hot`)

`run-jit` uses `generate_hot_seed` (available via `--hot` on `gen` and `replay`). It drops one-shot probes and generates hot kernels of thousands of iterations exercising:

- array and record reads/writes,
- local function calls, closures, and upvalue writes,
- string construction and string-keyed tables,
- mid-loop type/shape changes that force guard exits and side traces,
- nested loops, branches, protected calls, and operator classes,
- cold sections between kernels so loops rejoin.

A `HotKnobs` struct (sections, statements per loop, trip count, depth, extra value types, feature mask) shapes each program and is derived deterministically from the seed, so `replay --seed N --hot` reproduces it exactly.

To ensure native code actually executed, `run-jit` reports native entry counts and MIR-vs-Cranelift tree counts per variant and profile (in `report.md`, under *"JIT variants against the interpreter"*). It exits with status `1` if:

- any variant (other than `tracing-mir-only`) enters native code in fewer than `--min-native-share` of cases (default `0.6`), or
- a MIR variant compiles zero trees through MIR.

(`tracing-mir-only` has no share floor—its share measures MIR coverage directly. Because tracing prints stats only on clean exits, erroring cases count as non-native and are listed separately in the report.)

### Running `run-jit` and inspecting mismatches

Mismatches are saved under `failures/<PROFILE>-<SEED>/` with `case.lua`, `oracle.stdout`/`oracle.stderr`, each variant's output, `diff.txt`, `meta.txt` (including signature like `tracing-mir:stdout@o12` plus `replay_file` and `replay_seed` commands), and `minimized/` when `--reduce` is passed:

```sh
# Run 300 hot-loop seeds across 4 profiles and minimize any mismatches
scripts/heavy.sh -m 16G target/debug/oximond-difftest run-jit \
  --seeds 0..300 --profiles lua51,lua54,lua55,luajit21 --jobs 8 --reduce

# Replay a single failure against Oximond's interpreter
target/debug/oximond-difftest replay-file failures/lua54-17/case.lua \
  --profile lua54 --interpreter-oracle --modes tracing-mir \
  --oximond target/release/oximond
```

### Proptest JIT property suite

`jit_property` runs the same JIT-vs-interpreter property under `proptest`, shrinking both generator knobs and Lua source on failure and printing a one-line replay command:

```sh
# Default deterministic run (seed 0: 4 full-variant cases + 8 light cases)
cargo test -p oximond-difftest --test jit_property

# Extended run with release binary and custom seed
OXIMOND_DIFFTEST_OXIMOND="$PWD/target/release/oximond" \
OXIMOND_PROPTEST_CASES=500 \
OXIMOND_PROPTEST_SEED=7 \
  scripts/heavy.sh -m 16G cargo test --release -p oximond-difftest --test jit_property
```

Every generated program starts with a fixed anchor loop that always compiles; the 60% native-share check counts only native entries *beyond* that anchor so random sections must compile too. Default execution takes ~40–105 seconds with a debug binary on a loaded machine. The test file also validates the harness itself against fake binaries (catching output mismatches, bad profile loads, missing native entries, or zero MIR compiles).

| Environment variable | Meaning |
| --- | --- |
| `OXIMOND_DIFFTEST_OXIMOND` | Absolute path to binary under test (default `target/debug/oximond`, built if missing; use release for long runs) |
| `OXIMOND_PROPTEST_CASES` | Programs tested across all variants (default `4`) |
| `OXIMOND_PROPTEST_LIGHT_CASES` | Extra programs tested under `tracing` and `tracing-mir` only (default `8`) |
| `OXIMOND_PROPTEST_SEED` | Proptest seed for drawing different programs (default `0`) |
| `OXIMOND_PROPTEST_ASYNC` | Set to `1` to add `tracing-async` and `tracing-mir-async` |
| `OXIMOND_PROPTEST_MIN_NATIVE` | Minimum native-execution share per variant (default `0.6`) |
| `OXIMOND_PROPTEST_MIN_TRIPS`, `OXIMOND_PROPTEST_MAX_TRIPS` | Trip-count knob bounds (default `4000` and `8000`) |
| `OXIMOND_PROPTEST_VERBOSE` | Print knobs and native entries for each case |

### Long campaigns

```sh
# Two-hour randomized JIT campaign across all 6 profiles
scripts/heavy.sh -m 16G target/release/oximond-difftest run-jit \
  --duration 2h --master-seed 1 --profiles all --jobs 8 --reduce \
  --oximond target/release/oximond
```

Tips:

- `jit_property` draws from all six profiles; `run-jit` defaults to the four oracle profiles (pass `--profiles all` for all six).
- Use `--size small|medium|large` to adjust section counts and `--variants` to target specific backends or async modes.
- Trace-profile load runs receive 4x the per-process timeout because loading a profile currently keeps the interpreter off its fast loop for the entire program (~7x slower than the oracle on mostly-interpreted scripts; this is an open profile-path issue—see the MIR proptest notes).
- Any mismatch indicates a bug in the JIT, profile path, or MIR backend: minimize it, fix it, or add it to the known-bug corpus with the interpreter's `.stdout`.

## Other subcommands

- `run-rejections`: Compares compiler rejection of invalid Lua chunks against stock Lua.
- `run-fixtures`: Checks isolated filesystem and OS behaviors.
- `run-workloads`: Runs dedicated hot workloads and reports native JIT activity.

## Trace profiles

Pass `--trace-profile-record-dir DIR` to record one trace profile per tracing case and mode, and `--trace-profile-load-dir DIR` on a later run to replay them (interpreter cases are unaffected):

```sh
scripts/heavy.sh -m 8G target/debug/oximond-difftest run \
  --count 100 --trace-profile-record-dir target/difftest-profiles
scripts/heavy.sh -m 8G target/debug/oximond-difftest run \
  --count 100 --trace-profile-load-dir target/difftest-profiles
```

## Known-bug corpus

`crates/oximond-difftest/corpus/` stores reduced repros of known bugs alongside their expected stock output. Running `cargo test -p oximond-difftest` replays the entire corpus and fails if any bug's signature changes or is fixed (so fixes update the corpus).

See [`crates/oximond-difftest/README.md`](../crates/oximond-difftest/README.md) for full details on the generator, observation format, verdicts, resource limits, corpus workflow, and campaign records.
