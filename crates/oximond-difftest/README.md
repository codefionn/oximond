# `oximond-difftest`

Seeded differential testing for Oximond. Given a seed and compatibility profile, `oximond-difftest` generates a valid, bounded Lua program, runs it under the stock Lua interpreter for that profile as the oracle, and compares Oximond's interpreter and tracing JIT modes against it. Every mismatch is saved with its source, raw outputs, diffs, and replay command.

## Quick start

```sh
cargo build -p oximond-difftest

# Print the generated Lua program for one seed
target/debug/oximond-difftest gen --seed 7 --profile lua54

# Run a 500-seed campaign
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --count 500

# Run random seeds for 2 hours
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --duration 2h

# Replay one seed or a saved failure file with diffs
target/debug/oximond-difftest replay --seed 7 --profile lua54
target/debug/oximond-difftest replay-file target/difftest/failures/lua54-7/case.lua

# Check the checked-in regression / known-bug corpus
target/debug/oximond-difftest corpus-check crates/oximond-difftest/corpus
```

### Selecting the binary and duration

- **Binary under test:** `run` tests `target/release/oximond` if present, otherwise `target/debug/oximond`. Pass `--oximond PATH` to pick a specific build, and rebuild after Rust edits (reports record the binary's SHA-256, not its git commit).
- **Time-bounded campaigns (`--duration D`):** Accepts `90` or `90s`, `30m`, `2h`, `1d`. The runner stops starting new cases after `D` while letting in-flight cases finish (which can overrun by up to one case's duration, or longer with `--reduce`).
  - Without `--seed`, `--seeds`, `--count`, or `--start`, `--duration` draws random seeds from `SplitMix64` using a fresh master seed (printed at startup and saved in the report). Pass `--master-seed N` to replay the exact same seed order.
  - With an explicit seed list, `--duration` truncates the list early.
  - Each seed runs across all selected profiles before the next seed begins, so interrupted or timed runs cover every profile evenly. Failures always record their own seed for `replay --seed`.

## Oracles

| Profile | Default oracle binary |
| --- | --- |
| `lua51` | `lua5.1` |
| `lua52` | `lua5.2` |
| `lua53` | `lua5.3` |
| `lua54` | `lua5.4` |
| `lua55` | `lua5.5` |
| `luajit21` | `luajit` |

Oracle behavior:

- **Version verification:** The runner checks each oracle's `-v` banner and rejects mismatches. Override any binary with `--oracle lua53=/opt/lua53/bin/lua`.
- **LuaJIT self-disagreement:** Stock LuaJIT's JIT turns `x ^ 2` into `x * x` while its interpreter calls `pow`. When an Oximond mode differs from `luajit`, the runner also tries `luajit -joff` (recorded in `meta.txt` and `oracle-alternate.stdout`); matching either run counts as a pass.
- **Missing oracles:** Without a stock oracle, Oximond's modes still run and its interpreter judges the JIT modes. If a JIT mode differs from Oximond's interpreter, the case is a `mismatch`; if all modes agree, it is `inconclusive` (never `pass`).
- **Two references:** When an oracle *is* present and Oximond's interpreter differs from it, any JIT mode that also differs from Oximond's interpreter gets a `MODE:vs-interpreter:CATEGORY` signature (see [`docs/difftest.md`](../../docs/difftest.md)).
- **Profile presets:** Campaigns default to all six profiles; `--profiles oracle` selects the four reference-machine profiles (`lua51`, `lua54`, `lua55`, `luajit21`).
- **Interpreter oracle:** Pass `--interpreter-oracle` (or use `run-jit`) to test JIT variants—including MIR and trace profiles—directly against Oximond's interpreter with no stock Lua needed. See [`docs/difftest.md`](../../docs/difftest.md#testing-the-jit-against-oximonds-interpreter-run-jit).

## How programs are generated

`src/generate.rs` builds type- and scope-aware Lua programs: each variable keeps a single kind (`integer`, `number`, `string`, `boolean`, `array`, `record`, `object`) so operations only receive valid operands, and intentional runtime errors occur only inside `pcall` or `xpcall`.

Each generated program combines:

- **Shared scaffolding:** Fixed helpers, two classes with shared method names and comparison metamethods, a proxy table with `__index`/`__newindex` functions, upvalue-captured state, globals, fixed library functions (bounded recursion, tail call, mutual recursion, varargs, dispatch table, closure counter, `coroutine.wrap` generator, `_ENV`/`setfenv`), and generated functions.
- **General sections (~50%):** Loops that run hot (100–400 trips), warm (20–90), or cold (1–5) across seven shapes (numeric, reverse, `while`, `repeat`, `ipairs`, float step, nested), printing every iteration and triggering mid-loop phase changes (number turning float, metatable swap, record shape change, array replacement, global set/clear) after a trace has had time to compile.
- **Runtime edge probes:**
  - *Yield boundaries:* Coroutines yielding inside metamethods (`__index`, `__newindex`, arithmetic, comparison, `__concat`, `__call`, `__len`), generic `for` iterators, `pcall` inside a metamethod, or C function callbacks (`table.sort`, `string.gsub`, `tostring`, `load` reader). Lua 5.2+ and LuaJIT allow some and reject the rest with exact messages; Lua 5.1 rejects all.
  - *Standard library edges:* Protected calls exercising invalid `gsub` captures, malformed patterns, `%s` with `__tostring`, `dofile` on a missing path, `xpcall(load, handler, reader)`, 5.1's `table.foreach`, and 5.3+ table functions on proxies with `__index`/`__newindex`/`__len`.
- **Profile library probes (`--exclude profile_libraries`, `--exclude utf8`):**
  - Lua 5.3+: UTF-8 encoding/decoding, iteration, byte offsets, embedded NULs, malformed sequences, boundary code points, `string.pack`/`unpack` (widths, endianness, alignment, length prefixes, truncation/range errors), integer math, overlapping `table.move`.
  - Lua 5.4/5.5: Strict vs. lax UTF-8 decoding of surrogates and extended code points.
  - Lua 5.5: `table.create`.
  - All profiles: `string.dump` followed by `load` and execution (raw dump bytes are not compared).
  - Older profiles: Legacy `math` functions; Lua 5.1/LuaJIT also test `table.maxn`, `table.foreachi`, and global `unpack`; Lua 5.2 tests `bit32`; LuaJIT tests `bit`.
- **Language & GC probes (`--exclude runtime_control`):** Lua 5.5 lexical `global` declarations and named varargs, captured `<const>` locals, `<close>` handlers across `return`/`break`/`goto`/error exits, bounded backward jumps, and weak-table reclamation.
- **Protected kernels (~20% of sections, `--exclude protected_kernel`):** Hot loops calling functions through `pcall` or `xpcall` (with a Lua message handler), raising on every call or every 2nd/3rd/7th/11th call via `error` (levels 0–2, varied payload types), failed `assert`, or runtime errors—exercising both inlined native error handling and fallback paths.
- **Hot JIT kernels (remaining sections):** Loops of 3,000–40,000 iterations (exceeding `COMPILE_REPAYING_GUEST_WORK` in the trace policy) doing pure arithmetic, array/record access, numeric branches, short inner loops, and method calls, folding an integer checksum without printing inside the loop. A single forced exit mutates types/tables mid-loop to trigger a guard failure and prints state there and after the loop.
- **Bitwise and builtin edges:** Integer expressions exercise `rawget`, `unpack`/`table.unpack`, and `getmetatable` on objects/strings. On LuaJIT and Lua 5.2, a third of bitwise expressions test `bit`/`bit32` edge values (word boundaries, ties, `-0.0`, NaN/infinities on LuaJIT, shifts around 32).

Seeds use `SplitMix64` (`src/rng.rs`) mixed with the profile index and `GENERATOR_VERSION`, so a seed generates the exact same program on every machine until `GENERATOR_VERSION` changes. Saved failures always keep `case.lua` and replay with `replay-file` regardless of version.

### Excluding feature families (`--exclude`)

Use `--exclude` to temporarily mask a known open bug while hunting other bugs. Exclusions alter generated programs and are recorded in the file header—always report excluded runs alongside an unfiltered baseline, never in place of one.

Available `--exclude` families:

- General & numeric: `call_result_to_variable`, `float_modulo`, `format_c_zero`, `tonumber_base`, `math_random`, `rep_separator`, `format_q`
- Coroutines & errors: `coroutine_isyieldable`, `yield_across_pcall`, `error_number`, `error_level2`, `error_no_integer`, `error_bad_argument`, `error_string_arith`, `coroutine_error`, `xpcall_lua_handler`, `yield_boundaries`
- Probes & libraries: `stdlib_edges`, `runtime_functions`, `runtime_coroutines`, `debug_probes`, `runtime_types`, `runtime_metatables`, `runtime_control`, `profile_libraries`, `utf8`
- Hot-loop feature suites: `protected_kernel`, `patterns`, `string_arithmetic`, `text_calls`, `table_traversal`, `operator_classes`

### What the generator intentionally avoids

To avoid false positives from unspecified Lua behavior, the generator avoids:

- **Evaluation order:** Expressions call only side-effect-free functions; stateful calls stand alone and assign to plain variables.
- **Hash traversal order:** Record printing sorts keys first; `pairs` loops only compute order-independent sums.
- **Holey array length:** Arrays never develop holes, and removals always leave at least one element.
- **Pointer addresses:** Tables, functions, and coroutines format as their type name.
- **Unbounded work:** Calls carry cost budgets, recursion depth shrinks arguments, stored strings cap at 48 bytes, and arrays cap at 12 elements.
- **Zero sign in Lua 5.1 / 5.2:** Stock 5.1 keys its constant table by numeric equality (`-0 == 0`), making folded `-0.0` vs. `0.0` an order-dependent compiler artifact. For 5.1 and 5.2, the generator avoids `-0.0` literals and formats every zero as `n0`; newer profiles and LuaJIT preserve `-0.0`.
- **Exact integers on 5.1 / LuaJIT:** Integer variables are reduced modulo `1000003` when stored so they remain exact doubles and valid `bit` operands; Lua 5.3+ preserves 64-bit integer wrap-around.

### Observation format and float comparison

`out(tag, ...)` prints one line per observation: `<tag> # <count> <values...>`.

- Integers print as `i5`, 5.3+ floats as `f2.5` (17 significant digits), and 5.1/LuaJIT numbers as `n2.5`.
- Every `NaN` prints as `nan` (since Lua leaves NaN sign unspecified); computed numbers pass through `math.abs` before concatenation/`tostring`/`string.format` while explicit formatter tests keep raw inputs.
- Strings are quoted with control characters, quotes, backslashes, and bytes `>= 128` escaped as `\ddd` (avoiding `%q`, which is tested separately).

Stdout is compared byte-for-byte by default. To allow bounded floating-point rounding differences without removing floats from generated programs, pass `--float-compare approximate`:

```sh
scripts/heavy.sh -m 8G target/debug/oximond-difftest run \
  --count 1000 --float-compare approximate \
  --float-abs-tol 1e-12 --float-rel-tol 1e-12
```

- Finite `f` and `n` observations pass when `|actual - expected| <= max(abs_tol, rel_tol * max(|actual|, |expected|))` (both tolerances default to `1e-12`).
- Integers (`i`), tags, value counts, strings, formatted strings, NaNs, infinities, zero signs, errors, and termination remain **exact**.
- Mode-to-mode agreement (Oximond interpreter vs. JIT), stability reruns, and checked-in corpus tests always remain **exact**.

## Verdicts

| Verdict | Meaning |
| --- | --- |
| `pass` | Every mode matched the oracle's output and exit behavior |
| `mismatch` | At least one mode differed |
| `oracle_syntax_error`, `oracle_runtime_error` | The oracle rejected the program (generator bug) |
| `oracle_crash`, `oracle_timeout` | The oracle crashed or timed out |
| `inconclusive` | No stock oracle available for the profile (and Oximond modes agreed) |
| `harness_error` | Internal runner error for the case |

Mismatch signatures name the mode, category, and first differing observation tag—for example `tracing:stdout@L12`, `interpreter:unexpected_error@C4`, `tracing:crash`, or `tracing:timeout`. Process exit codes are not compared (stock Lua exits `1` on uncaught errors; Oximond exits `70`). Uncaught errors are compared by their first stderr line after stripping the interpreter prefix, with every program executed as `case.lua` in its own directory so locations match.

Every mismatching mode is automatically rerun (`--reruns`, default `2`); differing outputs across reruns mark the failure as flaky.

## Artifacts and reduction

Each campaign writes:

- `cases.tsv`: One row per attempted case, including its feature list.
- `report.md`: Verdict summary, distinct mismatch signatures, JIT coverage table, and feature ledger.
- `failures/<PROFILE>-<SEED>/` (and `invalid/` for oracle rejections): `case.lua`, raw `.stdout`/`.stderr` per engine, `diff.txt`, and `meta.txt` (seed, generator version, profile, features, oracle path/banner, Oximond path/SHA-256, commands/env, resource limits, statuses, JIT counters, and replay commands).

With `--reduce`, each mismatch is automatically minimized by deleting statements/blocks, unwrapping blocks, and halving loop trip counts while preserving oracle completion and the exact failing mode/tag. Minimized outputs are written to `minimized/` beside `case.lua` along with `reduction.log` (bounded by `--reduce-attempts` and `--reduce-seconds`).

## JIT coverage

Synchronous tracing modes set `OXIMOND_JIT_SYNC=1` for reproducible trace installation, and all tracing modes set `OXIMOND_JIT_STATS=1`. A case counts as JIT-productive when `native_entries > 0`.

Campaigns default to `interpreter,tracing-mir,tracing-mir-profile,tracing-mir-only,tracing`. Append `tracing-async` to `--modes` to test background compilation (check rerun stability for async failures).

> **Interpreting coverage:** In `report.md`, the feature ledger's native-activity column shows whether native code ran *anywhere* in a case containing that feature—it does not prove the feature itself was lowered into a trace. Use `run-workloads` for dedicated per-feature hot loops (math, strings, tables, closures, metamethods).

## Rejection, fixture, and workload suites

In addition to seeded campaigns, `oximond-difftest` includes three targeted suites:

- **`run-rejections` / `reject-file`:** Compares compiler acceptance/rejection of invalid Lua chunks (missing `end`, unknown labels, jumps into local scope, `<const>` writes, Lua 5.5 named-vararg writes) via `load`/`loadstring` without executing them. Diagnostic wording is not compared; crashes/timeouts never count as valid rejections; stock Lua accepting an invalid chunk fails as `oracle_unexpected_acceptance`.
- **`run-fixtures`:** Tests binary file I/O, `seek`/`lines`, closed handles, `loadfile`/`dofile`, `package.preload` caching/errors, and fixed UTC `os.date` operations in isolated per-case directories.
- **`run-workloads`:** Runs isolated hot loops and reports native JIT entry counts per workload.

```sh
target/debug/oximond-difftest run-rejections --oximond target/debug/oximond
target/debug/oximond-difftest reject-file invalid.lua --profile lua55 --oximond target/debug/oximond
target/debug/oximond-difftest run-fixtures --oximond target/debug/oximond
scripts/heavy.sh target/debug/oximond-difftest run-workloads --oximond target/debug/oximond
```

All three accept `--profiles`, `--modes`, `--oracle`, `--out`, and resource limits, and run serially (seed/job/exclude/reduce options apply only to seeded campaigns).

## Resource limits

Every child process runs in its own process group with:

- Address-space cap via `prlimit --as`: `--memory` (default `2048` MiB)
- Wall-clock deadline: `--timeout` (default `20` s)
- Output cap: `8` MiB (timeouts and output overflows kill the whole process group)
- Concurrency: `--jobs` (default `4` parallel cases)

Run long campaigns through `scripts/heavy.sh`.

## Corpus workflow

`crates/oximond-difftest/corpus/` holds reduced programs paired with expected `.stdout` files. `cargo test -p oximond-difftest` replays them through embedded Oximond in both interpreter and tracing modes.

- Entries with a `NAME.known-failure` file list the exact `mode:category` lines caused by an open bug. Tests fail whenever that set changes—including when the bug is fixed—so fixes must update or remove the `.known-failure` file.
- Add a generated seed with:

```sh
target/debug/oximond-difftest corpus-add crates/oximond-difftest/corpus --seed 7 --profile lua54
```

- Add a reduced failure by copying `minimized/case.lua` and `minimized/oracle.stdout` into `corpus/`.

Notable checked-in entries:

- `output-repeats-after-concat-exits-lua51`: Real open bug discovered by `run-jit` where output printed before a hot loop repeats on each guard exit.
- `float-modulo-lua51`: Intentionally kept as a known failure. Lua 5.1/5.2 define `a % b` as unfused `a - floor(a / b) * b` (matching LuaJIT), whereas the reference machine's `lua5.1` binary (CachyOS x86-64-v3 with FP contraction) fuses the multiply-subtract, differing in the last digits (`o1`, `o2`, `o3`). That is a compiler build artifact, not Lua 5.1 behavior, and forcing fused `%` would require an out-of-line call in every tier.

## Campaign history and generator milestones

The sections below document major generator additions and their verification campaigns.

### Scalar library campaign (Generators 21–22)

Generator 21 added scalar library edge cases lowered to trace helpers: `string.sub` with negative/zero/out-of-bounds indices, the second return of `math.modf`, `math.log` with bases `2`, `10`, `e`, `1`, `0`, and negative bases, `math.pow` (where present), `tostring(nil)`, tricky `tonumber` strings (`" 0x1p4 "`, `"1e"`, `"9223372036854775808"`, `"nan"`), and `math.random` draws (seeded in the prelude with `math.randomseed(42)` on `lua52`–`lua55`; excluded on `lua51`/`luajit21` whose stock PRNGs are libc/LuaJIT-specific, and removable via `--exclude math_random`).

Generator 22 aligned `math.log(x, b)` with each profile's reference (`log2`/`log10` for bases 2/10 in 5.3+, `log10` only in 5.2, `log2(x) * (1 / log2(b))` in LuaJIT) and omitted `math.pow` in Lua 5.5.

- A 10-minute oracle campaign on `lua54`, `lua55`, `luajit21` at generator 22 (`--master-seed 777 --jobs 4`, all three modes) ran 14,549 cases with zero mismatches against stock or between modes.
- Before `math.modf` preserved negative zero fractions in the 5.1 family, master seed 4242 caught 34 LuaJIT mismatches (`math.modf(-3)` returning `-3, -0`), with zero mismatches in `math.log` or `math.pow`.

```sh
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --count 400 \
  --profiles lua52,lua53 --modes interpreter,tracing
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --count 150 \
  --profiles oracle --modes interpreter,tracing
cmp failures/*/interpreter.stdout failures/*/tracing.stdout   # per directory
```

On the scalar helper commit: 800/800 `lua52`/`lua53` cases agreed between modes (749 native); 600 oracle cases had 371 passes and 229 oracle diffs (228 identical between interpreter and tracing; the 1 remaining case, `lua51` seed 14, reduced to a pre-existing nested-loop global/table case unrelated to scalar helpers). A final 150-seed rerun on `lua52`, `lua53`, `lua54`, `luajit21` showed zero mode disagreements.

### Pattern campaign (Generator 23)

Generator 23 added `patterns` (`--exclude patterns`): `string.find`, `string.match`, `string.gmatch`, and `string.gsub` (string/table replacements, with and without limits) over classes, captures, position captures, anchors, `%b`, `%f`, and empty matches folded into hot loops to exercise trace helpers (`string.find_pattern`, `string.match`, `gmatch.next`, `string.gsub`).

```sh
scripts/heavy.sh -m 8G target/release/oximond-difftest run --count 150 \
  --profiles oracle --modes interpreter,tracing
scripts/heavy.sh -m 8G target/release/oximond-difftest run --count 400 \
  --start 150 --profiles all --modes interpreter,tracing
```

Results: 550/550 seeds passed on `lua54`, `lua55`, `luajit21`; 400/400 `lua52`/`lua53` seeds agreed between modes; `lua51` differed on 57/550 (the pre-existing float/`math.modf` cases) with zero interpreter-vs-tracing disagreements across all 3,000 cases (`patterns` present in 2,928 cases; 2,742 ran native).

### String arithmetic campaign (Generators 24–25)

Generator 24 added `string_arithmetic` (`--exclude string_arithmetic`), combining entries from `numeric_strings` (`"10"`, `"42"`, `"7"`, `" 7 "`, `"0x10"`, `"2.5"`, `"1e2"`, `"-3"`, `"0.5"`, `"3."`) with numbers or each other under `+`, `-`, `*`, `/`, `%`, `^`, `//`, and unary `-`. Generator 25 brought the family into hot kernels via a local alias (`local numeric_strings = numeric_strings`) so traces invoke `string.number_integer` (`HelperId(176)`) and `string.number_float` (`HelperId(177)`).

```sh
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --seeds 5000..5060 \
  --profiles lua51,lua53,lua54,luajit21 --modes interpreter,tracing \
  --oximond target/debug/oximond
```

Results: 240/240 cases agreed between interpreter and tracing; `lua54` and `luajit21` matched stock; `lua51` hit only the 11 fused-`%` reference-build seeds (60/60 pass with `--exclude float_modulo`). Under `OXIMOND_JIT_TRACE_IR=1`, conversion helpers recorded in traces across all four profiles (`lua51`: 13/53, `lua53`: 11/54, `lua54`: 12/54, `luajit21`: 19/53, up from 0/45 prior to moving into kernels).

### UTF-8 and pack campaign (Generator 26)

Generator 26 added `text_calls` (`--exclude text_calls`) on `lua53`, `lua54`, and `lua55`: `utf8.len`, `utf8.codepoint`, `utf8.offset`, `utf8.char`, `utf8.codes` loops (including lax mode where supported), and `string.pack`/`unpack`/`packsize` over all integer widths/endianness, floats, `s1`/`s2`/`z`/`c3`, alignment, padding, range edges, and malformed UTF-8 sequences (wrapping throwing calls in `pcall`).

```sh
scripts/heavy.sh -m 8G target/release/oximond-difftest run --count 2000 \
  --profiles lua53,lua54,lua55 --modes interpreter,tracing,tracing-async
```

Results: 2,000/2,000 seeds passed on `lua54`/`lua55` and agreed across all three modes on `lua53` (`text_calls` present in 5,583/6,000 cases; 5,380 ran native). The initial run uncovered and fixed a `string.unpack` initial-position bug (`posrelatI` clamping `<= 0` to `1` in Lua 5.4/5.5 while raising in Lua 5.3).

### Table traversal campaign (Generator 27)

Generator 27 added `table_traversal` (`--exclude table_traversal`) across all profiles: hot-loop `pairs(t)` and manual `next(t, k)` traversals over mixed tables (array parts, holes, dynamic string keys `tq["k" .. i]`, sparse integers, floats, booleans) performing order-independent sums and allowed in-place mutations (clearing `t[k] = nil`, updating values, copying/clearing a second table, nested traversals).

```sh
scripts/heavy.sh -m 8G target/release/oximond-difftest run --start 1000 \
  --count 2000 --profiles all --modes interpreter,tracing,tracing-async --jobs 3
```

Results: 12,000 cases (2,000 seeds x 6 profiles) with zero mode disagreements: 6,000/6,000 passed on `lua54`/`lua55`/`luajit21`; 4,000/4,000 agreed on `lua52`/`lua53`; `lua51` had only the 254 pre-existing float/`math.modf` oracle diffs (`table_traversal` present in 10,828/12,000 cases; 10,304 ran native). An earlier `tracing-async` timeout on `lua53` seed 1195 at machine load 30 did not reproduce across 86 reruns (2–4 s each) or the final 2,000-seed run.

### Operator metamethod campaign (Generator 28)

Generator 28 added `operator_classes` (`--exclude operator_classes`), a dedicated hot-loop section exercising two classes with inlined Lua operator metamethods (`+ - * / % ^`, `//` and bitwise ops on 5.3+, unary `-`/`~`, `..`, `==`, `<`, `<=`, `__tostring`, `__len`, `__pairs`), mid-loop class/handler swaps to trigger guard exits and side traces, and occasional errors caught by `pcall`. With `--exclude operator_classes`, the RNG stream stays identical to generator 26 (pinned by `the_version_26_streams_survive_the_operator_switch`).

```sh
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --seeds 0..1000 \
  --profiles all --modes interpreter,tracing --oximond target/release/oximond
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --seeds 1000..1400 \
  --profiles all --modes interpreter,tracing,tracing-async \
  --oximond target/release/oximond
```

Results: 6,000 + 2,400 cases (`operator_classes` in 4,042 and 1,625; native in 4,041 and 1,624) with zero interpreter-vs-tracing disagreements and zero failures at `OP` tags. All 1,400 seeds passed on `lua54`, `lua55`, and `luajit21` except one `lua54` seed (1055) where stock Lua 5.4 hit the 2 GiB memory limit (oracle-invalid, no operator section); `lua52`/`lua53` agreed on all 1,400 seeds; `lua51` hit only the older float/`math.modf`/fused-`%` tags (894/1,000 and 353/400 passed). Standalone runs under `OXIMOND_COUNTERS=1` (seeds 100–139) compiled 74–118 traces and recorded 15,000–25,000 native entries per profile.
