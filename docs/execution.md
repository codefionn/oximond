# Execution modes and the CLI

In Oximond, **language compatibility** (`--compat`) and **execution engine** (`--execution`) are independent settings: you can run any supported Lua version in either the bytecode interpreter or the tracing JIT.

## CLI reference

```text
Usage: oximond [options] [FILE [args...]]
       oximond [options] - [args...]
```

| Option | Values / Default | Description |
| --- | --- | --- |
| `--compat=PROFILE` | `lua51`, `lua52`, `lua53`, `lua54`, `lua55`, `luajit21` (default: `luajit21`) | Select Lua language semantics and standard library generation |
| `--execution=MODE` | `interpreter`, `tracing` (default: `interpreter`) | Select bytecode interpreter or tracing JIT |
| `--opt-level=N` | `0`, `1`, `2` (default: `0`) | Tracing JIT optimization level (ignored by interpreter) |
| `--opt-flags=BITS` | 64-bit integer or `0x...` hex mask | Override optimization pass flags directly |
| `--trace-profile-record=FILE` | File path | Record compiled traces to `FILE` (requires `--execution tracing`) |
| `--trace-profile-load=FILE` | File path | Load a previously recorded trace profile (requires `--execution tracing`) |
| `-e CHUNK` | Lua source string | Execute an inline chunk (may be repeated) |
| `-l NAME` | Module name (or `global=mod` in 5.4/5.5) | `require` a module before running the script |
| `-i` | Flag | Enter interactive REPL after running the script |
| `-v` | Flag | Print `_VERSION` |
| `-E` | Flag | Ignore Lua startup environment variables (`LUA_PATH`, `LUA_CPATH`, `LUA_INIT`) |
| `-W` | Flag | Enable Lua warnings (`warn(...)`) |
| `--` | Separator | Stop parsing CLI options; treat remaining arguments as script/args |

### Common CLI examples

```sh
# Run an inline expression in Lua 5.1 mode
cargo run -p oximond-cli -- --compat lua51 --execution interpreter -e 'print(_VERSION)'

# Run a script with tracing JIT and optimization level 2
cargo run -p oximond-cli -- --execution tracing --opt-level 2 bench.lua

# Pass arguments to a script (available via `arg` and `...`)
cargo run -p oximond-cli -- --compat lua54 script.lua first second

# Preload a built-in module and use it in an expression
cargo run -p oximond-cli -- -l cjson -e 'print(cjson.encode({ ok = true, n = 42 }))'

# Enable Lua 5.4 warnings
cargo run -p oximond-cli -- --compat lua54 -W -e 'warn("heads up")'

# Read a script from standard input
echo 'print(6 * 7)' | cargo run -p oximond-cli -- -
```

Aliases such as `lua5.4`, `lua-5.4`, `luajit2.1`, and `interp` are also accepted case-insensitively.

## Compatibility profiles

Each profile configures the lexer, parser, compiler, VM semantics, and standard library to match its target generation:

- **`lua51`**: Stock Lua 5.1 semantics, 64-bit float numbers, legacy `math`/`table` functions, global `unpack`.
- **`lua52`**: Adds `_ENV`, `goto`/labels, empty statements (`;`), `bit32`, `package.searchpath`, and debug uservalues.
- **`lua53`**: Adds 64-bit integer subtype (`//`, bitwise operators), `utf8`, `string.pack`/`unpack`, `table.move`, and `math.atan(y, x)`.
- **`lua54`**: Adds `<const>` and `<close>` local attributes, `warn`, indexed uservalues, and Lua 5.4's seeded RNG.
- **`lua55`**: Adds Lua 5.5.1 lexical `global` declarations, named varargs, `table.create`, and versioned `LUA_PATH_5_5`/`LUA_INIT_5_5` startup handling.
- **`luajit21`** (default): Lua 5.1 language identity (`_VERSION == "Lua 5.1"`) plus `goto`, `\x`/`\z`/`\u{}` string escapes, `1ull` 64-bit integer literals, LuaJIT's RNG, and built-in `bit`, `jit`, and `ffi` modules.

## Tracing execution

In `--execution tracing` mode, execution begins in the bytecode interpreter while profiling loop backedges:

1. **Trace recording:** When a loop becomes hot, the VM records a linear trace of typed SSA IR instructions with runtime guards. Recording inlines Lua function calls and binds table slot layouts observed at entry.
2. **Side traces:** Guards that fail frequently grow side traces attached to the parent trace tree. Guards that fail rarely are compiled separately and called from the failing exit so the whole tree does not have to be recompiled.
3. **Compilation:** Traces are compiled to native code (using the MIR backend by default on x86-64 Linux/Windows, with Cranelift handling trees MIR declines, the Peak tier, and separately compiled sides; set `OXIMOND_JIT_BACKEND=cranelift` or `mir-only` to override). Compilation runs on a background thread—or synchronously at the next safepoint if the process is restricted to a single CPU, where a background worker would stall waiting for a time slice.
4. **Deoptimization and GC safepoints:** If a guard fails or an unsupported operation occurs, the runtime reconstructs the interpreter frame from a snapshot and resumes seamlessly in the interpreter. Native loops periodically return to VM safepoints on a fuel budget so garbage collection and interrupts stay responsive.

## Optimization levels and flags

`--opt-level` controls how much compile time the tracing engine may spend optimizing hot traces. The interpreter ignores this setting.

| Level | CLI | Rust API | Enabled passes |
| --- | --- | --- | --- |
| Level 0 (default) | `--opt-level 0` | `TracingOptLevel::O0` | `HOIST_GUARDS`, `MEMORY`, `RANGE_PROOFS` (all baseline and optimized trace passes) |
| Level 1 | `--opt-level 1` | `TracingOptLevel::O1` | Level 0 + `STRING_CONSTANTS` |
| Level 2 | `--opt-level 2` | `TracingOptLevel::O2` | Same as Level 1 today (reserved for more expensive hot-trace passes) |

Each level maps to a 64-bit `TracingOptFlags` bitmask, where each bit enables an optional pass:

| Bit | Hex | Rust constant | Effect |
| --- | --- | --- | --- |
| 0 | `0x1` | `TracingOptFlags::HOIST_GUARDS` | Hoists invariant branch guards into the loop preheader |
| 1 | `0x2` | `TracingOptFlags::MEMORY` | Runs memory passes: store-to-load forwarding, load merging, and invariant table read hoisting |
| 2 | `0x4` | `TracingOptFlags::RANGE_PROOFS` | Checks counted-loop array bounds once before the loop and runs an unchecked body when proven |
| 3 | `0x8` | `TracingOptFlags::STRING_CONSTANTS` | Precompiles constant patterns for `string.find`/`match`/`gmatch`/`gsub` and constant format strings for `string.format` at trace compile time |

> **Note:** Flags *permit* optional passes; the trace's compile tier still decides whether to run them. Newly hot baseline traces skip expensive passes regardless of the flag mask. Core passes (copy elimination, redundant guard elimination, dead code elimination) always run.

### Overriding flags from the CLI or Rust

`--opt-flags=BITS` replaces the level's entire bitmask:

```sh
# Keep guard hoisting (bit 0) only, turning off memory and range-proof passes
cargo run -p oximond-cli -- --execution tracing --opt-flags=0x1 bench.lua

# Turn off all optional passes (keep only required core passes)
cargo run -p oximond-cli -- --execution tracing --opt-flags=0 bench.lua
```

In Rust:

```rust
use oximond::{ExecutionMode, Lua, TracingOptFlags, TracingOptLevel};

let mut lua = Lua::builder()
    .execution_mode(ExecutionMode::Tracing)
    .tracing_opt_level(TracingOptLevel::O2)
    .build()?;

// Or customize individual flags starting from a level:
let flags = TracingOptLevel::O0.flags().without(TracingOptFlags::MEMORY);
let mut custom = Lua::builder()
    .execution_mode(ExecutionMode::Tracing)
    .tracing_opt_flags(flags)
    .build()?;
```

## Trace profiles

A tracing run can record which traces it compiled and save them to a profile file so later runs compile those hot loops eagerly on their first visit:

```sh
# 1. Record a profile
cargo run -p oximond-cli -- --execution tracing \
    --trace-profile-record bench.profile bench.lua

# 2. Replay using the recorded profile
cargo run -p oximond-cli -- --execution tracing \
    --trace-profile-load bench.profile bench.lua
```

You can also supply profile paths through environment variables instead of CLI flags:

```sh
OXIMOND_TRACE_PROFILE_RECORD=bench.profile target/release/oximond --execution tracing bench.lua
OXIMOND_TRACE_PROFILE_LOAD=bench.profile target/release/oximond --execution tracing bench.lua
```

Behavior notes:

- Profile files are written even if the Lua program raises an error or calls `os.exit`.
- On replay, each matching trace compiles at its first recorded loop header; startup code and uncovered paths stay in the interpreter.
- Profiles are **build-specific**—regenerate them after changing the trace compiler or installed native libraries.

See [Embedding: Trace profiles](embedding.md#trace-profiles) for the Rust API, and [Conformance suites](conformance.md#trace-profiles) / [Differential testing](difftest.md#trace-profiles) for per-test profile directories.

## Standard library notes

- **Host I/O and debugging:** `StandardLibrary::Full` includes `io.popen` and the interactive `debug.debug()` console.
- **Versioned APIs:** Lua 5.2+ provides `package.searchpath` and debug uservalue access; Lua 5.4/5.5 adds indexed uservalues. Lua 5.3+ supports two-argument `math.atan(y, x)`. Lua 5.4/5.5 and LuaJIT each use their respective seeded PRNGs.
- **Virtual package search:** `require` and `package.searchpath` honor any custom `source_reader` configured by the host, including virtual files.
- **Optional LuaJIT modules:** `require("table.new")` and `require("table.clear")` are available.
- **Clock and locale:** `os.clock()` reports process CPU time on Linux (when `/proc` and `getconf` are available) and elapsed wall time on other native targets. `os.setlocale` supports the `"C"` locale.
- **Native C modules:** The pure-Rust `oximond` library crate does not load native Lua C modules by itself; `oximond-cli` and `oximond-capi` provide `package.loadlib` and native C module searchers.

### Built-in serialization modules

Oximond bundles pure-Rust implementations of Redis's `cjson`, `cjson.safe`, `struct`, `cmsgpack`, and `cmsgpack_safe` modules. They can be loaded with `require` under any compatibility profile:

```lua
local cjson = require("cjson")
local cmsgpack = require("cmsgpack")
local struct = require("struct")

local encoded = cjson.encode({ name = "oximond", versions = { 5.1, 5.5 } })
local decoded = cjson.decode(encoded)

local packed = cmsgpack.pack({ 1, 2, 3 })
local unpacked = cmsgpack.unpack(packed)

local raw = struct.pack(">I2B", 0x1234, 0xFF)
local a, b = struct.unpack(">I2B", raw)
```

## Source loading pipeline

File scripts, stdin, `loadfile`, `dofile`, and path-based `require` read source in chunks of up to 8 KiB:

- **Small regular files (<= 8 KiB):** Parsed directly with the complete-input parser (switching to the pipeline if the file grows past 8 KiB while probing).
- **Larger regular files (> 8 KiB):** Processed through a three-stage concurrent pipeline:
  1. The calling thread reads 8 KiB chunks.
  2. One worker thread lexes and parses statements.
  3. A second worker thread compiles completed top-level statements.
  Both inter-stage queues hold at most two batches, and statements move between workers without cloning the AST. Full source text and syntax trees remain available for diagnostics and final passes, and cancellation cleanly joins both workers.
- **Streams, hooks, and bytecode:** Stdin, pipes, virtual `source_reader` hooks, and C API reader callbacks pull synchronously so a parse error can stop immediately without triggering another blocking read. Serialized binary bytecode buffers the full file. Targets without native threads (such as WebAssembly) or environments where thread creation fails automatically fall back to the synchronous path.

Execution always starts only after the entire chunk is compiled and validated.
