# Oximond

Oximond (*oxi* = oxidized, *Mond* = German for "moon", as *lua* is Portuguese for "moon") is a fast Rust implementation of Lua 5.1 through Lua 5.5.1 and LuaJIT 2.1.

## Goals

- Multi-profile Lua interpreter and tracing JIT supporting `lua51`, `lua52`, `lua53`, `lua54`, `lua55`, and `luajit21`.
- Pass official Lua and LuaJIT conformance suites (excluding C fixtures tied to stock Lua's internal `testC` API).
- WebAssembly (`wasm32-unknown-unknown`) support for embedding in browsers and sandboxed hosts.
- Drop-in CLI and C API replacement for `lua` and `luajit`.

## Non-goals

Oximond does not aim to redesign the Lua language. Its focus is faithful, high-performance compatibility with stock Lua and LuaJIT in Rust.

## Compatibility profiles

Select a profile with `--compat <profile>` on the CLI or `CompatibilityProfile` in Rust. The default profile is `luajit21`.

| Profile | Target runtime | `_VERSION` | Highlights |
| --- | --- | --- | --- |
| `lua51` | Stock Lua 5.1 | `Lua 5.1` | 64-bit float numbers, legacy `table`/`math` APIs |
| `lua52` | Stock Lua 5.2 | `Lua 5.2` | `_ENV`, `goto`/labels, `bit32`, `package.searchpath` |
| `lua53` | Stock Lua 5.3 | `Lua 5.3` | 64-bit integers (`//`, bitwise ops), `utf8`, `string.pack` |
| `lua54` | Stock Lua 5.4 | `Lua 5.4` | `<const>`/`<close>` attributes, `warn`, indexed uservalues |
| `lua55` | Stock Lua 5.5.1 | `Lua 5.5` | Lexical `global` declarations, named varargs, `table.create` |
| `luajit21` | LuaJIT 2.1 (default) | `Lua 5.1` | Lua 5.1 + `goto`, `bit`, `jit`, `ffi`, `1ull` literals |

## Run it

Run Lua code from the command line with `oximond-cli`:

```sh
# Evaluate an inline chunk
cargo run -p oximond-cli -- -e 'local answer = 40 + 2; assert(answer == 42); print(answer)'

# Select a specific Lua version profile
cargo run -p oximond-cli -- --compat lua51 -e 'print(_VERSION)'
cargo run -p oximond-cli -- --compat lua54 -e 'print(7 // 2, _VERSION)'

# Run a script with the tracing JIT enabled
cargo run -p oximond-cli -- --execution tracing bench.lua

# Run a script and drop into an interactive session afterward
cargo run -p oximond-cli -- --compat lua54 -i script.lua

# Start an interactive REPL directly
cargo run -p oximond-cli -- --compat lua54
```

When run with no script, `-e`, or `-v`:

- On an interactive terminal, Oximond starts a REPL (like `lua`). If a line fails, it prints the error and traceback and keeps the session open. Press `Ctrl-C` to interrupt a running chunk or cancel a half-typed line, and `Ctrl-D` to exit.
- When standard input is piped or redirected, Oximond executes stdin as a script:

```sh
echo 'print("hello from stdin")' | cargo run -p oximond-cli --
```

See [Execution modes and the CLI](docs/execution.md) for all CLI options, optimization levels, trace profiles, and built-in modules.

## Embed it in Rust

Add `oximond` to your Rust project and configure a VM with `Lua::builder()`:

```rust
use oximond::{CompatibilityProfile, ExecutionMode, Lua, Value};

fn main() -> Result<(), oximond::Error> {
    let mut lua = Lua::builder()
        .profile(CompatibilityProfile::Lua54)
        .execution_mode(ExecutionMode::Tracing)
        .build()?;

    let results = lua.exec("return 40 + 2")?;
    assert_eq!(results, vec![Value::Integer(42)]);
    Ok(())
}
```

For sandboxing (`StandardLibrary::Pure`), virtual modules, custom host functions, `os.exit` handling, WebAssembly, and LuaJIT extensions (`bit`, `jit`, `ffi`), see [Embedding Oximond](docs/embedding.md).

For C and C++ hosts, see [the C API guide](crates/oximond-capi/README.md).

## Test and verify

### Conformance suites

Run pinned LuaJIT and official Lua 5.1–5.5 conformance suites:

```sh
cargo run -p oximond-conformance -- prepare
cargo build --release -p oximond-cli -p oximond-conformance
scripts/heavy.sh -m 16G target/release/oximond-conformance run
```

See [Conformance suites](docs/conformance.md) for details.

### Differential testing

`oximond-difftest` generates seeded random Lua programs and compares Oximond's interpreter and JIT modes against stock Lua interpreters (and against Oximond's own interpreter):

```sh
cargo build -p oximond-difftest
scripts/heavy.sh -m 8G target/debug/oximond-difftest run --count 500 --oximond target/release/oximond
```

See [Differential testing](docs/difftest.md) and [`crates/oximond-difftest/README.md`](crates/oximond-difftest/README.md).

### Benchmarks

The checked-in benchmark suite runs 35 Lua 5.1-compatible workloads (plus Lua 5.4 and LuaJIT workloads) across stock Lua, LuaJIT, and Oximond's interpreter and tracing modes, verifying deterministic checksums before recording medians:

```sh
cargo build --release -p oximond-cli
python3 benchmarks/run.py --quick
```

See [`benchmarks/README.md`](benchmarks/README.md) for CPU pinning, instruction counting (`measure.py`), focused filters, JSON/Markdown output, and regression gates.

## Documentation

| Guide | Topic |
| --- | --- |
| [docs/execution.md](docs/execution.md) | CLI flags, compatibility profiles, tracing JIT, optimization levels, trace profiles, and built-in libraries |
| [docs/embedding.md](docs/embedding.md) | Embedding Oximond in Rust, sandboxing, virtual files, `os.exit`, WebAssembly, and LuaJIT extensions |
| [crates/oximond-capi/README.md](crates/oximond-capi/README.md) | Building, linking, and testing the Lua 5.1–5.5 C API static library |
| [docs/conformance.md](docs/conformance.md) | Running official Lua and LuaJIT conformance suites |
| [docs/difftest.md](docs/difftest.md) | Differential testing against stock interpreters and JIT property testing |
| [docs/windows.md](docs/windows.md) | Cross-compiling for Windows (`x86_64-pc-windows-gnu`) and testing under Wine |
| [docs/ci.md](docs/ci.md) | CI targets, pipelines, release tagging, and runner requirements |
| [benchmarks/README.md](benchmarks/README.md) | Wall-time benchmarks, retired-instruction measurements, and JIT diagnostic variables |
| [integrations/README.md](integrations/README.md) | Real-world integration harnesses (Lua libraries, Luanti, Neovim, Valkey) |

## AI Disclosure

This project is being developed with AI assistance.

## License

MIT. See [LICENSE](LICENSE). Third-party material keeps its own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
