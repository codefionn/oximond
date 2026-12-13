# Embedding Oximond

The `oximond` crate wraps the VM, compiler, and standard library behind a single [`Lua`] type and builder API, so host applications do not need to wire internal crates by hand.

## Quick start

Use `Lua::new()` for defaults (`CompatibilityProfile::LuaJit21`, `ExecutionMode::Interpreter`, `StandardLibrary::Full`), or `Lua::builder()` to customize the runtime:

```rust
use oximond::{CompatibilityProfile, ExecutionMode, Lua, TracingOptLevel, Value};

let mut lua = Lua::builder()
    .profile(CompatibilityProfile::Lua54)
    .execution_mode(ExecutionMode::Tracing)
    .tracing_opt_level(TracingOptLevel::O0)
    .build()?;

let results = lua.exec("return 40 + 2")?;
assert_eq!(results, vec![Value::Integer(42)]);
```

> **Note on numbers:** In Lua 5.3–5.5 profiles, integer expressions return `Value::Integer(i64)`. In Lua 5.1, Lua 5.2, and LuaJIT 2.1 profiles, numbers return `Value::Number(f64)`.

See [Execution modes and the CLI](execution.md) for what each compatibility profile, execution mode, and optimization setting controls.

### Compile once, execute many times

To avoid recompiling the same Lua source on every call, compile it into a `Chunk` once and run it with `execute` or `execute_with_arguments` (which binds `...` in the chunk):

```rust
use oximond::{CompatibilityProfile, Lua, Value};

let mut lua = Lua::builder()
    .profile(CompatibilityProfile::Lua54)
    .build()?;

let chunk = lua.compile("=add", "local a, b = ...; return a + b")?;
let sum = lua.execute_with_arguments(&chunk, vec![Value::Integer(19), Value::Integer(23)])?;
assert_eq!(sum, vec![Value::Integer(42)]);
```

Compile errors and runtime errors are separated in `oximond::Error`:

```rust
use oximond::{Error, Lua};

let mut lua = Lua::new()?;
assert!(matches!(lua.exec("return +"), Err(Error::Compile(_))));
assert!(matches!(lua.exec("error('boom')"), Err(Error::Runtime(_))));
```

## Standard library selection and sandboxing

Choose how much of the Lua standard library is installed with `.standard_library(...)`:

| Setting | What is installed | Use case |
| --- | --- | --- |
| `StandardLibrary::Full` (default) | All standard libraries, including `io`, `os`, `print`, `loadfile`, `dofile`, `require`, `package`, `debug` | Trusted scripts and general-purpose hosts |
| `StandardLibrary::Pure` | Pure language/data libraries (`load`, `math`, `string`, `table`, `coroutine`, `utf8`, etc.); omits `io`, `os`, `print`, `loadfile`, `dofile`, `require`, `package`, `debug` | Sandboxed or WebAssembly hosts with no direct host access |
| `StandardLibrary::None` | No standard library globals | Minimal custom environments |

The older `.stdlib(bool)` helper is still supported and maps `true` to `Full` and `false` to `None`.

### Pure sandbox example

```rust
use oximond::{Lua, StandardLibrary, Value};

let mut lua = Lua::builder()
    .standard_library(StandardLibrary::Pure)
    .build()?;

let results = lua.exec("return math.abs(-42), io, os")?;
assert_eq!(results, vec![Value::Number(42.0), Value::Nil, Value::Nil]);
```

### Adding selective host capabilities

Hosts can re-introduce or replace only the capabilities a project needs:

- `source_reader`: Supplies bytes for `loadfile`, `dofile`, and path-based `require` (enabling virtual filesystems). In `Pure` mode, this also enables `loadfile`, `dofile`, `require`, and `package` without falling back to host files.
- `module_resolver`: Resolves a module by name before searching `package.path`. Return `Ok(Some((source_bytes, chunk_name)))` to supply a module, or `Ok(None)` to fall through to path search. In `Pure` mode, unresolved modules never read from the host filesystem.
- `package_path`: Sets `package.path` (for both host and virtual module paths).
- `io_installer` / `os_installer`: Register custom `io` or `os` tables. Under `Full`, they replace the default `io` / `os` libraries completely (and update `package.loaded`).
- `load_installer` / `require_installer`: Replace the global `load` or `require` functions.
- `library_installer`: Installs any named global (and records table globals in `package.loaded` when `package` is present).
- `host_installer`: Runs arbitrary setup on `&mut Runtime` after standard libraries are installed (for example, registering `print`/`warn`, setting output writers, or exposing custom Rust functions).

#### Example: Virtual filesystem with `Pure` mode

```rust
use oximond::{Lua, StandardLibrary, Value};

let mut lua = Lua::builder()
    .standard_library(StandardLibrary::Pure)
    .package_path("project/?.lua")
    .source_reader(|path| match path {
        Some(b"project/main.lua") => Ok(b"return require('answer')".to_vec()),
        Some(b"project/answer.lua") => Ok(b"return 42".to_vec()),
        _ => Err(std::io::ErrorKind::NotFound.into()),
    })
    .build()?;

assert_eq!(
    lua.exec("return dofile('project/main.lua')")?,
    vec![Value::Number(42.0)]
);
```

#### Example: Virtual module resolver (no host file fallback)

```rust
use oximond::{Lua, StandardLibrary, Value};

let mut lua = Lua::builder()
    .standard_library(StandardLibrary::Pure)
    .module_resolver(|name| {
        if name == b"config" {
            Ok(Some((b"return { port = 8080 }".to_vec(), b"=config".to_vec())))
        } else {
            Ok(None)
        }
    })
    .build()?;

assert_eq!(
    lua.exec("return require('config').port")?,
    vec![Value::Number(8080.0)]
);
```

#### Example: Custom Rust functions and capturing `print` output

```rust
use std::io::Write;
use std::sync::{Arc, Mutex};
use oximond::{Lua, Runtime, RuntimeResult, Value};

fn double(_runtime: &mut Runtime, args: &[Value]) -> RuntimeResult<Vec<Value>> {
    match args.first() {
        Some(Value::Number(n)) => Ok(vec![Value::Number(n * 2.0)]),
        Some(Value::Integer(n)) => Ok(vec![Value::Integer(n * 2)]),
        _ => Ok(vec![Value::Nil]),
    }
}

struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

let captured = Arc::new(Mutex::new(Vec::new()));
let sink = Arc::clone(&captured);

let mut lua = Lua::builder()
    .host_installer(move |runtime| {
        runtime.set_output_writer(Capture(Arc::clone(&sink)));
        runtime.register_global_native("double", double)?;
        Ok(())
    })
    .build()?;

lua.exec("print(double(21))")?;
assert_eq!(captured.lock().unwrap().as_slice(), b"42\n");
```

#### Example: Replacing `os` with a restricted table

```rust
use oximond::{Lua, Value};

let mut lua = Lua::builder()
    .os_installer(|runtime| {
        let os = runtime.create_table()?;
        runtime.table_set(os, &Value::from("env"), Value::from("sandbox"))?;
        runtime.set_global("os", Value::Table(os));
        Ok(())
    })
    .build()?;

// Custom fields exist; default host functions like os.execute are absent.
assert_eq!(
    lua.exec("return os.env, os.execute")?,
    vec![Value::from("sandbox"), Value::Nil]
);
```

## Handling `os.exit`

In `StandardLibrary::Full`, calling `os.exit(code, close)` does **not** terminate the host process. Instead, it unwinds the entire Lua stack—bypassing `pcall`, `xpcall`, and coroutines—and returns `Err(Error::Runtime(vm_error))` where `vm_error.exit_request()` contains `Some(ExitRequest { status, close })`.

When `close` is `true`, the main thread's pending `<close>` handlers have already run. Call `lua.vm_mut().run_close_finalizers()` to also run `__gc` finalizers before shutting down (a finalizer may return its own `ExitRequest`). The `oximond` CLI does this, flushes output, and exits with the requested status.

```rust
use oximond::{CompatibilityProfile, Error, Lua};

let mut lua = Lua::builder()
    .profile(CompatibilityProfile::Lua54)
    .build()?;

match lua.exec("pcall(os.exit, 3, true)") {
    Err(Error::Runtime(error)) => {
        if let Some(mut request) = error.exit_request() {
            if request.close {
                if let Some(override_req) = lua.vm_mut().run_close_finalizers() {
                    request = override_req;
                }
            }
            assert_eq!(request.status, 3);
        }
    }
    _ => panic!("expected os.exit request"),
}
```

## Trace profiles

A tracing VM can record which hot traces it compiled and save them to disk so a subsequent VM can compile them ahead of time.

```rust
use oximond::{ExecutionMode, Lua};

// 1. Record a profile during a representative run
let mut recorder = Lua::builder()
    .execution_mode(ExecutionMode::Tracing)
    .build()?;
recorder.vm_mut().start_trace_profile_recording();
recorder.exec("local s = 0; for i = 1, 5000 do s = s + i end; return s")?;
let profile_bytes = recorder.vm().trace_profile()?;
std::fs::write("workload.profile", &profile_bytes)?;

// 2. Replay the profile on a later tracing VM
let mut replayer = Lua::builder()
    .execution_mode(ExecutionMode::Tracing)
    .build()?;
let loaded = std::fs::read("workload.profile")?;
replayer.vm_mut().load_trace_profile(&loaded)?;
replayer.exec("local s = 0; for i = 1, 5000 do s = s + i end; return s")?;
```

See [Trace profiles](execution.md#trace-profiles) for replay semantics and build compatibility notes.

## WebAssembly

The `oximond` crate compiles to `wasm32-unknown-unknown`. In browsers or other environments without filesystem access, use `ExecutionMode::Interpreter` and `StandardLibrary::Pure`:

```sh
rustup target add wasm32-unknown-unknown
cargo build -p oximond --target wasm32-unknown-unknown --release
```

Key WebAssembly details:

- **Library output:** The build produces a Rust library crate; JavaScript/WASM bindings (such as `wasm-bindgen` or custom exports) belong in your embedding application. Use `module_resolver`, `source_reader`, and host installers to provide virtual files and host services.
- **No native JIT or FFI:** Native JIT compilation and native FFI calls are unavailable on WebAssembly. Requesting `ExecutionMode::Tracing` falls back to the interpreter. Under `LuaJit21`, `bit` and `jit` are installed while `ffi` is omitted; explicitly requesting `LuaJitExtension::Ffi` returns an unsupported-target error.
- **Time and clocks:** Bare `wasm32-unknown-unknown` has no built-in clock, so `os.clock()` and `os.time()` return Lua errors unless you replace the `os` table via `os_installer`. Explicit calendar timestamps use UTC as the local timezone.

Run the standalone WebAssembly smoke test (which exercises all six compatibility profiles under Node.js):

```sh
cargo build --manifest-path tests/wasm-smoke/Cargo.toml --target wasm32-unknown-unknown --release --locked
node tests/wasm-smoke/run.mjs
```

## LuaJIT extension modules

The `LuaJit21` profile installs `bit`, `jit`, and `ffi` automatically (except `ffi` on WebAssembly). You can also:

- **Enable extensions on any profile** with `.luajit_extension(...)` without changing Lua syntax rules.
- **Disable default LuaJIT extensions** with `.luajit_default_extensions(false)` and opt into only the safe ones (for example, keeping `ffi` away from untrusted LuaJIT scripts).

```rust
use oximond::{CompatibilityProfile, Lua, LuaJitExtension, Value};

// Add the LuaJIT `bit` library to a Lua 5.4 state
let mut lua = Lua::builder()
    .profile(CompatibilityProfile::Lua54)
    .luajit_extension(LuaJitExtension::Bit)
    .build()?;
assert_eq!(lua.exec("return bit.bxor(6, 3)")?, vec![Value::Number(5.0)]);

// Run LuaJIT 2.1 syntax with `bit` only (no `ffi`)
let mut safe_luajit = Lua::builder()
    .profile(CompatibilityProfile::LuaJit21)
    .luajit_default_extensions(false)
    .luajit_extension(LuaJitExtension::Bit)
    .build()?;
assert_eq!(safe_luajit.exec("return ffi")?, vec![Value::Nil]);
```

### `LuaJitExtension::Jit`

Installs global `jit.on()`, `jit.off()`, `jit.status()`, and `jit.flush()` to control Oximond's JIT engine:

- On an interpreter-only state, `jit.status()` always returns `false`.
- Function-specific JIT controls and LuaJIT optimizer flags are not implemented.

### `LuaJitExtension::Ffi`

Uses native `libffi` (on Unix) or a Win64 trampoline (on Windows) plus the process dynamic loader.

> **Security warning:** Only enable `LuaJitExtension::Ffi` for trusted Lua code. Native calls trust the C declarations and pointers supplied by Lua. Adding `Ffi` to a `StandardLibrary::Pure` state still grants full native process access.

Example calling C functions from Lua:

```rust
use oximond::{CompatibilityProfile, Lua, LuaJitExtension, Value};

let mut lua = Lua::builder()
    .profile(CompatibilityProfile::Lua54)
    .luajit_extension(LuaJitExtension::Ffi)
    .build()?;

let results = lua.exec(r#"
    ffi.cdef[[
        int abs(int);
        size_t strlen(const char *);
    ]]
    local arr = ffi.new("int[3]", {10, 20, 30})
    return ffi.C.abs(-42), ffi.C.strlen("hello"), arr[1], ffi.sizeof("int")
"#)?;

assert_eq!(
    results,
    vec![
        Value::Integer(42),
        Value::Integer(5),
        Value::Integer(20),
        Value::Integer(4),
    ]
);
```

Supported `ffi` features:

- `ffi.cdef`: Scalar and pointer function declarations, `typedef` aliases, C qualifiers, and comments.
- Library lookup: `ffi.C` and `ffi.load` (including short library names such as `"m"`).
- Values and types: `ffi.new` (scalars and fixed scalar arrays with indexed reads/writes), `ffi.typeof` (callable type objects), `ffi.istype`, `ffi.cast`, `ffi.sizeof`, `ffi.alignof`, `ffi.abi`, `ffi.errno`, `ffi.copy`, `ffi.fill`, and `ffi.string`.
- String pointers: Native `char *` return values stay as pointers. Use `ffi.string(ptr)` for a NUL-terminated string, or `ffi.string(ptr, length)` to copy an exact byte count (including embedded zero bytes).

Current `ffi` limitations:

- Structs, unions, callbacks, C global variables, `ffi.gc`, `ffi.offsetof`, and metatypes are not supported yet.
- Pointer type checking is limited because the current native type model does not retain every pointee type.

## C API

The core `oximond` embedding crate (compiler, VM, standard library) is Rust-only (with small C shims for native FFI). Building `oximond-cli` also requires a C++17 compiler for native Lua module calls and exports the Lua 5.1 C ABI.

Embedders who want to host Oximond from C or C++ can build `oximond-capi` with the `luajit`, `lua51`, `lua52`, `lua53`, `lua54`, or `lua55` feature to select the matching C ABI and headers. See [the C API guide](../crates/oximond-capi/README.md) for build, linking, and test instructions.
