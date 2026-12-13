# Windows cross-compilation and runtime

Oximond builds for `x86_64-pc-windows-gnu` with all execution modes supported: the bytecode interpreter and the tracing JIT with either native backend (MIR by default, or Cranelift). The `ffi` module also calls C functions in Windows DLLs.

Because cross-compilation from Linux uses `zig` as the C/C++ compiler and linker and runs binaries under `wine`, you do not need a Windows machine or a MinGW toolchain.

## Prerequisites

Install:

- `zig`
- `cargo-zigbuild` (`cargo install cargo-zigbuild`)
- `wine`
- The Rust Windows target: `rustup target add x86_64-pc-windows-gnu`

## Build and run

```sh
# Install target once
rustup target add x86_64-pc-windows-gnu

# Cross-compile the release CLI
cargo zigbuild --release --target x86_64-pc-windows-gnu -p oximond-cli

# Run inline Lua or a script under Wine
wine target/x86_64-pc-windows-gnu/release/oximond.exe -e 'print(_VERSION)'
wine target/x86_64-pc-windows-gnu/release/oximond.exe --execution tracing bench.lua

# Explicitly pick the JIT backend (same as on Linux)
OXIMOND_JIT_BACKEND=cranelift wine target/x86_64-pc-windows-gnu/release/oximond.exe --execution tracing bench.lua
OXIMOND_JIT_BACKEND=mir       wine target/x86_64-pc-windows-gnu/release/oximond.exe --execution tracing bench.lua
```

### Automated smoke test

Run the end-to-end Windows smoke target via `scripts/ci.sh`:

```sh
scripts/ci.sh windows
```

This builds `oximond.exe` and a native DLL module (`tests/windows-smoke/module.c`), then runs `tests/windows-smoke/smoke.lua` under the interpreter, MIR, and Cranelift. It verifies that all three outputs match, the native DLL loads and executes, and MIR compiled at least one trace tree. (`windows` is excluded from `scripts/ci.sh all` because it requires `zig`, `cargo-zigbuild`, and `wine`.)

## Running Rust tests under Wine

`cargo zigbuild` does not provide a `test` subcommand. Instead, run one `cargo zigbuild` so it generates its compiler/linker wrappers under `~/.cache/cargo-zigbuild/`, then point `cargo test` at those wrappers with `wine` as the target runner:

```sh
ZW=$(dirname ~/.cache/cargo-zigbuild/*/wrappers/*/zigcc-x86_64-pc-windows-gnu-*.sh)

PATH="$ZW:$PATH" \
CC_x86_64_pc_windows_gnu=$(echo "$ZW"/zigcc-*.sh) \
CXX_x86_64_pc_windows_gnu=$(echo "$ZW"/zigcxx-*.sh) \
AR_x86_64_pc_windows_gnu="$ZW/ar" \
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=$(echo "$ZW"/zigcc-*.sh) \
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUNNER=wine \
cargo test --target x86_64-pc-windows-gnu -p oximond-mir
```

Adding `$ZW` to `PATH` provides the `x86_64-w64-mingw32-dlltool` wrapper required by `windows-sys` import libraries. The same command works for `-p oximond` and `-p oximond-cli` (CLI tests spawn `oximond.exe` through Wine as well).

## Platform differences from Linux

- **MIR Win64 ABI:** MIR emits Win64 calling conventions (first four arguments by position in `rcx`, `rdx`, `r8`, `r9` or `xmm0`–`xmm3`; 32 bytes of shadow space; `rsi`, `rdi`, and `xmm6`–`xmm15` callee-saved). Executable code memory is reserved via `VirtualAlloc` and committed in 1 MiB chunks. See [`docs/impl/native-backend/mir/backend.md`](impl/native-backend/mir/backend.md).
- **`ffi` without libffi:** `ffi_native/native_windows.c` dispatches calls through a Win64 trampoline that populates both the integer and float register for each of the first four arguments (supporting variadic C functions). `ffi.C` searches the executable, `ucrtbase.dll`, `kernel32.dll`, `msvcrt.dll` (since UCRT does not export the `printf` family as symbols), `user32.dll`, and `gdi32.dll`. `ffi.load("name")` also tries `name.dll`. Struct arguments are unsupported on both Windows and Linux.
- **Native Lua DLL modules:** Modules load with `LoadLibraryExA` and `GetProcAddress`, and `package.cpath` defaults to `.\?.dll;.\loadall.dll`. The C++ exception bridge is linked directly into `oximond.exe` instead of being loaded from an embedded shared object.
- **Importing `lua51.dll` from native modules:** Modules built for LuaJIT or Lua 5.1 import the Lua API from `lua51.dll` (or `lua5.1.dll`). Oximond's build generates a stub DLL (one jump thunk per API slot) and embeds it into `oximond.exe`. Before loading the first native module, Oximond writes this DLL to `%TEMP%\oximond-lua51-<hash>\`, loads it, and patches the slots with its own functions so Windows binds the module's imports to Oximond. (If the process already loaded another `lua51.dll`, that DLL keeps its own imports.)
  To link a native Windows module yourself, generate an import library from `oximond-capi`'s build output `lua51.def` (just as `scripts/ci.sh windows` does for `tests/windows-smoke/module.c`), or link against a LuaJIT `lua51.lib`:

  ```sh
  zig dlltool -m i386:x86-64 -d lua51.def -l liblua51.a
  ```

- **Path separators:** `require` joins module paths with `\`, matching stock Lua on Windows.
- **I/O errors:** Errors report C runtime `errno` and `strerror` messages (for example, `"No such file or directory"`, `2`) rather than Win32 error codes, matching stock Lua on Windows.
- **Exponentiation (`x ^ y`):** Profiles that call the platform `pow` use the Windows C runtime implementation, which can differ from glibc by 1 ULP.

## Toolchain notes

`zig` links its `compiler_rt` into every `windows-gnu` executable, and its weak `fma` double-rounds (for example, `fma(-1, -1e300, -1e300)` returns `2^-78` instead of `0`). Because Rust's `f64::mul_add` calls `fma` when compiled without hardware FMA instructions (including float `%` in debug builds), `native_windows.c` provides a strong `fma` symbol that forwards to UCRT's correctly rounded implementation.
