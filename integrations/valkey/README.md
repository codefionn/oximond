# Valkey scripting integration

This integration builds **Valkey 8.1.3** (archive pinned by SHA-256 in `source.json`) twice for differential testing:

1. **Stock Valkey:** Uses Valkey's embedded Lua 5.1 interpreter.
2. **Oximond Valkey:** Replaces stock Lua's VM objects with Oximond's Lua 5.1 C ABI static library, Oximond's pure-Rust standard library and serializers (`cjson`, `struct`, `cmsgpack`), and Valkey's native `bit` (BitOp) module.

Both variants apply the same checked-in patch; Oximond hooks activate only when `OXIMOND_LIBRARY` is set. At runtime, the Oximond server selects its language profile and execution mode via `oximond_newstate_with_options`, testing all six profiles (`lua51`–`lua55`, `luajit21`) under both `interpreter` and `tracing` execution (12 rows total) against stock Valkey over the Lua 5.1 C ABI.

## Prerequisites

- Linux with Python 3.12+, a C/C++ compiler, GNU `make`, `binutils`, and the repository's Rust toolchain + native dependencies (`libffi`, etc.).
- Valkey is built with libc allocation, TLS and RDMA disabled, and `--jobs 2` by default.

## Build and run

```sh
# Check gate status
scripts/heavy.sh --status

# Build both stock and Oximond Valkey servers
CARGO_BUILD_JOBS=2 scripts/heavy.sh python3 integrations/valkey/valkey.py \
  build all --jobs 2

# Run the complete 12-row profile x mode matrix
scripts/heavy.sh python3 integrations/valkey/valkey.py run
```

### Focused runs and build options

```sh
# Download and patch sources without compiling
python3 integrations/valkey/valkey.py prepare all

# Run a single profile and execution mode with a custom report path
scripts/heavy.sh python3 integrations/valkey/valkey.py run \
  --profile lua55 --engine tracing --report target/valkey/lua55.json

# Reuse a prebuilt Lua 5.1 ABI liboximond_capi.a (with bundled-bridge) to skip Cargo
scripts/heavy.sh python3 integrations/valkey/valkey.py build oximond \
  --library /path/to/liboximond_capi.a
```

Additional build options:

- `--toolchain <name>`: Select an installed named Rust toolchain (for example, `--toolchain 1.98.1`).
- `--build-library`: Force a private `oximond-capi` build even when `--library` is provided.
- `--source-root PATH`: Build `liboximond_capi.a` from an isolated checkout.
- `--dir PATH`: Use an alternate build/run directory (commands sharing a `--dir` wait on a lock).

Build isolation details:

- `build` restores clean pinned sources in separate stock and Oximond trees, verifies exported constructor symbols, and logs compile commands, errors, source pins, and patch hashes to `target/valkey/build-stock.json` and `target/valkey/build-oximond.json`.
- By default, the Oximond build compiles a private Lua 5.1 ABI `liboximond_capi.a` (with `bundled-bridge`) under `target/valkey/cargo`—isolated from the shared workspace `target/`—and archives linked libraries by content hash under `target/valkey/artifacts`.

## What the workload verifies

Every test server runs completely isolated: private UNIX domain socket only (TCP and persistence disabled), separate working directory per variant/profile/engine, 2 GiB address-space cap, and forced termination after 5 seconds if unresponsive.

The script workload exercises real Valkey commands and embedded Lua:

- **`EVAL`:** Stores and retrieves binary-safe strings containing NUL and non-ASCII bytes.
- **`SCRIPT LOAD` / `SCRIPT EXISTS` / `EVALSHA` / `SCRIPT FLUSH`:** Tests script compilation, caching, `KEYS`/`ARGV` arrays, reply conversion, and cache invalidation.
- **Errors & `server.pcall`:** Verifies Lua error propagation and protected server command error handling.
- **Sandbox integrity:** Confirms host `io`, package loaders, `ffi`, and `jit` controls are absent, readonly library tables reject both normal assignments and `rawset`, and `os` exposes only `os.clock` (matching stock Valkey's sandbox—the patch trims extra Oximond globals and replaces `os` before freezing script environments).
- **Serializers & native C modules:** Exercises Oximond's Rust `cjson`, `struct`, and `cmsgpack` plus Valkey's native C BitOp module through Oximond's C API bridge.
- **`FUNCTION LOAD` / `FCALL` / `FUNCTION FLUSH`:** Registers, invokes, and flushes Valkey Lua function libraries.
- **`BUSY` & `SCRIPT KILL`:** Runs an infinite script, confirms a second client observes `BUSY`, kills the script with `SCRIPT KILL`, and checks that the server stays healthy.
- **Profile & JIT verification:** Verifies `_VERSION` matches the selected profile. A final bounded numeric kernel (with Valkey's instruction timeout hook temporarily disabled so tracing can compile, since hooked scripts intentionally stay interpreted to preserve hook semantics) asserts `native_entries > 0` for `tracing` rows and `0` for `interpreter` rows. (The `SCRIPT KILL` check runs with the timeout hook enabled.)

## Reports and pass criteria

- Results write to `target/valkey/report.json` (all 12 rows, binary hashes, source/patch pins, exact binary replies, and native counters); server logs live under `target/valkey/runs/`.
- All 12 rows must pass—there are no expected failures or skipped profiles. Standard replies must match stock Valkey byte-for-byte; expected error responses check error category fragments since call-site formatting differs between Lua versions.
