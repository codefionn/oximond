# Conformance suites

`oximond-conformance` runs pinned LuaJIT tests and the official Lua 5.1 through 5.5 test suites against exact file ledgers. Checked-in patches remove sections that depend on stock Lua's internal `testC` C fixture while keeping ordinary Lua assertions intact.

Required slices cover varargs, large generated programs, Lua 5.2+ syntax, locals, math, and `goto` behavior through Lua 5.5. Modern tests that are not yet passing stay marked as expected failures until fixed, and files dedicated to stock Lua's C API, internal opcodes, or fixture-controlled allocation failures remain deferred.

## Quick start

```sh
# 1. Download pinned corpora into .oximond/conformance and apply patches
cargo run -p oximond-conformance -- prepare

# 2. Build the release CLI and conformance runner
cargo build --release -p oximond-cli -p oximond-conformance

# 3. Run the required conformance ledger through the memory/concurrency gate
scripts/heavy.sh -m 16G target/release/oximond-conformance run
```

Other subcommands:

```sh
# Validate checked-in sources.toml and ledger manifests without running tests
cargo run -p oximond-conformance -- check-ledger

# Print the current ledger status report for prepared corpora
cargo run -p oximond-conformance -- report
```

## Choosing the binary and corpus directory

By default, `run` tests `target/release/oximond` because its 60-second per-test deadline is calibrated for optimized code. Always rebuild `target/release/oximond` after Rust changes so you do not test a stale binary.

To test a different binary or use an isolated corpus directory (for example, in a git worktree):

```sh
# Test a debug build with a higher per-test timeout
OXIMOND_CONFORMANCE_TIMEOUT_SECS=180 \
  target/release/oximond-conformance run \
  --oximond target/debug/oximond

# Run against a separate corpus copy (avoiding contention with other sessions)
target/release/oximond-conformance run \
  --dir /tmp/oximond-conformance \
  --oximond target/release/oximond
```

Notes:

- Concurrent runs sharing the same `--dir` wait on a lock because each `run` rebuilds the `patched` directories from scratch.
- The Lua 5.4 and 5.5 CLI tests compile `lib2-v2.so` using `$CC` (or `cc` when `CC` is unset).

## Memory limits

Each conformance test process runs under a **4 GiB** address-space limit (`RLIMIT_AS`), so stress tests such as `heavy.lua` fail cleanly with an allocation error instead of exhausting host RAM.

Override or disable the limit with `OXIMOND_CONFORMANCE_MEMORY_LIMIT_MIB`:

```sh
# Raise the per-process limit to 8 GiB
OXIMOND_CONFORMANCE_MEMORY_LIMIT_MIB=8192 \
  scripts/heavy.sh -m 16G target/release/oximond-conformance run

# Disable the per-process address-space limit
OXIMOND_CONFORMANCE_MEMORY_LIMIT_MIB=0 \
  scripts/heavy.sh -m 16G target/release/oximond-conformance run
```

## Trace profiles

Pass `--execution tracing` to run conformance tests under the tracing JIT, and use `--trace-profile-record-dir` or `--trace-profile-load-dir` to record or load a separate trace profile for every test file:

```sh
# Record one trace profile per conformance test
scripts/heavy.sh -m 16G target/release/oximond-conformance run \
  --execution tracing \
  --trace-profile-record-dir target/conformance-profiles

# Replay using those recorded profiles
scripts/heavy.sh -m 16G target/release/oximond-conformance run \
  --execution tracing \
  --trace-profile-load-dir target/conformance-profiles
```

See [Trace profiles](execution.md#trace-profiles) for replay semantics.

## Suite patches

Each suite entry in `tests/conformance/sources.toml` may declare a unified patch file relative to that manifest:

```toml
patches = "patches/lua51-no-testc.patch"
```

How patching works:

- Both `prepare` and `run` rebuild a separate `patched/` directory from the pinned upstream `source/` directory and apply the patch set without fuzz.
- Downloaded archives and `source/` directories are never modified in place.
- Run reports include each patch's path and SHA-256 hash so results can be traced to exact diffs. Suites without a `patches` field run directly from `source/`.
- Patches strip only `testC` fixture-only blocks from mixed files and remove calls to C-only files from `all.lua`. Ordinary Lua assertions remain active, C-only files stay deferred in the ledger (never counted as passes), and any remaining `testC` self-skip fails an executable ledger entry.
