# Lua library integration tests

This harness tests real third-party Lua libraries—**Teal 0.24.8**, **LPeg 1.1.0**, and **LuaSocket 3.1.0**—across all six Oximond compatibility profiles in both interpreter and tracing modes. It also differentially tests Oximond's built-in Rust `cjson`, `cjson.safe`, `struct`, and `cmsgpack` modules against Redis 7.4.2's C implementations.

All downloaded archives are pinned by SHA-256 in `sources.json`, including stock Lua 5.1.5, 5.2.4, 5.3.6, 5.4.9, 5.5.1, a pinned LuaJIT 2.1 commit, and Teal's `compat53` 0.14.4 dependency. The harness builds its own reference runtimes—system Lua libraries and LuaRocks paths are excluded.

## Prerequisites

- Linux with Python 3.12+, a C compiler (selectable via `CC`), GNU `make`, `nm`, `ldd`, `readline` and `ncurses` development headers (for building stock Lua), and the repository's Rust toolchain.
- HTTPS access to `lua.org`, GitHub (`codeload.github.com`), and PUC-Rio when downloading archives.

## Build and run

```sh
# 1. Download and extract pinned sources into target/lua-libraries/source
python3 integrations/lua-libraries/libraries.py prepare

# 2. Check gate capacity and build reference runtimes + native modules
scripts/heavy.sh --status
scripts/heavy.sh python3 integrations/lua-libraries/libraries.py build --jobs 2

# 3. Build the release Oximond CLI
CARGO_BUILD_JOBS=2 scripts/heavy.sh cargo build --release -p oximond-cli

# 4. Run the full 144-row matrix (6 profiles x 2 execution modes x all cases)
scripts/heavy.sh python3 integrations/lua-libraries/libraries.py run
```

### Focused runs and options

```sh
# Run a single profile, engine, and case (same pass criteria as the full run)
scripts/heavy.sh python3 integrations/lua-libraries/libraries.py run \
  --profile lua55 --engine tracing --case socket-loopback

# Run only the stock reference suites
scripts/heavy.sh python3 integrations/lua-libraries/libraries.py run \
  --reference-only --report target/lua-libraries/reference-report.json

# Use an alternate workspace directory or CLI binary
scripts/heavy.sh python3 integrations/lua-libraries/libraries.py run \
  --dir /tmp/lua-libs --oximond /path/to/oximond
```

Key behaviors:

- **Strict verification:** `prepare` replaces only extracted trees under `target/lua-libraries/source`; `build` restores pinned sources first and writes compile commands, diagnostics, undefined symbols, and `ldd` linkage to `target/lua-libraries/build-report.json`; `run` re-verifies archive and extracted source hashes before executing.
- **No expected failures:** All 144 rows (`lua51`–`lua55`, `luajit21` x `interpreter`, `tracing`) must pass—any failed reference, assertion, missing completion marker, signal, or timeout fails the row.
- **Resource limits:** Each child process runs under a 2 GiB address-space limit and 300-second deadline (override with `--memory-mib` and `--timeout`).
- **Artifacts & locking:** Results go to `target/lua-libraries/report.json` (recording tested CLI SHA-256, manifest/module hashes, full stdout/stderr, and JIT native entry counts), with per-case scripts and outputs in `target/lua-libraries/runs/<profile>/<variant>/<engine>/<case>/`. Commands sharing a `--dir` synchronize via a lock. Remember to rebuild `oximond-cli` after Rust edits.

## What each suite tests

- **LPeg 1.1.0:** Runs upstream `test.lua` (including `re`) plus a focused fixture covering pattern userdata, operator metamethods, table/named captures, recursive grammars, binary strings, and match-time Lua callbacks.
- **LuaSocket 3.1.0:** Runs upstream `excepttest.lua`, `ltn12test.lua`, `mimetest.lua`, and `urltest.lua`, plus a loopback TCP/UDP fixture (ephemeral local ports testing binary sends, partial-buffer reads, immediate timeouts, line reads, closed sockets, byte counters, MIME round trips, protected errors) and a real `socket.http` client against a local Python HTTP server on `127.0.0.1` (no external network required).
- **Teal 0.24.8:** Typechecks a generic typed program, runs the emitted Lua, and compares generated source and diagnostic positions/messages against the matching stock Lua runtime. The bootstrap test compiles `tl.tl` twice, verifies byte-identical second-pass output (and matching SHA-256 across Oximond and stock Lua), and compiles a typed fixture with it. (Teal emits Lua 5.1 output, and both cases run through Lua 5.5 as well.)
- **Built-in Rust modules (`cjson`, `cjson.safe`, `struct`, `cmsgpack`):** Tests recursive JSON with `null`/Unicode escapes, binary strings, independent CJSON configs, sparse arrays, big/little-endian `struct` packing, and exact MessagePack encodings, plus 167 differential edge probes compared against Redis 7.4.2's Lua 5.1 runtime and C modules (preserving error argument positions/details while normalizing caller function names that differ between Lua 5.1 and modern Lua).

## Native ABI and tracing verification

- **ABI boundary:** LPeg, LuaSocket, and `compat53` compile against Oximond's default Lua 5.1 C API (`crates/oximond-capi/vendor/lua51` plus pinned Lua 5.1 `lualib.h`) for *all* language profiles (`lua51`–`lua55` and `luajit21`). Reference modules compile against each stock runtime's own headers. `ldd` verifies that no module links an unintended Lua shared library.
- **Proving native execution:** Every process runs a bounded numeric Lua kernel before its library workload, and tracing rows require `OXIMOND_JIT_STATS` to report `native_entries > 0`. This proves native JIT code executed in that process (it does not claim that all of Teal or C module code ran under the JIT). Upstream suites are judged by assertions and completion markers; focused fixtures require exact stdout equality with their reference runtime.
