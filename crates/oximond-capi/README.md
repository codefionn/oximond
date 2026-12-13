# Oximond C API (`oximond-capi`)

`oximond-capi` builds a static library (`liboximond_capi.a`) exposing a standard Lua C API backed by Oximond's Rust VM. No upstream Lua interpreter is linked—the vendored auxiliary library (`lauxlib`) and library registration code run directly on top of Oximond.

## Feature selection

Select **one** Lua ABI feature per build:

| Feature | C ABI | Lua language profile | Headers directory |
| --- | --- | --- | --- |
| `luajit` (default) | Lua 5.1 | LuaJIT 2.1 | `crates/oximond-capi/vendor/lua51` |
| `lua51` | Lua 5.1 | Lua 5.1 | `crates/oximond-capi/vendor/lua51` |
| `lua52` | Lua 5.2 | Lua 5.2 | `crates/oximond-capi/vendor/lua52` |
| `lua53` | Lua 5.3 | Lua 5.3 | `crates/oximond-capi/vendor/lua53` |
| `lua54` | Lua 5.4 | Lua 5.4 | `crates/oximond-capi/vendor/lua54` |
| `lua55` | Lua 5.5 | Lua 5.5.1 | `crates/oximond-capi/vendor/lua55` |

Additional Cargo features:

- **`bundled-bridge`**: Compiles and links the C++ exception bridge directly into `liboximond_capi.a`. Use this when linking `liboximond_capi.a` into a C/C++ host.
- **`lazy-bridge`**: Embeds the C++ bridge as a shared object loaded on the first call into native code (used by `oximond-cli` so the binary does not link `libstdc++.so` eagerly).
- **`small-blocks`** (on by default): Installs `oximond::alloc::SmallBlocks` as the Rust global allocator, serving small strings and table parts from per-thread free lists. Disable it (`--no-default-features`) when linking into a Rust program that provides its own global allocator. It has no effect on Windows.

Each `vendor/lua5*` directory records its upstream release, archive SHA-256, and per-file checksums.

## Building and linking a C/C++ host

1. Build the static library for the desired ABI (on this shared machine, run release builds through `scripts/heavy.sh`):

```sh
scripts/heavy.sh cargo build -p oximond-capi --release --no-default-features \
  --features lua54,bundled-bridge,small-blocks
```

2. Write a C++ host using the matching vendored headers:

```cpp
extern "C" {
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
}

#include <cstdio>

int main() {
    lua_State *L = luaL_newstate();
    luaL_openlibs(L);

    if (luaL_dostring(L, "print('Hello from ' .. _VERSION); return 40 + 2") != LUA_OK) {
        std::fprintf(stderr, "error: %s\n", lua_tostring(L, -1));
        lua_close(L);
        return 1;
    }

    std::printf("result = %lld\n", static_cast<long long>(lua_tointeger(L, -1)));
    lua_close(L);
    return 0;
}
```

3. Compile and link with a C++17 linker plus `-lffi`, `-ldl`, `-lpthread`, and `-lm`:

```sh
g++ -std=c++17 -rdynamic \
  -Icrates/oximond-capi/vendor/lua54 \
  host.cpp target/release/liboximond_capi.a \
  -lffi -ldl -lpthread -lm -o host

./host
```

## ABI and runtime behavior

- **Profile-matched C ABI:** The chosen ABI feature controls function signatures, registry indices, numeric types (`lua_Integer` / `lua_Number`), debug records, continuation contexts, and coroutine resume results.
- **Unopened libraries by default:** Modern constructors (`luaL_newstate` / `lua_newstate`) start with libraries unopened, matching stock Lua. Call `luaL_openlibs` or `luaL_requiref` to open them.
- **CLI ABI:** `oximond-cli` always exports the Lua 5.1 C ABI regardless of the `--compat` language profile selected at runtime.
- **Coroutines and error unwinding:** Native callbacks can create, resume, and yield coroutines; Lua 5.2+ also supports continuations (`lua_callk`, `lua_pcallk`, `lua_yieldk`). The C++ bridge catches Lua errors and yields as C++ exceptions before returning to Rust—code built with `bundled-bridge` must not replace error/yield unwinding with `longjmp`.

## Running the tests

Run both the Lua 5.1/LuaJIT and modern ABI test suites, plus the crate's Rust unit tests:

```sh
# Lua 5.1 / LuaJIT C API integration tests
bash crates/oximond-capi/tests/run.sh

# Modern ABI tests (lua52, lua53, lua54, lua55 — or pass specific profiles)
bash crates/oximond-capi/tests/run-modern.sh
bash crates/oximond-capi/tests/run-modern.sh lua54 lua55

# Rust unit tests against the bundled bridge
cargo test -p oximond-capi --features bundled-bridge
```

> **Why the last command matters:** `oximond-cli` enables `lazy-bridge`. Because Cargo unifies features across a workspace, a workspace-wide `cargo test` builds `oximond-capi` with `lazy-bridge`, which compiles out unit tests that call bridge-defined `lua_*` symbols directly. Running `cargo test -p oximond-capi --features bundled-bridge` exercises those unit tests.

### What `run-modern.sh` checks

For each selected profile, `run-modern.sh`:

1. Verifies that every public core, auxiliary, and standard-library symbol declared in `lua.h`, `lauxlib.h`, and `lualib.h` is exported by `liboximond_capi.a`.
2. Compiles and loads a shared native module (`.so`) built against that ABI.
3. Exercises stack operations, integer precision, userdata, library opening, loading/dumping, continuations, debug hooks, warnings, and closing coroutine resources.

### Current limitations

These tests verify broad compatibility, not complete stock Lua C API conformance:

- Oximond bytecode uses its own binary format (not stock Lua's).
- A custom `lua_Alloc` callback does not control the Rust VM's entire heap.
- Lua 5.5 external strings copy their bytes into Rust storage while still preserving the caller's pointer and release callback on the C boundary.
