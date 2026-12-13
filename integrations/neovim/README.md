# Neovim engine comparison

This integration builds Neovim v0.12.5 (pinned at commit `5885a30e1e1225349079e7a1c4a3848aa8e43e42`) against three Lua runtimes—**stock Lua 5.1**, **LuaJIT 2.1**, and **Oximond**—using [kickstart.nvim](https://github.com/nvim-lua/kickstart.nvim) (commit `80743df53d8f7058fc5b60e41f1081d11df9c880`) as a shared configuration.

Each build stores its config, data, cache, and state under `target/neovim/user-<engine>` and never touches your personal Neovim setup.

## Prerequisites

- Linux (Oximond link flags currently target Linux), CMake, Ninja, a C/C++ compiler, Rust/Cargo (for Oximond), and system Lua 5.1 / LuaJIT development libraries (for `build lua` and `build luajit`).
- Neovim system build dependencies—see the [Neovim v0.12.5 build guide](https://github.com/neovim/neovim/blob/v0.12.5/BUILD.md).
- For `full-smoke` / `--full-config`: [kickstart.nvim external tools](https://github.com/nvim-lua/kickstart.nvim#install-external-dependencies).

For the Oximond build, the driver downloads Lua 5.1.5 from [lua.org](https://www.lua.org/ftp/), verifies its SHA-256 checksum, and compiles only `lauxlib.c` plus Oximond's C API bridge (never stock Lua's interpreter).

## Quick start

Run from the Oximond repository root:

```sh
# 1. Fetch and patch Neovim + kickstart.nvim under target/neovim/
python3 integrations/neovim/neovim.py prepare

# 2. Build all three engines (lua, luajit, oximond)
scripts/heavy.sh -m 16G python3 integrations/neovim/neovim.py build all

# 3. Run headless core smoke tests across all three engines
python3 integrations/neovim/neovim.py smoke all

# 4. Test the complete kickstart.nvim config with Oximond
python3 integrations/neovim/neovim.py full-smoke oximond

# 5. Benchmark core startup + scratch-buffer edit across all three engines
scripts/heavy.sh -x python3 integrations/neovim/neovim.py benchmark all --samples 7
```

### Launching Neovim interactively

```sh
# Comparison config (stops before plugin loading)
python3 integrations/neovim/neovim.py run luajit
python3 integrations/neovim/neovim.py run oximond

# Full kickstart.nvim config
python3 integrations/neovim/neovim.py run --full-config luajit
python3 integrations/neovim/neovim.py run --full-config oximond

# Pass editor arguments after `--`
python3 integrations/neovim/neovim.py run oximond -- README.md
```

## What `smoke`, `full-smoke`, and `benchmark` test

- **`smoke`:** Runs headless Neovim with kickstart's core options, keymaps, and plugin build hook, edits a scratch buffer via `vim.api`, and verifies the resulting buffer text.
- **`benchmark`:** Repeats the `smoke` workload in shuffled engine order and reports median wall time. Because it includes full Neovim startup and kickstart core initialization, it measures an end-to-end editor workload rather than a pure Lua VM microbenchmark.
- **`full-smoke`:** Runs the complete kickstart.nvim configuration (including plugins). Both **LuaJIT** and **Oximond** pass in the pinned setup (first launch downloads plugins and may trigger Tree-sitter parser builds). Stock Lua 5.1 fails before setup finishes because it cannot parse `goto` statements in the pinned `guess-indent` and `Blink` plugins—which is why `smoke` and `benchmark` use the patched comparison core that stops before plugin setup.

All Neovim and kickstart patches apply only to isolated checkouts under `target/neovim/`, and `prepare` refuses to overwrite unrecognized changes there.
