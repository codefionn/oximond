# Integration test runner

`integrations/test.py` runs smoke and full verification checks across Oximond's real-world integration builds already present under `target/`:

| Integration | Smoke check | Full check | Guide |
| --- | --- | --- | --- |
| `lua-libraries` | 4 library cases under `lua54` interpreter | Complete 144-row profile x mode matrix | [lua-libraries/README.md](lua-libraries/README.md) |
| `valkey` | Valkey scripting workload under `lua54` interpreter | All 12 profile x mode rows | [valkey/README.md](valkey/README.md) |
| `luanti` | Luanti `TestLua` module (LuaJIT + Oximond) | Headless `devtest` world smoke | [luanti/README.md](luanti/README.md) |
| `neovim` | Kickstart core checks (Lua 5.1 + LuaJIT + Oximond) | Full Kickstart config (may download plugins) | [neovim/README.md](neovim/README.md) |

> **Prerequisites:** `test.py` does **not** download sources or compile integration binaries. Follow each integration's README to prepare and build it first.

## Usage examples

```sh
# List available integrations and check which prerequisites are present
python3 integrations/test.py --list

# Run smoke tests for every integration whose builds exist (skips missing ones)
python3 integrations/test.py

# Run smoke or full tests for specific integrations (fails if prerequisites are missing)
python3 integrations/test.py lua-libraries valkey
python3 integrations/test.py lua-libraries valkey --test full

# Require every integration to be built and pass
python3 integrations/test.py --all

# Test a custom oximond CLI binary with the lua-libraries harness
python3 integrations/test.py lua-libraries --oximond /path/to/oximond
```

## Gate handling and reports

- **Gate integration:** `test.py` invokes `scripts/heavy.sh` for each workload automatically and detects an enclosing gate started with the current script. Pass `--already-gated` if an older gate already holds a slot.
- **Reports:** Summary output is written to `target/integrations/report.json` (override with `--report PATH`) with detailed logs and per-integration reports alongside it. Skips are tracked separately from passes, and any executed failure exits nonzero.

## Runner self-tests

```sh
python3 integrations/test_runner_test.py
```
