# CI and local verification

Every CI pipeline runs its jobs through [`scripts/ci.sh`](../scripts/ci.sh)—the same entry point developers run locally—so CI behavior and local checks never drift apart.

## Running CI targets locally

```sh
scripts/ci.sh              # Run the full default gate (check + ci)
scripts/ci.sh check        # Fast checks: fmt + clippy + ledger
scripts/ci.sh test wasm    # Run specific targets in order
scripts/ci.sh windows      # Cross-compile for Windows and run Wine smoke tests
```

Outside CI, heavy targets (`clippy`, `test`, `conformance`) automatically queue through `scripts/heavy.sh` to share host CPU and memory safely. Set `OXIMOND_CI_NO_GATE=1` to bypass the gate on a dedicated machine.

## Target reference

| Target | What it runs |
| --- | --- |
| `fmt` | `cargo fmt --all -- --check` across the workspace |
| `clippy` | `cargo clippy` on all workspace targets, plus `oximond` with `--no-default-features --features cranelift-0.130,bincode-1` |
| `ledger` | Validates `tests/conformance` source and ledger manifests (`oximond-conformance check-ledger`) |
| `test` | `cargo test --locked --workspace --profile ci` |
| `wasm` | Builds `oximond` for `wasm32-unknown-unknown` and runs `tests/wasm-smoke` under Node.js |
| `windows` | Cross-compiles `oximond-cli` for `x86_64-pc-windows-gnu` via `cargo-zigbuild` and runs `tests/windows-smoke` under Wine (excluded from `all`) |
| `conformance` | Builds the release CLI and runs the pinned conformance suites |
| `package` | Packages every publishable crate without building or uploading |
| `publish` | Publishes every publishable crate to crates.io in dependency order |
| `check` | Shorthand for `fmt` + `clippy` + `ledger` |
| `ci` | Shorthand for `test` + `wasm` + `conformance` |
| `all` | Shorthand for `check` + `ci` (the default when no target is given) |

### Target details

- **`test` (`ci` profile):** Uses `[profile.ci]` from `Cargo.toml` (`opt-level = 1`, dependencies at `opt-level = 2`, line tables only, debug assertions and overflow checks enabled). Unoptimized trace tests run roughly 7x slower and pushed GitHub test jobs past an hour. Artifacts are written to `target/ci`, separate from `target/debug`.
- **`conformance`:** Downloads pinned corpora into `.oximond/conformance` (never vendored) and runs `oximond-conformance run` against `target/release/oximond`, whose per-test timeout is calibrated for optimized code. Set `OXIMOND_CI_REPORT=FILE` to also write the conformance report to a file (uploaded as a CI artifact on GitLab and GitHub). See [Conformance suites](conformance.md).
- **`package` and `publish`:** Operates on all workspace members without `publish = false`—namely `oximond`, `oximond-capi`, and `oximond-cli`. (`oximond-conformance` and `oximond-difftest` embed repo files and carry `publish = false`.) `package` checks crates.io metadata and rewritten workspace version requirements. `publish` uploads crates in dependency order, waits out crates.io's new-crate rate limit, and skips crates already present in the index so partial releases can resume cleanly. `publish` requires `CARGO_REGISTRY_TOKEN` and `jq` on `PATH` and is run only by the GitHub release workflow.
- **`clippy`:** Reports workspace pedantic lints without failing on warnings today; add `-- -D warnings` to the `clippy` target once existing warnings are cleared.

## CI pipelines

- **GitLab (`.gitlab-ci.yml`):** Full pipeline with `version` (tags only), `check` (`fmt`, `clippy`, `ledger`), and `test` (`test`, `wasm`, `conformance`). Caches the Cargo registry and `.oximond/conformance` between runs and uploads the conformance report as an artifact.
- **GitHub Actions (`.github/workflows/`):**
  - `check.yml` and `ci.yml` run on branches and pull requests (`check.yml` also runs `package`).
  - `release.yml` runs on `v*.*.*` tags, validates the version gate, runs the full gate, and runs `publish`.
  - Runners pin Rust via `dtolnay/rust-toolchain`, download corpora fresh per run (no shared cache assumed), and upload the conformance report as an artifact.
- **Forgejo Actions (`.forgejo/workflows/wasm.yml`):** Runs the `wasm` target in a `rust:1.97.1-trixie` container on the `docker` runner label, leaving output in the job log.

## Release version gate

A `v*.*.*` tag passes the release pipeline only when its version matches the workspace version in `Cargo.toml`. Both `.gitlab-ci.yml` and `.github/workflows/release.yml` reject mismatched tags before running the full gate. On GitHub, a passing tag pipeline publishes the product crates to crates.io; GitLab and Forgejo only gate the tag.

## Runner requirements

- **Toolchains:** Rust + C/C++ compiler (tests build native modules; Lua 5.4/5.5 conformance builds `lib2-v2.so`) and Node.js (`>= 14.8`) for `wasm`. GitLab and Forgejo get these from their `rust` container image; GitHub uses the runner image plus `dtolnay/rust-toolchain`.
- **Network:** HTTPS access to download pinned conformance corpora (lua.org tarballs and one pinned GitHub checkout).
- **Memory:** Minimum 4 GiB RAM for `test` and `conformance` (each conformance test process has a 4 GiB address-space cap); 8 GiB is comfortable for the thin-LTO release build.
- **Secrets:** No secrets are required to run the CI gate. Only the GitHub `publish` job reads `CARGO_REGISTRY_TOKEN` from the `crates-io` environment.

## Local-only heavy workloads

Differential testing (`oximond-difftest`), benchmarks (`benchmarks/`), and the Luanti, Neovim, Valkey, and Lua library integrations (`integrations/`) are not part of CI. Run them locally through `scripts/heavy.sh` as documented in their respective guides.
