# Contributing to `llamacage`

Thank you for your interest in `llamacage`. To keep signal high across native FFI, cross-platform OS sandboxes, and constrained generation, please follow these guidelines before opening an issue or pull request.

## Ideas vs. Issues

- **Ideas, questions, and design proposals (`IDEA`):** Use GitHub Discussions. Do not open an issue for feature requests, open-ended questions, or unverified hypotheses.
- **Bug reports (`ISSUE`):** Open a GitHub Issue with a specific commit SHA, exact `file:line`, and a minimal deterministic reproduction.
- **Security vulnerabilities:** Do **not** open a public GitHub issue or discussion. Follow [`SECURITY.md`](./SECURITY.md) and report responsibly to `security@parnote.org`.

## AI-Assisted Report Policy

AI-assisted bug and security reports are welcome **only** when accompanied by:

1. A specific **commit SHA**.
2. Exact **`file:line`** references.
3. A **minimal, deterministic reproducing test or command** with observed vs. expected output.

Unverified static LLM output, automated scanner dumps, or speculative findings without a working reproduction will be closed or moved to GitHub Discussions.

## Code Standards & Local Verification

- Keep `#![deny(unsafe_code)]` at the crate root; any required `unsafe` block must live in the isolated FFI/OS modules with a clear `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks = "deny"`).
- Run the local gates before opening a pull request:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo clippy --locked --all-targets --features cpu-dispatch -- -D warnings
cargo deny --locked check
cargo test --locked
CARGO_TARGET_DIR=target/dispatch cargo test --release --locked --features cpu-dispatch
```

## Licensing

`llamacage` is dual-licensed under **`MIT OR Apache-2.0`** (see [`LICENSE-MIT`](./LICENSE-MIT), [`LICENSE-APACHE`](./LICENSE-APACHE), and [`THIRD-PARTY-NOTICES`](./THIRD-PARTY-NOTICES)). Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository is dual-licensed under `MIT OR Apache-2.0` without any additional terms or conditions.
