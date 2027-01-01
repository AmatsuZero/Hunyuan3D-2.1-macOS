# CI macOS pause and runner recovery boundary — 2027-01-01

## Result

- **Verified**：PR #96 was squash-merged as `39bc9e6a0470adf072ce9baf359d148e92dbd6fa`.
- **Verified**：the required `build-kit` context now runs a lightweight `ubuntu-latest` scope check. It checks out the repository, verifies the Hunyuan3DKit package and research index exist, and runs `git diff --check`.
- **Verified**：the former macOS/Xcode/Metal job and custom mirror fetch are paused in the current workflow. The workflow still runs on pull requests, `main` pushes, and manual dispatch.
- **Verified**：the new scope-only job passed in run `53058201197` for the PR head and in the subsequent rebased PR runs for #87/#88/#93.
- **Blocked**：macOS/Xcode/Metal validation is not currently performed by CI. It must be restored after the self-hosted macOS runner is repaired and a fresh macOS build passes.

## Why this boundary exists

The GitHub-hosted macOS job stayed queued while the project still depended on macOS/Xcode/Metal validation. The self-hosted runner investigation is being handled separately. Keeping the required check name as `build-kit` preserves branch protection while removing the unavailable macOS dependency from the active merge gate.

## Restore gate

Restore the macOS job only after all of the following are captured:

1. Runner #17 is reachable and its loaded configuration is backed up.
2. A fresh macOS `BlockParity` build runs from the current source without mirror checkout errors.
3. The macOS workflow passes on a pull request and on a `main` push.
4. The restored job keeps the `build-kit` check context, or the branch protection rule is deliberately migrated with evidence.

This pause does not change model weights, minimum deployment targets, the macOS default Python/MLX entry point, Paint Quality policy, or device acceptance labels.
